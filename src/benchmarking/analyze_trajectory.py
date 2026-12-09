"""K6 analysis: score the mallet video against the exact Pico trajectories.

Official verdict (restated Dec 7, the "restated" rule): each move is aligned to its own
start by one time shift and every frame must be within 20 mm of where the Pico's plan had
the mallet; hand-measured stops within 20 mm of commanded; caliper drift <= 1 mm; no step
faults; coverage >= 90%; no dropped frames. The original rule (5 mm raw detector check and
host-receipt time matching) is still computed and reported as rule_statuses['original'].

Also reports, for the report figure and the touchscreen:
  * a time-free two-way path distance (supporting);
  * detector validation against the operator's independent measurements, raw
    and after a rim-plane affine correction (leave-one-out, so the correction is
    not graded on its own fit points);
  * the static offset between the Pico's homed frame and the camera's table frame;
  * per-move coverage and path error, raw, corrected, and with a single global
    camera lag estimate (exposure-to-host receipt is otherwise unknown);
  * return drift from the camera and from the operator's calipers;
  * Pico step-timing faults and dropped video frames.
Runs on the Jetson's Python 3.6 and on the Mac.
"""
import argparse
import csv
from itertools import combinations
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

from benchmark_io import REFACTOR, finish_run, nearest_rank, pyplot, read_meta, save_figure

sys.path.insert(0, str(REFACTOR / 'refactor-vision'))
sys.path.insert(0, str(REFACTOR.parent / 'tools'))
from compare_trajectories import Plan
from trajectory_video_overlay import read_index
from vision import project


def fit_arc(points, radius):
    """Fit the visible circular rim, allowing straight or obstructed contour sections."""
    if len(points) < 30:  # too little contour to fit
        return None
    sample = points[np.linspace(0, len(points) - 1, 14, dtype=int)]
    candidates = []
    # Each usable chord gives two candidate centers, one on each side.
    for a, b in combinations(sample, 2):
        chord = b - a
        length = np.linalg.norm(chord)
        if not .5 * radius <= length <= 2 * radius:  # chord too short or longer than the diameter
            continue
        height = math.sqrt(max(0., radius**2 - length**2 / 4))
        normal = np.array([-chord[1], chord[0]]) / length
        candidates.extend(((a + b) / 2 + normal * height, (a + b) / 2 - normal * height))
    if not candidates:  # no chord fit the rim radius
        return None
    candidates = np.asarray(candidates)
    residual = abs(np.linalg.norm(points[None, :, :] - candidates[:, None, :], axis=2) - radius)
    counts = np.sum(residual <= 2., axis=1)
    best = int(np.argmax(counts))
    if counts[best] < max(24, .42 * len(points)):  # too few points on the best circle
        return None
    center = candidates[best].copy()
    # Reject if a distant center fits almost as well (ambiguous arc).
    if np.any((counts >= .96 * counts[best]) & (np.linalg.norm(candidates - center, axis=1) > 8)):
        return None
    # Refine the center by Gauss-Newton on the radial residuals.
    for _ in range(4):
        delta = center - points
        distance = np.linalg.norm(delta, axis=1)
        inliers = (abs(distance - radius) <= 2.) & (distance > 0)
        if np.count_nonzero(inliers) < 24:  # lost the arc
            return None
        unit = delta[inliers] / distance[inliers, None]
        correction, _, _, singular = np.linalg.lstsq(unit, radius - distance[inliers], rcond=-1)
        if singular[-1] < .25 * singular[0]:  # arc too short to pin the center in both axes
            return None
        center += correction
    return center


DETECTORS = ('arc', 'blob', 'ring')

# ring detector (Dec 7). The mallet's red wraps hue 0, so it needs both bands; the 165-179
# band alone keeps only the lit side wall, a crescent. Tuned on run-01_1144.
RING_BANDS = [dict(lower=[165, 100, 15], upper=[179, 255, 255]), dict(lower=[0, 100, 15], upper=[8, 255, 255])]
RING = dict(
    orange=((9, 90, 40), (30, 255, 255)),  # the arm; its shadows fall in the 0-8 band
    orange_dilate_px=3,    # removed from the red mask, with this margin
    occluder_hue=(5, 30),  # an edge pixel next to orange (S >= 90) ...
    occluder_sat=90,
    dark_v=35,             # ... or next to dark (V < 35: chain, shadow) is not a rim edge
    probe_px=3,            # how far outside the contour that neighbour is sampled
    min_area_px=400,
    radius_window=(.93, 1.07),  # fitted radius / measured rim radius
    inlier_mm=1.,
    min_inliers=25,
    min_span_deg=90.,
    ransac_iterations=300,
)


def blob_center(points):
    """Area centroid (mm) of a contour already projected onto the table plane."""
    polygon = np.asarray(points, np.float32).reshape(-1, 1, 2)
    moments = cv2.moments(polygon)
    if moments['m00'] <= 0:  # degenerate contour
        return None
    return np.array([moments['m10'] / moments['m00'], moments['m01'] / moments['m00']])


def ring_mask(hsv, bands):
    """(red mask with the orange arm removed, the removed arm margin)."""
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for band in bands:  # union of the red hue bands
        mask |= cv2.inRange(hsv, tuple(band['lower']), tuple(band['upper']))
    margin = 2 * RING['orange_dilate_px'] + 1
    arm = cv2.dilate(cv2.inRange(hsv, *RING['orange']), np.ones((margin, margin), np.uint8))
    mask &= ~arm
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), arm


def rim_edge_points(contour, mask, hsv, arm):
    """Contour pixels whose outside neighbour is background, not the arm or the chain.

    Where the arm or chain covers the mallet, the mask edge is the occluder's outline, not
    the rim, so those points are dropped. Rink lines and the blue circle count as background.
    """
    points = contour[:, 0].astype(np.float32)
    count, step = len(points), 3
    tangent = points[(np.arange(count) + step) % count] - points[(np.arange(count) - step) % count]
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
    height, width = mask.shape
    keep = np.zeros(count, dtype=bool)
    for sign in (1, -1):  # one side is inside the mask; test whichever is outside
        probe = np.rint(points + sign * RING['probe_px'] * normal).astype(int)
        probe[:, 0] = probe[:, 0].clip(0, width - 1)
        probe[:, 1] = probe[:, 1].clip(0, height - 1)
        hue, sat, val = (hsv[probe[:, 1], probe[:, 0], channel].astype(int) for channel in range(3))
        orange = (hue >= RING['occluder_hue'][0]) & (hue <= RING['occluder_hue'][1]) & (sat >= RING['occluder_sat'])
        outside = (mask[probe[:, 1], probe[:, 0]] == 0) & (arm[probe[:, 1], probe[:, 0]] == 0)
        keep |= ~orange & (val >= RING['dark_v']) & outside
    return points[keep]


def circle_through(a, b, c):
    """Center of the circle through three points, or None if they are collinear."""
    d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    if abs(d) < 1e-9:  # collinear
        return None
    sa, sb, sc = a @ a, b @ b, c @ c
    return np.array([(sa * (b[1] - c[1]) + sb * (c[1] - a[1]) + sc * (a[1] - b[1])) / d,
                     (sa * (c[0] - b[0]) + sb * (a[0] - c[0]) + sc * (b[0] - a[0])) / d])


def fit_circle(points):
    """Algebraic (Kasa) least-squares circle: center, radius."""
    x, y = points.T
    solution = np.linalg.lstsq(np.column_stack((x, y, np.ones_like(x))), x * x + y * y, rcond=-1)[0]
    center = solution[:2] / 2
    return center, float(np.sqrt(max(solution[2] + center @ center, 0.)))


def fit_ring(points, radius):
    """RANSAC circle through rim edge points (mm): (center, radius, inliers) or None.

    The radius may differ from the measured rim radius by the RING window only, so the fit
    takes the mallet's base circle rather than its top rim, which parallax enlarges and
    shifts away from the camera. At least RING['min_span_deg'] of arc must be visible.
    """
    if len(points) < RING['min_inliers']:  # too few edge points
        return None
    low, high = (radius * bound for bound in RING['radius_window'])
    tolerance = RING['inlier_mm']
    random = np.random.RandomState(0)
    best, best_count = None, 0
    # RANSAC: keep the 3-point circle of plausible radius with the most inliers.
    for _ in range(RING['ransac_iterations']):
        sample = random.choice(len(points), 3, replace=False)
        center = circle_through(*points[sample])
        if center is None:  # collinear sample
            continue
        r = np.linalg.norm(points[sample[0]] - center)
        if not low <= r <= high:  # radius outside the rim window
            continue
        count = np.count_nonzero(abs(np.linalg.norm(points - center, axis=1) - r) <= tolerance)
        if count > best_count:  # new best circle
            best, best_count = (center, r), count
    if best is None:  # no plausible circle found
        return None
    center, r = best
    # Refit to the inliers a few times, staying within the radius window.
    for _ in range(3):
        inliers = abs(np.linalg.norm(points - center, axis=1) - r) <= tolerance
        if np.count_nonzero(inliers) < RING['min_inliers']:  # support collapsed
            return None
        center, r = fit_circle(points[inliers])
        if not low <= r <= high:  # drifted off the rim size
            return None
    inliers = points[abs(np.linalg.norm(points - center, axis=1) - r) <= tolerance]
    angles = np.sort(np.degrees(np.arctan2(inliers[:, 1] - center[1], inliers[:, 0] - center[0])))
    gaps = np.diff(np.concatenate((angles, angles[:1] + 360)))
    if 360 - gaps.max() < RING['min_span_deg']:  # visible arc too short
        return None
    return center, r, len(inliers)


def detect_ring(hsv, matrix, bands, radius, width, length):
    """Ring-detector mallet center (mm): the on-table rim fit with the most inliers, or (None, reason)."""
    mask, arm = ring_mask(hsv, bands)
    fits = []
    # Fit a rim ring to each sizeable red contour.
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]:
        if cv2.contourArea(contour) < RING['min_area_px']:  # too small to be the mallet
            continue
        edge = rim_edge_points(contour, mask, hsv, arm)
        if len(edge) < RING['min_inliers']:  # too little unoccluded rim
            continue
        points = project(matrix, edge)
        if not np.isfinite(points).all():  # projection failed
            continue
        fit = fit_ring(points, radius)
        if fit is not None and 0 <= fit[0][0] <= width and 0 <= fit[0][1] <= length:  # center on the table
            fits.append(fit)
    if not fits:  # no rim found this frame
        return None, 'no_rim_ring'
    return max(fits, key=lambda fit: fit[2])[0], ''


def detect(image, matrix, bands, radius, width, length, method='arc'):
    """Mallet center in table mm, or (None, reason).

    arc: fit the visible rim circle of the given radius (one fit allowed per frame).
    blob: area centroid of the largest red contour that is no wider than the rim. The arm
    and perspective hide part of the rim, so this is biased toward the visible part; the
    rim-plane correction absorbs a constant bias, not one that changes across the table.
    ring: RANSAC circle through the rim's outer edge only, skipping edges against the arm or
    chain (see fit_ring). The visible mallet is a partial ring, not a disc.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    if method == 'ring':  # ring detector has its own pipeline
        return detect_ring(hsv, matrix, bands, radius, width, length)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for band in bands:  # union of the red hue bands
        mask |= cv2.inRange(hsv, tuple(band['lower']), tuple(band['upper']))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
    centers, blobs = [], []
    # Candidate centers from red contours of mallet size.
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 150:  # noise
            continue
        points = project(matrix, contour[:, 0])
        if not np.isfinite(points).all() or max(np.ptp(points, axis=0)) > 2.4 * radius:  # bad or too wide
            continue
        center = fit_arc(points, radius) if method == 'arc' else blob_center(points)
        if center is not None and 0 <= center[0] <= width and 0 <= center[1] <= length:  # center on the table
            centers.append(center)
            blobs.append(area)
    # Blob takes the largest contour; arc needs exactly one fit.
    if method == 'blob':
        if not centers:  # nothing red found
            return None, 'no_red_blob'
        return centers[int(np.argmax(blobs))], ''
    if len(centers) != 1:  # none, or more than one arc fit
        return None, 'ambiguous_red_arc' if centers else 'no_reliable_red_arc'
    return centers[0], ''


class Clock:
    """Maps host time to the Pico clock from the before/after BENCH_CLOCK samples."""
    def __init__(self, before, after):
        """Anchor each sample set on its fastest round trip (host us, Pico-minus-host bounds)."""
        self.anchors = []
        for samples in (before, after):  # one anchor per sample set
            best = min(samples, key=lambda item: item['host_receive_ns'] - item['host_send_ns'])
            lo, hi = (best[key] / 1000 for key in ('host_send_ns', 'host_receive_ns'))
            self.anchors.append(((lo + hi) / 2, best['pico_us'] - hi, best['pico_us'] - lo))
        if self.anchors[0][0] >= self.anchors[1][0]:  # need before < after to interpolate
            raise ValueError('Clock brackets are not ordered')

    def frame(self, host_s):
        """Pico time (estimate, low, high) in us for a host receipt time in seconds."""
        first, last = self.anchors
        host_us = host_s * 1e6
        lower_delta, upper_delta = (
            np.interp(host_us, [first[0], last[0]], [first[index], last[index]])
            for index in (1, 2))
        low, high = host_us + lower_delta, host_us + upper_delta
        return (low + high) / 2, low, high


def reference_stats(centers, desired):
    """Median of the first 30 detections of a stationary mallet, its offset from desired and p95 spread."""
    if len(centers) < 30:  # not enough detections for a stable median
        raise ValueError('A stationary group needs 30 valid camera detections')
    points = np.asarray(centers[:30])
    median = np.median(points, axis=0)
    offsets = median - desired
    return dict(center_mm=median.tolist(), desired_mm=list(desired), offset_mm=offsets.tolist(),
                radial_mm=float(np.linalg.norm(offsets)),
                spread_p95_mm=float(np.percentile(np.linalg.norm(points - median, axis=1), 95)))


def planned_center(plan, pico_us):
    """Planned mallet position (mm) at a Pico time, or None outside the move."""
    elapsed = (pico_us - plan.start_us) / 1e6
    if not 0 <= elapsed <= plan.stop_s:  # before start or after stop
        return None
    position, _ = plan.evaluate(elapsed)
    return position


def drift_stats(groups):
    """Camera return drift: 'after' reference vs the median of the three 'before' references."""
    before = [groups[f'before_{i}'] for i in range(1, 4)]
    after = groups['after']
    baseline = np.asarray([group['center_mm'] for group in before])
    delta = np.asarray(after['center_mm']) - np.median(baseline, axis=0)
    drift = float(np.linalg.norm(delta))
    repeatability = max(float(np.linalg.norm(a - b)) for a, b in combinations(baseline, 2))
    uncertainty = repeatability + max(group['spread_p95_mm'] for group in before) + after['spread_p95_mm']
    status = 'inconclusive'
    # Grade only when the measurement can resolve the 1 mm target.
    if uncertainty < 1:
        if drift + uncertainty <= 1:  # clearly within, or clearly over, 1 mm
            status = 'pass'
        elif drift - uncertainty > 1:
            status = 'fail'
    return dict(status=status, delta_mm=delta.tolist(), radial_mm=drift,
                repeatability_mm=repeatability, repeatability_allowance_mm=uncertainty, references=groups)


def overlay(image, inverse, measured, wanted, label):
    """Draw planned (cyan) and detected (green) centers, the error line and a label on a frame."""
    for center, color in ((wanted, (255, 220, 0)), (measured, (0, 255, 0))):  # mark each known center
        if center is not None:  # skip a missing center
            pt = tuple(np.rint(project(inverse, [center])[0]).astype(int))
            cv2.circle(image, pt, 6, color, 2)
    if measured is not None and wanted is not None:  # join them to show the error
        a, b = np.rint(project(inverse, [wanted, measured])).astype(int)
        cv2.line(image, tuple(a), tuple(b), (255, 255, 255), 2)
    cv2.putText(image, label, (20, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)




PATH_LIMIT_MM = 20.
DETECTOR_LIMIT_MM = 5.
COVERAGE_MIN = .9
DRIFT_TARGET_MM = 1.
LAG_SEARCH_MS = np.arange(0., 60.5, .5)
LAG_GUARD_US = 60000  # frames this close to a move's ends are skipped when estimating lag
# Official K6 trajectory check (from Dec 7): each move is aligned to its own start by a
# single time shift, then every frame is compared with where the Pico's plan had the
# mallet at that moment. Raw camera positions, no calibration.
ALIGN_SEARCH_MS = np.arange(-60., 80.5, .5)
ALIGN_MIN_FRAMES = 5
PATH_SAMPLES = 400
STOPS_LIMIT_MM = 20.
ORIGINAL_GATING = ('detector_raw', 'coverage', 'path_raw', 'video', 'step_faults')
RESTATED_GATING = ('trajectory_aligned', 'stops_hand', 'drift_caliper', 'step_faults', 'coverage', 'video')
RESTATED_RULE = ('K6 restated Dec 7: per move, the camera track aligned to the move start by one time '
                 'shift (best fit, -60..80 ms) is within 20 mm of the Pico plan at every frame; every '
                 'hand-measured stop within 20 mm of commanded; caliper return drift <= 1 mm; no step '
                 'faults; coverage >= 90% per move; no dropped frames')
ORIGINAL_RULE = ('K6 original: every validation stop within 5 mm of hand truth, uncorrected; every frame '
                 'within 20 mm of the plan at its host-receipt time; coverage >= 90%; no dropped frames; '
                 'no step faults')


def fit_affine(source, target):
    """Least-squares affine map (3x2) taking source points to target points."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    design = np.column_stack((source, np.ones(len(source))))
    solution = np.linalg.lstsq(design, target, rcond=-1)[0]
    return solution


def apply_affine(matrix, points):
    """Apply a 3x2 affine map to an (N, 2) array of points."""
    points = np.atleast_2d(np.asarray(points, float))
    return np.column_stack((points, np.ones(len(points)))) @ matrix


def rim_correction(validation):
    """Affine rim-plane correction from validation stops, scored leave-one-out.

    validation items carry center_mm (camera median) and desired_mm (ground truth).
    Returns (matrix or None, report).
    """
    detected = np.asarray([item['center_mm'] for item in validation], float).reshape(-1, 2)
    truth = np.asarray([item['desired_mm'] for item in validation], float).reshape(-1, 2)
    report = dict(points=len(validation), raw_errors_mm=np.linalg.norm(detected - truth, axis=1).tolist())
    if len(validation) < 4:  # affine LOO needs >= 3 fit points
        report['reason'] = 'need at least 4 validation stops for a leave-one-out affine fit'
        return None, report
    loo = []
    for index in range(len(validation)):  # fit without each stop, then score that stop
        keep = np.arange(len(validation)) != index
        matrix = fit_affine(detected[keep], truth[keep])
        loo.append(float(np.linalg.norm(apply_affine(matrix, detected[index])[0] - truth[index])))
    matrix = fit_affine(detected, truth)
    fitted = np.linalg.norm(apply_affine(matrix, detected) - truth, axis=1)
    report.update(loo_errors_mm=loo, loo_max_mm=max(loo), loo_mean_mm=float(np.mean(loo)),
                  fit_errors_mm=fitted.tolist(), matrix=matrix.tolist())
    return matrix, report


def path_errors(samples, plans, offset, correction, lag_us=0.):
    """Per-segment error lists. samples: {segment: [(pico_us, point)]}."""
    result = {}
    for segment, rows in samples.items():  # one move per segment
        plan = plans[segment]
        errors = []
        for pico_us, point in rows:  # each detected frame vs the plan at that time
            wanted = planned_center(plan, pico_us - lag_us)
            if wanted is None:  # outside the move
                continue
            seen = point if correction is None else apply_affine(correction, point)[0]
            errors.append(float(np.linalg.norm(seen - (np.asarray(wanted) + offset))))
        result[segment] = errors
    return result


def aligned_errors(rows, plan):
    """Best single time shift for one move and the errors at that shift.

    rows: [(pico_us, point_mm)]. shift_ms is camera time minus plan time; one constant
    per move, so a constant camera delay cancels while a mid-move lag or slowdown does not.
    """
    best = None
    # Grid-search the shift that minimizes RMS error.
    for shift_ms in ALIGN_SEARCH_MS:
        errors = [float(np.linalg.norm(np.asarray(point) - np.asarray(wanted))) for pico_us, point in rows
                  for wanted in [planned_center(plan, pico_us - shift_ms * 1000)] if wanted is not None]
        if len(errors) < ALIGN_MIN_FRAMES:  # too few overlapping frames at this shift
            continue
        rms = float(np.sqrt(np.mean(np.square(errors))))
        if best is None or rms < best['rms_mm']:  # new best shift
            best = dict(shift_ms=float(shift_ms), rms_mm=rms, maximum_mm=max(errors), frames=len(errors),
                        over_20_mm=sum(value > PATH_LIMIT_MM for value in errors),
                        at_search_edge=bool(shift_ms in (ALIGN_SEARCH_MS[0], ALIGN_SEARCH_MS[-1])))
    return best


def polyline_distances(points, line):
    """Distance from each point to the nearest point on the polyline."""
    line = np.asarray(line, float)
    start, step = line[:-1], np.diff(line, axis=0)
    length = np.maximum((step ** 2).sum(axis=1), 1e-12)
    result = []
    for point in np.atleast_2d(np.asarray(points, float)):  # nearest segment projection per point
        fraction = np.clip(((point - start) * step).sum(axis=1) / length, 0, 1)
        result.append(float(np.min(np.linalg.norm(start + fraction[:, None] * step - point, axis=1))))
    return result


def path_distance(rows, plan):
    """Time-free shape check, both ways: camera points to the planned path, and the
    planned path to the camera path, plus the last frame to the planned end."""
    if len(rows) < 2:  # need a camera path, not a point
        return None
    planned = np.asarray([plan.evaluate(t)[0] for t in np.linspace(0, plan.stop_s, PATH_SAMPLES)])
    observed = np.asarray([point for _, point in sorted(rows, key=lambda row: row[0])], float)
    return dict(camera_to_plan_mm=max(polyline_distances(observed, planned)),
                plan_to_camera_mm=max(polyline_distances(planned, observed)),
                end_mm=float(np.linalg.norm(observed[-1] - planned[-1])))


def estimate_lag(samples, plans, offset, correction):
    """Single global camera lag minimizing RMS path error over interior motion frames."""
    interior = {}
    for segment, rows in samples.items():  # drop frames near each move's start and end
        plan = plans[segment]
        start, stop = plan.start_us + LAG_GUARD_US, plan.start_us + plan.stop_s * 1e6 - LAG_GUARD_US
        interior[segment] = [(t, p) for t, p in rows if start <= t <= stop]
    if sum(map(len, interior.values())) < 30:  # too few frames for a fit
        return None, []
    curve = []
    for lag_ms in LAG_SEARCH_MS:  # RMS path error at each candidate lag
        errors = [e for values in path_errors(interior, plans, offset, correction, lag_ms * 1000).values()
                  for e in values]
        curve.append((float(lag_ms), float(np.sqrt(np.mean(np.square(errors)))) if errors else None))
    valid = [item for item in curve if item[1] is not None]
    return min(valid, key=lambda item: item[1])[0], curve


def move_stats(errors, expected):
    """Max, p95, count over 20 mm and frame coverage for one move's path errors."""
    ordered = sorted(errors)
    return dict(maximum_mm=ordered[-1] if ordered else None, p95_mm=nearest_rank(ordered, .95),
                over_20_mm=sum(value > PATH_LIMIT_MM for value in ordered),
                coverage=len(ordered) / expected if expected else 0.)


def item(status, **fields):
    """One verdict item: its fields plus a status."""
    return dict(fields, status=status)


def analyze(capture, output, radius, bands=None, method='arc'):
    """Score a K6 capture: detect the mallet per frame, compare with the plans, write overlay and summary."""
    events = [json.loads(line) for line in (capture / 'capture.jsonl').read_text().splitlines()]
    if not events or events[-1]['event'] != 'complete':  # capture aborted
        raise ValueError('Capture did not complete. Inspect capture.jsonl for its invalidation reason.')
    config = next(event for event in events if event['event'] == 'config')
    hsv_source = config.get('mallet_hsv_source', 'puck')
    # HSV bands: command-line override, ring defaults, or the capture's own.
    if bands is not None:
        hsv_source = 'analysis_override'
    elif method == 'ring':
        bands, hsv_source = RING_BANDS, 'ring_default'
    else:
        bands = config['red_hsv']
    profile = config['profile']
    matrix = np.asarray(profile['matrix'])
    inverse = np.linalg.inv(matrix)
    stages = {event['segment']: event for event in events if 'segment' in event}
    stationary = {segment: [] for segment in stages}
    samples = {segment: [] for segment, stage in stages.items() if stage['event'] == 'move'}
    measured_frames = {segment: 0 for segment in stages}
    plans = {segment: Plan.decode(stage['trajectory']) for segment, stage in stages.items()
             if stage['event'] == 'move'}
    clocks = {event['phase']: event['samples'] for event in events if event['event'] == 'clock'}
    clock = Clock(clocks['before'], clocks['after'])
    width, height = profile['image_size']
    source = capture / 'rink-video'
    metadata = json.loads((source / 'metadata.json').read_text())
    fps = metadata['fps']
    if not math.isfinite(fps) or fps <= 0:  # corrupt metadata
        raise ValueError('Invalid recorded video frame rate')
    frames = read_index(source)
    output.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(output / 'overlay.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not video.isOpened():  # no MP4 encoder available
        raise RuntimeError('Cannot open K6 overlay encoder')

    try:
        packet_path, index_path = source / 'frames.mjpg', output / 'frames.csv'
        with packet_path.open('rb') as packets, index_path.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('segment', 'frame', 'host_receipt_s', 'estimated_pico_us', 'pico_low_us',
                             'pico_high_us', 'desired_x_mm', 'desired_y_mm', 'detected_x_mm',
                             'detected_y_mm', 'error_mm', 'clock_allowance_mm', 'reason'))
            # Detect the mallet in every recorded frame and log it against the plan.
            for frame in frames:
                stage = stages[frame.segment]
                packets.seek(frame.offset)
                packet = packets.read(frame.nbytes)
                image = cv2.imdecode(np.frombuffer(packet, dtype=np.uint8), cv2.IMREAD_COLOR) if packet else None
                point, reason = (None, 'undecodable_frame') if image is None else detect(
                    image, matrix, bands, radius, profile['table_width_mm'], profile['table_length_mm'], method)
                timepoint = low = high = error = allowance = None
                wanted = stage.get('desired_mm')
                # Move frames are timed against the plan; stationary frames are pooled per stop.
                if frame.segment in plans:
                    plan = plans[frame.segment]
                    timepoint, low, high = clock.frame(frame.received_s)
                    wanted = planned_center(plan, timepoint)
                    if wanted is None:  # frame before or after the move
                        reason = 'outside_active_motion'
                    else:
                        measured_frames[frame.segment] += 1
                        # The per-motor speed limit bounds Cartesian speed in this CoreXY mapping.
                        allowance = config['firmware']['v_mm_ms'] * max(timepoint - low, high - timepoint) / 1000
                        if point is not None:  # host-receipt-time error
                            error = float(np.linalg.norm(point - wanted))
                    if point is not None:  # keep for the aligned and lag analyses
                        samples[frame.segment].append((timepoint, point))
                elif point is not None:
                    stationary[frame.segment].append(point)
                writer.writerow((frame.segment, frame.number, frame.received_s, timepoint, low, high,
                                 *(wanted if wanted is not None else ('', '')),
                                 *(point if point is not None else ('', '')), error, allowance, reason))
                if image is not None:  # annotate and write the overlay frame
                    label = 'Frame {} | {}'.format(frame.number, stage.get('route', stage['event']))
                    if error is not None:  # show the error, else why there is none
                        label += ' | {:.1f} mm (host receipt)'.format(error)
                    elif reason:
                        label += ' | {}'.format(reason)
                    overlay(image, inverse, point, wanted, label)
                    video.write(image)
    finally:
        video.release()

    # Stationary groups: validation (ground truth) and reference returns.
    refs, validation, stationary_errors = {}, [], []
    for segment, stage in stages.items():
        if stage['event'] not in ('validation', 'reference'):  # only stationary stops
            continue
        group = stage['event'] if stage['event'] == 'validation' else stage['name']
        if len(stationary[segment]) < 30:  # too few detections: record and skip
            stationary_errors.append(dict(segment=segment, valid=len(stationary[segment]), group=group))
            continue
        # Validation stops compare to hand truth; references to the commanded point.
        if stage['event'] == 'validation':
            stats = reference_stats(stationary[segment], stage['ground_truth_mm'])
            stats.update(commanded_mm=list(stage['desired_mm']), detection_rate=len(stationary[segment]) /
                         max(1, sum(1 for frame in frames if frame.segment == segment)))
            validation.append(stats)
        else:
            refs[stage['name']] = reference_stats(stationary[segment], stage['desired_mm'])
    expected_validation = len(config.get('points', {}).get('check', ())) or 5

    correction, rim = rim_correction(validation)
    truth = np.asarray([v['desired_mm'] for v in validation]) if validation else np.zeros((0, 2))
    commanded = np.asarray([v['commanded_mm'] for v in validation]) if validation else np.zeros((0, 2))
    frame_offset = (truth - commanded).mean(axis=0) if validation else np.zeros(2)
    detected = np.asarray([v['center_mm'] for v in validation]) if validation else np.zeros((0, 2))
    raw_offset = (detected - commanded).mean(axis=0) if validation else np.zeros(2)

    lag_ms, lag_curve = estimate_lag(samples, plans, frame_offset, correction)
    variants = dict(raw=path_errors(samples, plans, np.zeros(2), None),
                    corrected=path_errors(samples, plans, frame_offset, correction))
    if lag_ms is not None:  # lag fit succeeded
        variants['lag_compensated'] = path_errors(samples, plans, frame_offset, correction, lag_ms * 1000)
    moves = []
    # Per-move statistics under every error variant.
    for segment, stage in stages.items():
        if stage['event'] != 'move':  # stationary segments handled above
            continue
        expected = max(measured_frames[segment], round(plans[segment].stop_s * fps), 1)
        entry = dict(segment=segment, route=stage['route'], phase=stage.get('phase', 'scheduled'),
                     requested_duration_ms=stage.get('requested_duration_ms'),
                     valid=len(samples[segment]), expected=expected, coverage=len(samples[segment]) / expected)
        for name, errors in variants.items():  # coverage is kept once, at the move level
            stats = move_stats(errors[segment], expected)
            stats.pop('coverage')
            entry[name] = stats
        entry['aligned'] = aligned_errors(samples[segment], plans[segment])
        entry['path_distance'] = path_distance(samples[segment], plans[segment])
        # Backward-compatible top-level fields (raw, host-receipt aligned).
        entry.update(maximum_mm=entry['raw']['maximum_mm'], p95_mm=entry['raw']['p95_mm'],
                     over_20_mm=entry['raw']['over_20_mm'])
        moves.append(entry)
    if not moves:  # nothing to score
        raise ValueError('Expected a captured motion run')

    def worst(name, key):
        """Largest value of a per-move statistic for one error variant."""
        values = [move[name][key] for move in moves if name in move and move[name][key] is not None]
        return max(values) if values else None

    def worst_of(key, field):
        """Largest field of an optional per-move dict (aligned or path_distance)."""
        values = [move[key][field] for move in moves if move.get(key)]
        return max(values) if values else None

    # Hand-measured stops vs commanded, straight from the capture; no camera involved.
    hand_stops = [stage for stage in stages.values() if stage['event'] == 'validation']
    stop_errors = [float(np.linalg.norm(np.subtract(stage['ground_truth_mm'], stage['desired_mm'])))
                   for stage in hand_stops]
    caliper = next((event for event in events if event['event'] == 'caliper_drift'), None)
    faults = next((event for event in events if event['event'] == 'faults'), None)
    video_result = next((event for event in events if event['event'] == 'video_finished'), {})
    fault_delta = faults['end'] - faults['start'] if faults else None
    raw_max = max(rim['raw_errors_mm']) if validation else None
    camera_drift = drift_stats(refs) if len(refs) == 4 else dict(status='inconclusive', references=refs)
    caliper_mm = float(np.hypot(*caliper['offset_mm'])) if caliper else None
    items = dict(
        video=item('pass' if not video_result.get('dropped_frames') and not video_result.get('pending_frames')
                   else 'fail', **video_result),
        detector_raw=item('pass' if len(validation) == expected_validation and raw_max is not None
                          and raw_max <= DETECTOR_LIMIT_MM else 'fail', max_mm=raw_max, limit_mm=DETECTOR_LIMIT_MM,
                          rule='original K6 rule: every validation stop within 5 mm, uncorrected'),
        detector_corrected_loo=item('pass' if rim.get('loo_max_mm') is not None
                                    and rim['loo_max_mm'] <= DETECTOR_LIMIT_MM else 'inconclusive'
                                    if rim.get('loo_max_mm') is None else 'fail',
                                    max_mm=rim.get('loo_max_mm'), limit_mm=DETECTOR_LIMIT_MM),
        coverage=item('pass' if all(move['coverage'] >= COVERAGE_MIN for move in moves) else 'fail',
                      minimum=min(move['coverage'] for move in moves), required=COVERAGE_MIN),
        path_raw=item('pass' if all(move['raw']['over_20_mm'] == 0 for move in moves) else 'fail',
                      max_mm=worst('raw', 'maximum_mm'), p95_worst_move_mm=worst('raw', 'p95_mm'),
                      alignment='host receipt'),
        path_corrected=item('pass' if all(move['corrected']['over_20_mm'] == 0 for move in moves) else 'fail',
                            max_mm=worst('corrected', 'maximum_mm'), p95_worst_move_mm=worst('corrected', 'p95_mm'),
                            alignment='host receipt; rim-plane corrected; static frame offset removed'),
        path_lag_compensated=item('inconclusive' if lag_ms is None else 'estimate',
                                  lag_ms=lag_ms, max_mm=worst('lag_compensated', 'maximum_mm'),
                                  p95_worst_move_mm=worst('lag_compensated', 'p95_mm'),
                                  note='global lag fitted to minimize path error; an estimate, not a measurement'),
        drift_camera=item(camera_drift['status'], radial_mm=camera_drift.get('radial_mm'),
                          allowance_mm=camera_drift.get('repeatability_allowance_mm'), target_mm=DRIFT_TARGET_MM),
        drift_caliper=item('inconclusive' if caliper_mm is None else 'pass' if caliper_mm <= DRIFT_TARGET_MM
                           else 'fail', radial_mm=caliper_mm, target_mm=DRIFT_TARGET_MM,
                           readings_mm=caliper and caliper['readings_mm']),
        step_faults=item('pass' if fault_delta == 0 else 'fail' if fault_delta else 'inconclusive',
                         count=fault_delta),
        trajectory_aligned=item(
            'pass' if all(move['aligned'] and move['aligned']['over_20_mm'] == 0 for move in moves) else 'fail',
            max_mm=worst_of('aligned', 'maximum_mm'), rms_worst_move_mm=worst_of('aligned', 'rms_mm'),
            limit_mm=PATH_LIMIT_MM, shift_ms={phase: [min(values), max(values)] for phase, values in (
                (phase, [m['aligned']['shift_ms'] for m in moves if m['phase'] == phase and m['aligned']])
                for phase in ('scheduled', 'fast')) if values},
            unaligned_moves=[move['route'] for move in moves if not move['aligned']],
            alignment='per move: one time shift fitted to that move (camera minus plan, -60..80 ms); raw '
                      'camera positions'),
        stops_hand=item('pass' if len(hand_stops) == expected_validation and stop_errors
                        and max(stop_errors) <= STOPS_LIMIT_MM else 'fail',
                        max_mm=max(stop_errors) if stop_errors else None, errors_mm=stop_errors,
                        limit_mm=STOPS_LIMIT_MM, note='hand-measured stop minus commanded; no camera'),
        path_distance=item('supporting', camera_to_plan_max_mm=worst_of('path_distance', 'camera_to_plan_mm'),
                           plan_to_camera_max_mm=worst_of('path_distance', 'plan_to_camera_mm'),
                           end_max_mm=worst_of('path_distance', 'end_mm'),
                           note='time-free shape check, both directions, raw; supporting, not gating'),
    )
    # Official verdict is the restated rule (Dec 7). The original rule is reported beside it.
    rule_statuses = {name: 'pass' if all(items[key]['status'] == 'pass' for key in gating) else 'fail'
                     for name, gating in (('restated', RESTATED_GATING), ('original', ORIGINAL_GATING))}
    gating = RESTATED_GATING
    overall = rule_statuses['restated']
    headline_numbers = dict(
        aligned_max_mm=items['trajectory_aligned']['max_mm'], stops_max_mm=items['stops_hand']['max_mm'],
        path_distance_max_mm=max([value for value in (items['path_distance']['camera_to_plan_max_mm'],
                                                      items['path_distance']['plan_to_camera_max_mm'])
                                  if value is not None], default=None),
        original_rule=rule_statuses['original'],
        validation_raw_max_mm=raw_max, validation_loo_max_mm=rim.get('loo_max_mm'),
        min_coverage=items['coverage']['minimum'], path_max_raw_mm=items['path_raw']['max_mm'],
        path_max_corrected_mm=items['path_corrected']['max_mm'], lag_ms=lag_ms,
        path_max_lag_mm=items['path_lag_compensated']['max_mm'],
        drift_camera_mm=camera_drift.get('radial_mm'), drift_caliper_mm=caliper_mm,
        frame_offset_mm=frame_offset.tolist(), step_faults=fault_delta,
        dropped_frames=video_result.get('dropped_frames'))
    result = dict(alignment='host-receipt-aligned', physical_time_status='inconclusive',
                  camera_exposure_to_host_latency='estimated by global lag fit only',
                  clock_anchors_us=clock.anchors, items=items, overall=overall, gating_items=gating,
                  pass_rule=RESTATED_RULE, original_rule=ORIGINAL_RULE, original_gating_items=ORIGINAL_GATING,
                  rule_statuses=rule_statuses,
                  headline_numbers=headline_numbers, validation=validation, rim_correction=rim,
                  frame_offset_mm=frame_offset.tolist(), camera_minus_commanded_mm=raw_offset.tolist(),
                  lag_curve=lag_curve, moves=moves, stationary_errors=stationary_errors,
                  drift=camera_drift, caliper_drift=caliper, mallet_hsv=bands,
                  mallet_hsv_source=hsv_source, detector=method, radius_mm=radius,
                  ring_parameters=RING if method == 'ring' else None,
                  detector_validation_passed=items['detector_raw']['status'] == 'pass',
                  host_receipt_tolerance_passed=rule_statuses['original'] == 'pass',
                  limit_recovery_seen=events[-1]['limit_recovery_seen'])
    (output / 'summary.json').write_text(json.dumps(_finite(result), indent=2, allow_nan=False) + '\n')
    plot(output, result)
    return result


def _finite(value):
    """Recursively convert to strict JSON types, NaN/inf becoming null."""
    if isinstance(value, float) and not math.isfinite(value):  # strict JSON has no NaN
        return None
    if isinstance(value, dict):  # recurse into containers
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):  # sequences become lists
        return [_finite(item) for item in value]
    if hasattr(value, 'tolist'):  # NumPy scalars and arrays
        return _finite(value.tolist())
    return value


def headline(result):
    """One-line K6 result summary for the run record."""
    numbers = result['headline_numbers']

    def mm(value):
        """Format mm to 0.1, or n/a."""
        return 'n/a' if value is None else '{:.1f}'.format(value)

    return ('{}; aligned trajectory max {} mm; stops max {} mm; path distance max {} mm; '
            'original rule {} (validation raw max {} / LOO {} mm; min coverage {:.0%}; path max raw {} corrected {} mm; '
            'lag est {} ms -> {} mm); drift cam {} caliper {} mm; faults {}; dropped {}').format(
        result['overall'], mm(numbers['aligned_max_mm']), mm(numbers['stops_max_mm']),
        mm(numbers['path_distance_max_mm']), numbers['original_rule'],
        mm(numbers['validation_raw_max_mm']), mm(numbers['validation_loo_max_mm']),
        numbers['min_coverage'], mm(numbers['path_max_raw_mm']), mm(numbers['path_max_corrected_mm']),
        mm(numbers['lag_ms']), mm(numbers['path_max_lag_mm']), mm(numbers['drift_camera_mm']),
        mm(numbers['drift_caliper_mm']), numbers['step_faults'], numbers['dropped_frames'])


def plot(output, result):
    """Bar chart of each move's max path error, aligned and host-receipt, against 20 mm."""
    plt = pyplot()
    if plt is None:  # no matplotlib
        return None
    moves = result['moves']
    figure, axis = plt.subplots(figsize=(8, 3.8))
    labels = ['{}{}'.format('S ' if move['phase'] == 'scheduled' else 'F ', move['route']) for move in moves]
    series = (('aligned', 'C0', 'aligned to move start (official)'),
              ('raw', 'C7', 'host-receipt time (original rule)'))
    for offset, (name, color, label) in enumerate(series):  # side-by-side bars per move
        values = [move[name]['maximum_mm'] if move.get(name) else None for move in moves]
        positions = [index + (offset - .5) * .38 for index, value in enumerate(values) if value is not None]
        if positions:  # skip a series with no values
            axis.bar(positions, [value for value in values if value is not None], width=.38, color=color,
                     label=label)
    axis.axhline(PATH_LIMIT_MM, color='k', linestyle='--', linewidth=1, label='20 mm limit')
    axis.set_xticks(range(len(moves)))
    axis.set_xticklabels(labels, rotation=90, fontsize=6)
    axis.set_ylabel('Max path error per move (mm)')
    axis.set_title('K6 trajectory error per move (S = 1,500 ms scheduled, F = fastest)')
    axis.legend(loc='best', fontsize=7)
    path = output / 'k6_path_error.png'
    save_figure(figure, path)
    plt.close(figure)
    return path


def report_path(capture, output):
    """The report's summary.json path, relative to the capture folder when inside it."""
    output = output / 'summary.json'
    try:
        return output.resolve().relative_to(capture.resolve()).as_posix()
    except ValueError:
        return str(output)


def main():
    """Analyze a K6 capture, print the verdict items and record the result in its run folder."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--radius-mm', type=float, required=True, help='Measured radius of the visible red rim')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--detector', choices=DETECTORS, default='ring',
                        help='ring: fit only the outer rim edge, skipping the arm and chain (default, '
                             'official from Dec 7); arc: fit the rim circle to every contour point; '
                             'blob: centroid of the largest red contour')
    parser.add_argument('--mallet-hsv', type=json.loads, metavar='JSON',
                        help='Override the capture HSV bands (ring defaults to RING_BANDS), e.g. '
                             '[{"lower": [165, 130, 30], "upper": [179, 255, 255]}]')
    args = parser.parse_args()
    if not math.isfinite(args.radius_mm) or args.radius_mm <= 0:  # reject bad radius
        parser.error('--radius-mm must be positive and finite')
    managed = bool(read_meta(args.capture))  # a benchmark-results run folder
    output = args.output or args.capture / 'k6-report'
    try:
        result = analyze(args.capture, output, args.radius_mm,
                         args.mallet_hsv, args.detector)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        if managed:  # record the failure in the run folder
            finish_run(args.capture, dict(error=str(error)), 'invalid', 'analysis failed: {}'.format(error))
        parser.exit(1, 'K6 analysis failed: {}\n'.format(error))
    print(json.dumps(_finite(result['items']), indent=2, allow_nan=False))
    if managed:  # record the verdict in the run folder
        finish_run(args.capture, dict(items=result['items'], headline_numbers=result['headline_numbers'],
                                      detector=args.detector, report=report_path(args.capture, output)),
                   result['overall'], headline(result))
    return 0 if result['overall'] == 'pass' else 2


if __name__ == '__main__':  # run as a script
    sys.exit(main())

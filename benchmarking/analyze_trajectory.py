"""K6 analysis: score the mallet video against the exact Pico trajectories.

Reports, for the report figure and the touchscreen:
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
    if len(points) < 30:
        return None
    sample = points[np.linspace(0, len(points) - 1, 14, dtype=int)]
    candidates = []
    for a, b in combinations(sample, 2):
        chord = b - a
        length = np.linalg.norm(chord)
        if not .5 * radius <= length <= 2 * radius:
            continue
        height = math.sqrt(max(0., radius**2 - length**2 / 4))
        normal = np.array([-chord[1], chord[0]]) / length
        candidates.extend(((a + b) / 2 + normal * height, (a + b) / 2 - normal * height))
    if not candidates:
        return None
    candidates = np.asarray(candidates)
    residual = abs(np.linalg.norm(points[None, :, :] - candidates[:, None, :], axis=2) - radius)
    counts = np.sum(residual <= 2., axis=1)
    best = int(np.argmax(counts))
    if counts[best] < max(24, .42 * len(points)):
        return None
    center = candidates[best].copy()
    if np.any((counts >= .96 * counts[best]) & (np.linalg.norm(candidates - center, axis=1) > 8)):
        return None
    for _ in range(4):
        delta = center - points
        distance = np.linalg.norm(delta, axis=1)
        inliers = (abs(distance - radius) <= 2.) & (distance > 0)
        if np.count_nonzero(inliers) < 24:
            return None
        unit = delta[inliers] / distance[inliers, None]
        correction, _, _, singular = np.linalg.lstsq(unit, radius - distance[inliers], rcond=-1)
        if singular[-1] < .25 * singular[0]:
            return None
        center += correction
    return center


DETECTORS = ('arc', 'blob')


def blob_center(points):
    """Area centroid (mm) of a contour already projected onto the table plane."""
    polygon = np.asarray(points, np.float32).reshape(-1, 1, 2)
    moments = cv2.moments(polygon)
    if moments['m00'] <= 0:
        return None
    return np.array([moments['m10'] / moments['m00'], moments['m01'] / moments['m00']])


def detect(image, matrix, bands, radius, width, length, method='arc'):
    """Mallet center in table mm, or (None, reason).

    arc: fit the visible rim circle of the given radius (one fit allowed per frame).
    blob: area centroid of the largest red contour that is no wider than the rim. The arm
    and perspective hide part of the rim, so this is biased toward the visible part; the
    rim-plane correction absorbs a constant bias, not one that changes across the table.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for band in bands:
        mask |= cv2.inRange(hsv, tuple(band['lower']), tuple(band['upper']))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
    centers, blobs = [], []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 150:
            continue
        points = project(matrix, contour[:, 0])
        if not np.isfinite(points).all() or max(np.ptp(points, axis=0)) > 2.4 * radius:
            continue
        center = fit_arc(points, radius) if method == 'arc' else blob_center(points)
        if center is not None and 0 <= center[0] <= width and 0 <= center[1] <= length:
            centers.append(center)
            blobs.append(area)
    if method == 'blob':
        if not centers:
            return None, 'no_red_blob'
        return centers[int(np.argmax(blobs))], ''
    if len(centers) != 1:
        return None, 'ambiguous_red_arc' if centers else 'no_reliable_red_arc'
    return centers[0], ''


class Clock:
    def __init__(self, before, after):
        self.anchors = []
        for samples in (before, after):
            best = min(samples, key=lambda item: item['host_receive_ns'] - item['host_send_ns'])
            lo, hi = (best[key] / 1000 for key in ('host_send_ns', 'host_receive_ns'))
            self.anchors.append(((lo + hi) / 2, best['pico_us'] - hi, best['pico_us'] - lo))
        if self.anchors[0][0] >= self.anchors[1][0]:
            raise ValueError('Clock brackets are not ordered')

    def frame(self, host_s):
        first, last = self.anchors
        host_us = host_s * 1e6
        lower_delta, upper_delta = (
            np.interp(host_us, [first[0], last[0]], [first[index], last[index]])
            for index in (1, 2))
        low, high = host_us + lower_delta, host_us + upper_delta
        return (low + high) / 2, low, high


def reference_stats(centers, desired):
    if len(centers) < 30:
        raise ValueError('A stationary group needs 30 valid camera detections')
    points = np.asarray(centers[:30])
    median = np.median(points, axis=0)
    offsets = median - desired
    return dict(center_mm=median.tolist(), desired_mm=list(desired), offset_mm=offsets.tolist(),
                radial_mm=float(np.linalg.norm(offsets)),
                spread_p95_mm=float(np.percentile(np.linalg.norm(points - median, axis=1), 95)))


def planned_center(plan, pico_us):
    elapsed = (pico_us - plan.start_us) / 1e6
    if not 0 <= elapsed <= plan.stop_s:
        return None
    position, _ = plan.evaluate(elapsed)
    return position


def drift_stats(groups):
    before = [groups[f'before_{i}'] for i in range(1, 4)]
    after = groups['after']
    baseline = np.asarray([group['center_mm'] for group in before])
    delta = np.asarray(after['center_mm']) - np.median(baseline, axis=0)
    drift = float(np.linalg.norm(delta))
    repeatability = max(float(np.linalg.norm(a - b)) for a, b in combinations(baseline, 2))
    uncertainty = repeatability + max(group['spread_p95_mm'] for group in before) + after['spread_p95_mm']
    status = 'inconclusive'
    if uncertainty < 1:
        if drift + uncertainty <= 1:
            status = 'pass'
        elif drift - uncertainty > 1:
            status = 'fail'
    return dict(status=status, delta_mm=delta.tolist(), radial_mm=drift,
                repeatability_mm=repeatability, repeatability_allowance_mm=uncertainty, references=groups)


def overlay(image, inverse, measured, wanted, label):
    for center, color in ((wanted, (255, 220, 0)), (measured, (0, 255, 0))):
        if center is not None:
            pt = tuple(np.rint(project(inverse, [center])[0]).astype(int))
            cv2.circle(image, pt, 6, color, 2)
    if measured is not None and wanted is not None:
        a, b = np.rint(project(inverse, [wanted, measured])).astype(int)
        cv2.line(image, tuple(a), tuple(b), (255, 255, 255), 2)
    cv2.putText(image, label, (20, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)




PATH_LIMIT_MM = 20.
DETECTOR_LIMIT_MM = 5.
COVERAGE_MIN = .9
DRIFT_TARGET_MM = 1.
LAG_SEARCH_MS = np.arange(0., 60.5, .5)
LAG_GUARD_US = 60000  # frames this close to a move's ends are skipped when estimating lag


def fit_affine(source, target):
    """Least-squares affine map (3x2) taking source points to target points."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    design = np.column_stack((source, np.ones(len(source))))
    solution = np.linalg.lstsq(design, target, rcond=-1)[0]
    return solution


def apply_affine(matrix, points):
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
    if len(validation) < 4:
        report['reason'] = 'need at least 4 validation stops for a leave-one-out affine fit'
        return None, report
    loo = []
    for index in range(len(validation)):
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
    for segment, rows in samples.items():
        plan = plans[segment]
        errors = []
        for pico_us, point in rows:
            wanted = planned_center(plan, pico_us - lag_us)
            if wanted is None:
                continue
            seen = point if correction is None else apply_affine(correction, point)[0]
            errors.append(float(np.linalg.norm(seen - (np.asarray(wanted) + offset))))
        result[segment] = errors
    return result


def estimate_lag(samples, plans, offset, correction):
    """Single global camera lag minimizing RMS path error over interior motion frames."""
    interior = {}
    for segment, rows in samples.items():
        plan = plans[segment]
        start, stop = plan.start_us + LAG_GUARD_US, plan.start_us + plan.stop_s * 1e6 - LAG_GUARD_US
        interior[segment] = [(t, p) for t, p in rows if start <= t <= stop]
    if sum(map(len, interior.values())) < 30:
        return None, []
    curve = []
    for lag_ms in LAG_SEARCH_MS:
        errors = [e for values in path_errors(interior, plans, offset, correction, lag_ms * 1000).values()
                  for e in values]
        curve.append((float(lag_ms), float(np.sqrt(np.mean(np.square(errors)))) if errors else None))
    valid = [item for item in curve if item[1] is not None]
    return min(valid, key=lambda item: item[1])[0], curve


def move_stats(errors, expected):
    ordered = sorted(errors)
    return dict(maximum_mm=ordered[-1] if ordered else None, p95_mm=nearest_rank(ordered, .95),
                over_20_mm=sum(value > PATH_LIMIT_MM for value in ordered),
                coverage=len(ordered) / expected if expected else 0.)


def item(status, **fields):
    return dict(fields, status=status)


def analyze(capture, output, radius, bands=None, method='arc'):
    events = [json.loads(line) for line in (capture / 'capture.jsonl').read_text().splitlines()]
    if not events or events[-1]['event'] != 'complete':
        raise ValueError('Capture did not complete. Inspect capture.jsonl for its invalidation reason.')
    config = next(event for event in events if event['event'] == 'config')
    hsv_source = config.get('mallet_hsv_source', 'puck')
    if bands is None:
        bands = config['red_hsv']
    else:
        hsv_source = 'analysis_override'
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
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid recorded video frame rate')
    frames = read_index(source)
    output.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(output / 'overlay.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not video.isOpened():
        raise RuntimeError('Cannot open K6 overlay encoder')

    try:
        packet_path, index_path = source / 'frames.mjpg', output / 'frames.csv'
        with packet_path.open('rb') as packets, index_path.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('segment', 'frame', 'host_receipt_s', 'estimated_pico_us', 'pico_low_us',
                             'pico_high_us', 'desired_x_mm', 'desired_y_mm', 'detected_x_mm',
                             'detected_y_mm', 'error_mm', 'clock_allowance_mm', 'reason'))
            for frame in frames:
                stage = stages[frame.segment]
                packets.seek(frame.offset)
                packet = packets.read(frame.nbytes)
                image = cv2.imdecode(np.frombuffer(packet, dtype=np.uint8), cv2.IMREAD_COLOR) if packet else None
                point, reason = (None, 'undecodable_frame') if image is None else detect(
                    image, matrix, bands, radius, profile['table_width_mm'], profile['table_length_mm'], method)
                timepoint = low = high = error = allowance = None
                wanted = stage.get('desired_mm')
                if frame.segment in plans:
                    plan = plans[frame.segment]
                    timepoint, low, high = clock.frame(frame.received_s)
                    wanted = planned_center(plan, timepoint)
                    if wanted is None:
                        reason = 'outside_active_motion'
                    else:
                        measured_frames[frame.segment] += 1
                        # The per-motor speed limit bounds Cartesian speed in this CoreXY mapping.
                        allowance = config['firmware']['v_mm_ms'] * max(timepoint - low, high - timepoint) / 1000
                        if point is not None:
                            error = float(np.linalg.norm(point - wanted))
                    if point is not None:
                        samples[frame.segment].append((timepoint, point))
                elif point is not None:
                    stationary[frame.segment].append(point)
                writer.writerow((frame.segment, frame.number, frame.received_s, timepoint, low, high,
                                 *(wanted if wanted is not None else ('', '')),
                                 *(point if point is not None else ('', '')), error, allowance, reason))
                if image is not None:
                    label = 'Frame {} | {}'.format(frame.number, stage.get('route', stage['event']))
                    if error is not None:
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
        if stage['event'] not in ('validation', 'reference'):
            continue
        group = stage['event'] if stage['event'] == 'validation' else stage['name']
        if len(stationary[segment]) < 30:
            stationary_errors.append(dict(segment=segment, valid=len(stationary[segment]), group=group))
            continue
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
    if lag_ms is not None:
        variants['lag_compensated'] = path_errors(samples, plans, frame_offset, correction, lag_ms * 1000)
    moves = []
    for segment, stage in stages.items():
        if stage['event'] != 'move':
            continue
        expected = max(measured_frames[segment], round(plans[segment].stop_s * fps), 1)
        entry = dict(segment=segment, route=stage['route'], phase=stage.get('phase', 'scheduled'),
                     requested_duration_ms=stage.get('requested_duration_ms'),
                     valid=len(samples[segment]), expected=expected, coverage=len(samples[segment]) / expected)
        for name, errors in variants.items():
            stats = move_stats(errors[segment], expected)
            stats.pop('coverage')
            entry[name] = stats
        # Backward-compatible top-level fields (raw, host-receipt aligned).
        entry.update(maximum_mm=entry['raw']['maximum_mm'], p95_mm=entry['raw']['p95_mm'],
                     over_20_mm=entry['raw']['over_20_mm'])
        moves.append(entry)
    if not moves:
        raise ValueError('Expected a captured motion run')

    def worst(name, key):
        values = [move[name][key] for move in moves if name in move and move[name][key] is not None]
        return max(values) if values else None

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
    )
    # Overall verdict uses the original K6 rule (raw detector check, coverage,
    # raw host-receipt path error), plus no dropped frames and no step faults.
    gating = ('detector_raw', 'coverage', 'path_raw', 'video', 'step_faults')
    overall = 'pass' if all(items[name]['status'] == 'pass' for name in gating) else 'fail'
    headline_numbers = dict(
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
                  headline_numbers=headline_numbers, validation=validation, rim_correction=rim,
                  frame_offset_mm=frame_offset.tolist(), camera_minus_commanded_mm=raw_offset.tolist(),
                  lag_curve=lag_curve, moves=moves, stationary_errors=stationary_errors,
                  drift=camera_drift, caliper_drift=caliper, mallet_hsv=bands,
                  mallet_hsv_source=hsv_source, detector=method, radius_mm=radius,
                  detector_validation_passed=items['detector_raw']['status'] == 'pass',
                  host_receipt_tolerance_passed=overall == 'pass',
                  limit_recovery_seen=events[-1]['limit_recovery_seen'])
    (output / 'summary.json').write_text(json.dumps(_finite(result), indent=2, allow_nan=False) + '\n')
    plot(output, result)
    return result


def _finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    if hasattr(value, 'tolist'):
        return _finite(value.tolist())
    return value


def headline(result):
    numbers = result['headline_numbers']

    def mm(value):
        return 'n/a' if value is None else '{:.1f}'.format(value)

    return ('{}; validation raw max {} / LOO {} mm; min coverage {:.0%}; path max raw {} corrected {} mm; '
            'lag est {} ms -> {} mm; drift cam {} caliper {} mm; faults {}; dropped {}').format(
        result['overall'], mm(numbers['validation_raw_max_mm']), mm(numbers['validation_loo_max_mm']),
        numbers['min_coverage'], mm(numbers['path_max_raw_mm']), mm(numbers['path_max_corrected_mm']),
        mm(numbers['lag_ms']), mm(numbers['path_max_lag_mm']), mm(numbers['drift_camera_mm']),
        mm(numbers['drift_caliper_mm']), numbers['step_faults'], numbers['dropped_frames'])


def plot(output, result):
    plt = pyplot()
    if plt is None:
        return None
    moves = result['moves']
    figure, axis = plt.subplots(figsize=(8, 3.8))
    labels = ['{}{}'.format('S ' if move['phase'] == 'scheduled' else 'F ', move['route']) for move in moves]
    for offset, (name, color) in enumerate((('raw', 'C0'), ('corrected', 'C1'), ('lag_compensated', 'C2'))):
        values = [move[name]['maximum_mm'] if name in move else None for move in moves]
        positions = [index + (offset - 1) * .27 for index, value in enumerate(values) if value is not None]
        if positions:
            axis.bar(positions, [value for value in values if value is not None], width=.27, color=color,
                     label=name.replace('_', ' '))
    axis.axhline(PATH_LIMIT_MM, color='k', linestyle='--', linewidth=1, label='20 mm limit')
    axis.set_xticks(range(len(moves)))
    axis.set_xticklabels(labels, rotation=90, fontsize=6)
    axis.set_ylabel('Max path error per move (mm)')
    axis.set_title('K6 path error (S = 1,500 ms scheduled, F = fastest)')
    axis.legend(loc='best', fontsize=7)
    path = output / 'k6_path_error.png'
    save_figure(figure, path)
    plt.close(figure)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--radius-mm', type=float, required=True, help='Measured radius of the visible red rim')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--detector', choices=DETECTORS, default='arc',
                        help='arc: fit the rim circle (default); blob: centroid of the largest red contour')
    parser.add_argument('--mallet-hsv', type=json.loads, metavar='JSON',
                        help='Override the capture HSV bands, e.g. '
                             '[{"lower": [165, 130, 30], "upper": [179, 255, 255]}]')
    args = parser.parse_args()
    if not math.isfinite(args.radius_mm) or args.radius_mm <= 0:
        parser.error('--radius-mm must be positive and finite')
    managed = bool(read_meta(args.capture))  # a benchmark-results run folder
    try:
        result = analyze(args.capture, args.output or args.capture / 'k6-report', args.radius_mm,
                         args.mallet_hsv, args.detector)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        if managed:
            finish_run(args.capture, dict(error=str(error)), 'invalid', 'analysis failed: {}'.format(error))
        parser.exit(1, 'K6 analysis failed: {}\n'.format(error))
    print(json.dumps(_finite(result['items']), indent=2, allow_nan=False))
    if managed:
        finish_run(args.capture, dict(items=result['items'], headline_numbers=result['headline_numbers'],
                                      report='k6-report/summary.json'), result['overall'], headline(result))
    return 0 if result['overall'] == 'pass' else 2


if __name__ == '__main__':
    sys.exit(main())

"""Score K6 video against the exact Pico trajectory at estimated frame times."""
import argparse
import csv
from itertools import combinations
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

from benchmark_io import REFACTOR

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
        correction, _, _, singular = np.linalg.lstsq(unit, radius - distance[inliers], rcond=None)
        if singular[-1] < .25 * singular[0]:
            return None
        center += correction
    return center


def detect(image, matrix, bands, radius, width, length):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for band in bands:
        mask |= cv2.inRange(hsv, tuple(band['lower']), tuple(band['upper']))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    centers = []
    for contour in contours:
        if cv2.contourArea(contour) < 150:
            continue
        points = project(matrix, contour[:, 0])
        if not np.isfinite(points).all() or max(np.ptp(points, axis=0)) > 2.4 * radius:
            continue
        center = fit_arc(points, radius)
        if center is not None and 0 <= center[0] <= width and 0 <= center[1] <= length:
            centers.append(center)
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


def analyze(capture, output, radius):
    events = [json.loads(line) for line in (capture / 'capture.jsonl').read_text().splitlines()]
    if not events or events[-1]['event'] != 'complete':
        raise ValueError('Capture did not complete. Inspect capture.jsonl for its invalidation reason.')
    config = next(item for item in events if item['event'] == 'config')
    profile = config['profile']
    matrix = np.asarray(profile['matrix'])
    inverse = np.linalg.inv(matrix)
    stages = {item['segment']: item for item in events if 'segment' in item}
    groups = {segment: [] for segment in stages}
    measured_frames = {segment: 0 for segment in stages}
    plans = {segment: Plan.decode(stage['trajectory']) for segment, stage in stages.items()
             if stage['event'] == 'move'}
    clocks = {item['phase']: item['samples'] for item in events if item['event'] == 'clock'}
    clock = Clock(clocks['before'], clocks['after'])
    width, height = profile['image_size']
    source = capture / 'rink-video'
    metadata = json.loads((source / 'metadata.json').read_text())
    fps = metadata['fps']
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid recorded video frame rate')
    frames = read_index(source)
    output.mkdir(parents=True)
    video = cv2.VideoWriter(str(output / 'overlay.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not video.isOpened():
        raise RuntimeError('Cannot open K6 overlay encoder')

    try:
        with (source / 'frames.mjpg').open('rb') as packets, (output / 'frames.csv').open('x', newline='') as stream:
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
                    image, matrix, config['red_hsv'], radius, profile['table_width_mm'], profile['table_length_mm'])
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
                            groups[frame.segment].append((error, allowance))
                elif point is not None:
                    groups[frame.segment].append(point)
                writer.writerow((frame.segment, frame.number, frame.received_s, timepoint, low, high,
                                 *(wanted if wanted is not None else ('', '')),
                                 *(point if point is not None else ('', '')), error, allowance, reason))
                if image is not None:
                    label = f'Frame {frame.number} | {stage.get("route", stage["event"])}'
                    if error is not None:
                        label += f' | {error:.1f} mm (host receipt)'
                    elif reason:
                        label += f' | {reason}'
                    overlay(image, inverse, point, wanted, label)
                    video.write(image)
    finally:
        video.release()

    moves, refs, validation, stationary_errors = [], {}, [], []
    for segment, stage in stages.items():
        if stage['event'] == 'validation':
            if len(groups[segment]) < 30:
                stationary_errors.append(dict(segment=segment, valid=len(groups[segment]), group='validation'))
                continue
            validation.append(reference_stats(groups[segment], stage['ground_truth_mm']))
        elif stage['event'] == 'reference':
            if len(groups[segment]) < 30:
                stationary_errors.append(dict(segment=segment, valid=len(groups[segment]), group=stage['name']))
                continue
            refs[stage['name']] = reference_stats(groups[segment], stage['desired_mm'])
        else:
            values = groups[segment]
            expected = max(measured_frames[segment], round(plans[segment].stop_s * fps), 1)
            errors = [error for error, _ in values]
            moves.append(dict(segment=segment, route=stage['route'], valid=len(values), expected=expected,
                              coverage=len(values) / expected,
                              maximum_mm=max(errors, default=None),
                              p95_mm=float(np.percentile(errors, 95)) if errors else None,
                              over_20_mm=sum(value > 20 for value in errors),
                              max_upper_clock_only_mm=max((e + a for e, a in values), default=None),
                              max_lower_clock_only_mm=max((max(0., e - a) for e, a in values), default=None)))
    if not moves:
        raise ValueError('Expected a captured motion run')
    detector_ok = len(validation) == 5 and max(group['radial_mm'] for group in validation) <= 5
    nominal_pass = detector_ok and all(move['coverage'] >= .9 and not move['over_20_mm'] for move in moves)
    result = dict(alignment='host-receipt-aligned', physical_time_status='inconclusive',
                  camera_exposure_to_host_latency='unbounded', clock_anchors_us=clock.anchors,
                  detector_validation_passed=detector_ok, validation=validation, moves=moves,
                  host_receipt_tolerance_passed=nominal_pass, stationary_errors=stationary_errors,
                  drift=drift_stats(refs) if detector_ok and len(refs) == 4 else dict(status='inconclusive',
                                                                                     references=refs),
                  limit_recovery_seen=events[-1]['limit_recovery_seen'])
    (output / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--radius-mm', type=float, required=True, help='Measured radius of the visible red rim')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.radius_mm) or args.radius_mm <= 0:
        parser.error('--radius-mm must be positive and finite')
    try:
        result = analyze(args.capture, args.output or args.capture / 'k6-report', args.radius_mm)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f'K6 analysis failed: {error}\n')
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result['host_receipt_tolerance_passed'] else 2


if __name__ == '__main__':
    sys.exit(main())

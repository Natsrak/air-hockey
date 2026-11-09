"""Characterize camera delivery and table-plane coverage; no motor connections."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

TRACKING = Path(__file__).resolve().parents[1] / 'puckTracking'
sys.path.insert(0, str(TRACKING))
from nano.vision import Camera, camera_arguments, validate_mode
from auto_calibrate import detect_landmarks, measured_profile
from calibration import project


def timing_summary(timestamps):
    intervals = np.diff(timestamps)
    if not len(intervals):
        return {'delivered_fps': None, 'interval_count': 0}
    median = float(np.median(intervals))
    return dict(delivered_fps=float(1 / np.mean(intervals)),
                interval_count=len(intervals),
                interval_ms={key: float(value * 1000) for key, value in zip(
                    ['min', 'median', 'p95', 'max', 'std'],
                    [intervals.min(), median, np.percentile(intervals, 95), intervals.max(), intervals.std()])},
                gaps_over_1_5x_median=int(np.sum(intervals > 1.5 * median)))


def coverage(frame, measurements_path):
    measurements = json.loads(measurements_path.read_text())
    if measurements.get('version') != 1 or measurements.get('units') != 'mm':
        raise ValueError('Expected version-1 millimeter rink measurements')
    zone = measurements['zone_dots']
    points, _, _ = detect_landmarks(frame)
    h, w = frame.shape[:2]
    profile = measured_profile(points, [w, h], zone['width_spacing_mm'],
                               zone['length_spacing_mm'], zone['side_offset_mm'], zone['end_offset_mm'])
    matrix = np.asarray(profile['matrix'])
    corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    denominators = np.c_[corners, np.ones(4)] @ matrix[2]
    if np.min(denominators) * np.max(denominators) <= 0:
        raise ValueError('Image crosses the table-plane horizon; finite footprint unavailable')
    footprint = project(matrix, corners)
    border = project(np.linalg.inv(matrix), [[0, 0], [profile['table_width_mm'], 0],
                     [profile['table_width_mm'], profile['table_length_mm']], [0, profile['table_length_mm']]])
    annotated = frame.copy()
    cv2.polylines(annotated, [np.int32(border)], True, (255, 0, 255), 2)
    for point, name in zip(points, profile['names']):
        cv2.circle(annotated, tuple(np.int32(point)), 8, (0, 255, 0), 2)
        cv2.putText(annotated, name, tuple(np.int32(point)), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 0), 1)
    return dict(status='unreviewed automatic estimate', profile=profile,
                image_corners_table_mm=footprint.tolist(),
                table_corners_in_image=bool(np.all((border >= 0) & (border <= [w-1, h-1]))),
                note='Footprint is extrapolated on the table plane, not angular FOV; inspect labels and boundary.'), annotated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    camera_arguments(parser)
    parser.add_argument('--attempts', type=int, default=3, help='Camera open attempts')
    parser.add_argument('--warmup', type=float, default=5, help='Seconds to wait for startup frames per attempt')
    parser.add_argument('--seconds', type=float, default=20)
    parser.add_argument('--settle-seconds', type=float, default=2)
    parser.add_argument('--preview', action='store_true', help='Display frames; GUI overhead affects timing')
    parser.add_argument('--auto-calibrate', action='store_true', help='Estimate coverage from final frame after timing')
    parser.add_argument('--measurements', type=Path, default=TRACKING/'configs/rink_measurements.json')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'runs')
    args = parser.parse_args()
    validate_mode(args)
    if not np.isfinite([args.seconds, args.settle_seconds]).all() or args.seconds <= 0 or args.settle_seconds < 0:
        parser.error('seconds must be positive and settle-seconds nonnegative (both finite)')
    if args.attempts < 1 or not np.isfinite(args.warmup) or args.warmup <= 0:
        parser.error('attempts and warmup must be positive')
    run = args.output / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run.mkdir(parents=True, exist_ok=False)
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), requested={
        key: getattr(args, key) for key in ['source', 'backend', 'width', 'height', 'fps']},
        preview=args.preview, timestamp_basis='Host perf_counter immediately after read; not sensor exposure timestamps',
        angular_fov_degrees=None, status='starting', opencv_version=cv2.__version__)
    camera = Camera(args)
    timestamps = []
    frame = None
    failures = 0
    settle_failures = 0
    phase = 'opening'
    try:
        camera.open()
        camera.read()  # Discard the startup frame cached by the shared camera helper.
        phase = 'settling'
        deadline = time.perf_counter() + args.settle_seconds
        while time.perf_counter() < deadline:
            ok, settled = camera.cap.read()
            if not (ok and settled is not None and settled.size):
                settle_failures += 1
                time.sleep(.02)
        cap = camera.cap
        report['backend'] = cap.getBackendName()
        properties = {'width': cv2.CAP_PROP_FRAME_WIDTH, 'height': cv2.CAP_PROP_FRAME_HEIGHT,
                      'fps': cv2.CAP_PROP_FPS, 'fourcc': cv2.CAP_PROP_FOURCC,
                      'exposure': cv2.CAP_PROP_EXPOSURE, 'auto_exposure': cv2.CAP_PROP_AUTO_EXPOSURE,
                      'gain': cv2.CAP_PROP_GAIN, 'focus': cv2.CAP_PROP_FOCUS,
                      'autofocus': cv2.CAP_PROP_AUTOFOCUS, 'buffer_size': cv2.CAP_PROP_BUFFERSIZE}
        report['reported_properties'] = {name: (float(value) if np.isfinite(value) else None)
                                         for name, prop in properties.items() for value in [cap.get(prop)]}
        report['property_note'] = 'Driver values are backend-specific; zero may mean unsupported. Requested settings are not guarantees.'
        phase = 'measuring'
        consecutive_failures = 0
        start = time.perf_counter()
        with (run/'frames.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['attempt', 'read_start_s', 'read_end_s', 'read_duration_s', 'ok', 'width', 'height'])
            attempt = 0
            while time.perf_counter() - start < args.seconds:
                before = time.perf_counter()
                ok, captured = cap.read()
                after = time.perf_counter()
                valid = bool(ok and captured is not None and captured.size)
                attempt += 1
                writer.writerow([attempt, before-start, after-start, after-before, int(valid),
                                 captured.shape[1] if valid else '', captured.shape[0] if valid else ''])
                if not valid:
                    failures += 1
                    consecutive_failures += 1
                    if consecutive_failures >= 10:
                        raise RuntimeError('Ten consecutive failed reads; ending run without reconnecting across timing data')
                    time.sleep(.02)
                    continue
                consecutive_failures = 0
                if frame is not None and captured.shape != frame.shape:
                    raise RuntimeError('Frame dimensions changed during measurement')
                frame = captured
                timestamps.append(after-start)
                if args.preview:
                    cv2.imshow('Physics camera test: q stops', frame)
                    if cv2.waitKey(1) & 255 in (ord('q'), 27):
                        break
        camera.close()
        report['capture_released'] = True
        phase = 'saving'
        report['status'] = 'completed' if len(timestamps) >= 2 else 'insufficient frames'
        if frame is not None:
            report['actual_image_size'] = list(frame.shape[1::-1])
            if not cv2.imwrite(str(run/'frame.png'), frame):
                raise OSError('Could not save frame')
            if args.auto_calibrate:
                try:
                    report['coverage'], annotated = coverage(frame, args.measurements)
                    if not cv2.imwrite(str(run/'coverage.png'), annotated):
                        raise OSError('Could not save coverage preview')
                except (ValueError, cv2.error) as error:
                    report['coverage'] = dict(status='failed', error=str(error))
    except KeyboardInterrupt:
        report['status'] = 'interrupted'
    except Exception as error:
        report.update(status='failed', failure_stage=phase, error=str(error))
    finally:
        camera.close()
        report.update(capture_released=True, open_attempts=camera.open_attempts,
                      startup_read_failures=camera.startup_read_failures, settle_failed_reads=settle_failures)
        if args.preview:
            cv2.destroyAllWindows()
        report.update(timing=timing_summary(timestamps), valid_frames=len(timestamps), failed_reads=failures)
        (run/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print(json.dumps(report, indent=2))
        print('Saved:', run)
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())

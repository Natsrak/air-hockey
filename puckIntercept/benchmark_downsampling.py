"""No-motor timing experiment on the Jetson, using the live camera and fresh calibration."""
import argparse
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'puckTracking'), str(ROOT)]
from puckIntercept.camera import LatestCamera, decode_packet
from puckIntercept.processing import tracking_matrix, detector_settings
from diagnostics import load_settings, DEFAULT_CONFIG
from nano.vision import analyze_red
from calibration import project
from auto_calibrate import detect_landmarks, measured_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='/dev/video0')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--seconds-per-mode', type=float, default=4)
    args = parser.parse_args()
    if not np.isfinite(args.seconds_per_mode) or args.seconds_per_mode <= 0:
        parser.error('Positive duration required')
    settings, _ = load_settings(args.config)
    measurements = json.loads((ROOT/'puckTracking/configs/rink_measurements.json').read_text())
    camera = LatestCamera(args.source)
    rows = []
    try:
        camera.open()
        camera.read()
        # Identical native packet for each resolution's geometry comparison.
        with camera.condition:
            raw = camera.latest[0].copy()
        full = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        # Timing does not require visible landmarks. Geometry comparison is
        # optional and uses the same packet at each decode resolution.
        matrix = reference = None
        try:
            full_points = detect_landmarks(full)[0]
            z = measurements['zone_dots']
            profile = measured_profile(full_points, full.shape[1::-1], z['width_spacing_mm'],
                                       z['length_spacing_mm'], z['side_offset_mm'], z['end_offset_mm'])
            matrix = np.asarray(profile['matrix'])
            reference = project(matrix, full_points)
        except ValueError:
            print('Landmarks unavailable: timing only; geometry check will be null', flush=True)
        for divisor, flag in [(1, cv2.IMREAD_COLOR), (2, cv2.IMREAD_REDUCED_COLOR_2), (4, cv2.IMREAD_REDUCED_COLOR_4)]:
            transform = tracking_matrix(matrix, divisor) if matrix is not None else None
            hsv = detector_settings(settings['hsv'], divisor)
            image, _ = decode_packet(raw, divisor)
            try:
                if transform is None:
                    raise ValueError('No landmark reference')
                points = detect_landmarks(image)[0]
                error = float(np.max(np.linalg.norm(project(transform, points)-reference, axis=1)))
            except ValueError:
                error = None
            decode, detect, age = [], [], []
            start = time.monotonic()
            sequence = camera.sequence
            while time.monotonic()-start < args.seconds_per_mode:
                image = camera.read(divisor)
                decode.append(camera.decode_ms)
                before = time.monotonic()
                analyze_red(image, hsv)
                detect.append((time.monotonic()-before)*1000)
                age.append((time.monotonic()-camera.received)*1000)
            elapsed = time.monotonic()-start
            row = dict(divisor=divisor, width=image.shape[1], height=image.shape[0], frames=len(age),
                       decode_strategy=camera.decode_strategy,
                       processed_fps=len(age)/elapsed, native_capture_fps=(camera.sequence-sequence)/elapsed,
                       decode_median_ms=float(np.median(decode)), detection_median_ms=float(np.median(detect)),
                       observation_age_median_ms=float(np.median(age)), observation_age_p95_ms=float(np.percentile(age,95)),
                       same_frame_landmark_max_difference_mm=error)
            rows.append(row)
            print(json.dumps(row), flush=True)
        result = dict(mode='1280x720 MJPEG 120 FPS, full field of view', motors='no serial connection opened',
                      note='Observation age begins at host packet receipt, excluding sensor/USB exposure latency; landmark check is not moving-puck accuracy', results=rows)
        (Path(__file__).parent/'benchmark_downsampling.json').write_text(json.dumps(result, indent=2)+'\n')
    finally:
        camera.close()


if __name__ == '__main__':
    main()

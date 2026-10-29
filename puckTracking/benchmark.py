import argparse
import csv
import statistics
import time
from pathlib import Path

import cv2
import numpy as np


def ms_stats(values):
    if not values:
        return 'n/a'
    a = np.asarray(values, dtype=float)
    return f'mean={a.mean():.2f} ms, p50={np.percentile(a,50):.2f} ms, p95={np.percentile(a,95):.2f} ms, max={a.max():.2f} ms'


def main():
    parser = argparse.ArgumentParser(description='Single-camera red puck performance benchmark')
    parser.add_argument('--seconds', type=float, default=20)
    parser.add_argument('--preview', action='store_true', help='Display camera and mask (adds display overhead)')
    parser.add_argument('--csv', default='logs/benchmark.csv')
    parser.add_argument('--min-area', type=float, default=300)
    args = parser.parse_args()

    
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        raise RuntimeError("Cannot open Arducam camera 0")

    # Request lower resolution and higher frame rate
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    cap.set(cv2.CAP_PROP_FPS, 120)

    print("Backend:", cap.getBackendName())
    print("Reported width:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    print("Reported height:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print("Reported FPS:", cap.get(cv2.CAP_PROP_FPS))
    if not cap.isOpened():
        raise RuntimeError('Could not open Arducam at camera index 0')
    print('Backend:', cap.getBackendName())
    print('Resolution:', cap.get(cv2.CAP_PROP_FRAME_WIDTH), 'x', cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print('Reported FPS:', cap.get(cv2.CAP_PROP_FPS))
    print('Preview:', args.preview)

    lower1 = np.array([0, 100, 80], dtype=np.uint8)
    upper1 = np.array([10, 255, 255], dtype=np.uint8)
    lower2 = np.array([170, 100, 80], dtype=np.uint8)
    upper2 = np.array([179, 255, 255], dtype=np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    out = Path(args.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ['frame', 'read_end_monotonic_s', 'read_ms', 'hsv_ms', 'threshold_ms',
              'morphology_ms', 'contours_ms', 'processing_ms', 'loop_ms',
              'detected', 'x_px', 'y_px', 'radius_px', 'area_px2']
    samples = {k: [] for k in ('read_ms', 'hsv_ms', 'threshold_ms', 'morphology_ms', 'contours_ms', 'processing_ms', 'loop_ms')}
    frame_no = 0
    detected_count = 0
    failed = False
    start = time.perf_counter()
    prev_loop_start = None

    try:
        with out.open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            while time.perf_counter() - start < args.seconds:
                loop_start = time.perf_counter()
                ok, frame = cap.read()
                read_end = time.perf_counter()
                if not ok or frame is None:
                    print('Frame read failed; stopping benchmark.')
                    failed = True
                    break
                frame_no += 1

                t0 = time.perf_counter()
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                t1 = time.perf_counter()
                mask = cv2.bitwise_or(cv2.inRange(hsv, lower1, upper1), cv2.inRange(hsv, lower2, upper2))
                t2 = time.perf_counter()
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                t3 = time.perf_counter()
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                contour = max(contours, key=cv2.contourArea) if contours else None
                area = cv2.contourArea(contour) if contour is not None else 0.0
                found = area >= args.min_area
                if found:
                    (x, y), radius = cv2.minEnclosingCircle(contour)
                    detected_count += 1
                else:
                    x = y = radius = None
                t4 = time.perf_counter()

                row = {
                    'frame': frame_no,
                    'read_end_monotonic_s': read_end,
                    'read_ms': (read_end - loop_start)*1000,
                    'hsv_ms': (t1 - t0)*1000,
                    'threshold_ms': (t2 - t1)*1000,
                    'morphology_ms': (t3 - t2)*1000,
                    'contours_ms': (t4 - t3)*1000,
                    'processing_ms': (t4 - t0)*1000,
                    'loop_ms': (loop_start - prev_loop_start)*1000 if prev_loop_start is not None else '',
                    'detected': int(found),
                    'x_px': round(x, 2) if found else '',
                    'y_px': round(y, 2) if found else '',
                    'radius_px': round(radius, 2) if found else '',
                    'area_px2': round(area, 2) if found else '',
                }
                writer.writerow(row)
                for key in samples:
                    if row[key] != '':
                        samples[key].append(row[key])
                prev_loop_start = loop_start

                if args.preview:
                    if found:
                        cv2.circle(frame, (int(x), int(y)), int(radius), (0, 255, 0), 2)
                    cv2.imshow('Camera', frame)
                    cv2.imshow('Red mask', mask)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
    finally:
        elapsed = time.perf_counter() - start
        cap.release()
        cv2.destroyAllWindows()

    print(f'Frames: {frame_no}; elapsed: {elapsed:.2f} s; effective FPS: {frame_no / elapsed:.2f}')
    print(f'Puck detected in {detected_count} frames')
    for key, vals in samples.items():
        print(f'{key}: {ms_stats(vals)}')
    print('Capture-to-detection software processing time is processing_ms; it EXCLUDES sensor/USB/buffer age.')
    print('CSV:', out)
    if failed:
        print('Capture failed during the benchmark; consider unplugging and reconnecting before retrying.')


if __name__ == '__main__':
    main()

"""Camera reliability checks and calibrated red-puck tracking."""
import argparse
import csv
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


def source_value(value):
    return int(value) if value.isdecimal() else value


class Camera:
    """Own one capture; require actual frames and release before every retry."""
    def __init__(self, args):
        self.args = args
        self.cap = None
        self.pending = None

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.pending = None

    def open(self):
        self.close()
        backend = self.args.backend
        if backend == 'auto':
            backend = 'avfoundation' if platform.system() == 'Darwin' else ('v4l2' if platform.system() == 'Linux' else 'any')
        api = {'avfoundation': cv2.CAP_AVFOUNDATION, 'v4l2': cv2.CAP_V4L2,
               'gstreamer': cv2.CAP_GSTREAMER, 'any': cv2.CAP_ANY}[backend]
        try:
            for attempt in range(1, self.args.attempts + 1):
                print(f'Opening {self.args.source!r} via {backend}, attempt {attempt}/{self.args.attempts}', flush=True)
                self.cap = cv2.VideoCapture(source_value(self.args.source), api)
                if self.cap.isOpened():
                    # Leave the default mode alone unless a mode was explicitly requested.
                    for value, prop in [(self.args.width, cv2.CAP_PROP_FRAME_WIDTH),
                                        (self.args.height, cv2.CAP_PROP_FRAME_HEIGHT),
                                        (self.args.fps, cv2.CAP_PROP_FPS)]:
                        if value is not None and not self.cap.set(prop, value):
                            print(f'Warning: camera rejected property {prop}={value}', flush=True)
                    deadline = time.monotonic() + self.args.warmup
                    while time.monotonic() < deadline:
                        ok, frame = self.cap.read()
                        if ok and frame is not None and frame.size:
                            self.pending = frame
                            h, w = frame.shape[:2]
                            print(f'Connected: {self.cap.getBackendName()}, {w}x{h}, reported FPS {self.cap.get(cv2.CAP_PROP_FPS):.1f}', flush=True)
                            return
                        time.sleep(.05)
                self.close()
                if attempt < self.args.attempts:
                    time.sleep(self.args.retry_delay)
            raise RuntimeError('No valid frames. Check camera selection, camera permission, other camera apps, USB cable and power. Try the second camera with --source INDEX.')
        except BaseException:
            self.close()
            raise

    def read(self):
        if self.pending is not None:
            frame, self.pending = self.pending, None
            return frame
        for _ in range(self.args.read_failures):
            ok, frame = self.cap.read()
            if ok and frame is not None and frame.size:
                return frame
            time.sleep(.02)
        print('Frame delivery stopped; reopening camera.', flush=True)
        self.open()
        return self.read()


def table_transform(points, width, length):
    points = np.asarray(points, np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError('Four finite corner coordinates required')
    if not np.isfinite([width, length]).all() or min(width, length) <= 0:
        raise ValueError('Table dimensions must be positive and finite')
    if not cv2.isContourConvex(points.reshape(-1, 1, 2)) or abs(cv2.contourArea(points)) < 100:
        raise ValueError('Click four distinct table corners in perimeter order')
    target = np.float32([[0, 0], [width, 0], [width, length], [0, length]])
    return cv2.getPerspectiveTransform(points, target)


def detect(frame, polygon=None):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 130, 30]), np.array([8, 255, 255]))
    mask |= cv2.inRange(hsv, np.array([172, 130, 30]), np.array([179, 255, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    if polygon is not None:
        roi = np.zeros_like(mask)
        cv2.fillConvexPoly(roi, np.int32(polygon), 255)
        mask &= roi
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / perimeter ** 2 if perimeter else 0
        if area >= 300 and circularity >= .65:
            (x, y), radius = cv2.minEnclosingCircle(contour)
            candidates.append((circularity, x, y, radius))
    return (max(candidates) if candidates else None), mask


def calibrate(args, camera):
    frame = camera.read()
    points = []
    name = 'Table calibration'
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([x, y])
    cv2.setMouseCallback(name, click)
    print('Click origin, +X corner, opposite corner, +Y corner. ENTER saves; r resets; q cancels.')
    while True:
        shown = frame.copy()
        for i, point in enumerate(points):
            cv2.circle(shown, tuple(point), 6, (0, 255, 0), -1)
            cv2.putText(shown, str(i + 1), tuple(point), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imshow(name, shown)
        key = cv2.waitKey(20) & 0xff
        if key in (ord('q'), 27):
            return
        if key == ord('r'):
            points.clear()
        if key in (10, 13) and len(points) == 4:
            table_transform(points, args.width_cm, args.length_cm)
            data = dict(points=points, width_cm=args.width_cm, length_cm=args.length_cm,
                        image_size=list(frame.shape[1::-1]), source=args.source)
            Path(args.calibration).write_text(json.dumps(data, indent=2) + '\n')
            print(f'Saved {args.calibration}')
            return


def track(args, camera):
    calibration = None
    transform = polygon = None
    if args.calibration:
        calibration = json.loads(Path(args.calibration).read_text())
        if calibration['source'] != args.source:
            raise ValueError('Calibration belongs to a different camera source; recalibrate')
        polygon = calibration['points']
        transform = table_transform(polygon, calibration['width_cm'], calibration['length_cm'])
    path = Path(args.csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(['timestamp_utc', 'frame', 'detected', 'x_px', 'y_px', 'x_cm', 'y_cm'])
        start = last_report = time.monotonic()
        count = 0
        while args.seconds is None or time.monotonic() - start < args.seconds:
            frame = camera.read()
            if calibration and list(frame.shape[1::-1]) != calibration['image_size']:
                raise RuntimeError('Frame size differs from table calibration; recalibrate at this camera mode')
            puck, mask = detect(frame, polygon)
            count += 1
            x = y = x_cm = y_cm = None
            label = 'Puck not detected'
            if puck:
                _, x, y, radius = puck
                label = f'Puck: ({x:.1f}, {y:.1f}) px'
                if transform is not None:
                    x_cm, y_cm = map(float, cv2.perspectiveTransform(np.float32([[[x, y]]]), transform)[0, 0])
                    label = f'Puck: ({x_cm:.1f}, {y_cm:.1f}) cm'
                cv2.circle(frame, (round(x), round(y)), round(radius), (0, 255, 0), 2)
            writer.writerow([datetime.now(timezone.utc).isoformat(), count, bool(puck), x, y, x_cm, y_cm])
            if time.monotonic() - last_report >= .5:
                print(label, flush=True)
                output.flush()
                last_report = time.monotonic()
            if not args.headless:
                cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 0), 2)
                cv2.imshow('Puck tracker', frame)
                cv2.imshow('Red mask', mask)
                if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                    break
    print(f'Saved {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='0', help='Camera index, Linux device path, or GStreamer pipeline')
    parser.add_argument('--backend', choices=['auto', 'any', 'avfoundation', 'v4l2', 'gstreamer'], default='auto')
    parser.add_argument('--width', type=int)
    parser.add_argument('--height', type=int)
    parser.add_argument('--fps', type=float)
    parser.add_argument('--attempts', type=int, default=3)
    parser.add_argument('--warmup', type=float, default=5)
    parser.add_argument('--retry-delay', type=float, default=1)
    parser.add_argument('--read-failures', type=int, default=10)
    sub = parser.add_subparsers(dest='command', required=True)
    diagnostic = sub.add_parser('diagnose')
    diagnostic.add_argument('--cycles', type=int, default=10)
    diagnostic.add_argument('--frames', type=int, default=30)
    cal = sub.add_parser('calibrate')
    cal.add_argument('--width-cm', type=float, required=True)
    cal.add_argument('--length-cm', type=float, required=True)
    cal.add_argument('--calibration', default='table_calibration.json')
    run = sub.add_parser('track')
    run.add_argument('--calibration', help='Omit for pixel-only troubleshooting')
    run.add_argument('--csv', default=f'logs/puck_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}.csv')
    run.add_argument('--headless', action='store_true')
    run.add_argument('--seconds', type=float)
    args = parser.parse_args()
    for field in ('width', 'height', 'fps', 'attempts', 'warmup', 'read_failures', 'cycles', 'frames', 'seconds', 'width_cm', 'length_cm'):
        value = getattr(args, field, None)
        if value is not None and (not np.isfinite(value) or value <= 0):
            parser.error(f'--{field.replace("_", "-")} must be positive and finite')
    if not np.isfinite(args.retry_delay) or args.retry_delay < 0:
        parser.error('--retry-delay must be nonnegative and finite')
    camera = Camera(args)
    try:
        if args.command == 'diagnose':
            passed = 0
            for cycle in range(args.cycles):
                try:
                    camera.open()
                    # Read directly: reconnects must not disguise a failed diagnostic cycle.
                    for _ in range(args.frames):
                        ok, frame = camera.cap.read()
                        if not ok or frame is None or not frame.size:
                            raise RuntimeError('Frame dropped during diagnostic')
                    passed += 1
                    print(f'Cycle {cycle + 1}: PASS', flush=True)
                except RuntimeError as error:
                    print(f'Cycle {cycle + 1}: FAIL: {error}', flush=True)
                finally:
                    camera.close()
                time.sleep(args.retry_delay)
            print(f'{passed}/{args.cycles} cycles passed (startup retries allowed).', flush=True)
            return 0 if passed == args.cycles else 1
        camera.open()
        if args.command == 'calibrate':
            calibrate(args, camera)
        else:
            track(args, camera)
    finally:
        camera.close()
        if args.command == 'calibrate' or (args.command == 'track' and not args.headless):
            cv2.destroyAllWindows()
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('Stopped; camera released.')
    except (RuntimeError, ValueError, OSError, cv2.error) as error:
        raise SystemExit(str(error))

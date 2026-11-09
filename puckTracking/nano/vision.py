"""Shared camera capture and red-puck detection for the Nano tools."""
import argparse
import platform
import time
import cv2
import numpy as np

def source_value(value):
    return int(value) if value.isdecimal() else value

class Camera:
    """Own one capture; require actual frames and release before every retry."""
    def __init__(self, args, capture_factory=None):
        self.args = args
        self.capture_factory = capture_factory
        self.cap = None
        self.pending = None
        self.read_failures_total = 0
        self.startup_read_failures = 0
        self.open_attempts = 0
        self.reconnects = 0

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
                self.open_attempts += 1
                self.cap = (self.capture_factory or cv2.VideoCapture)(source_value(self.args.source), api)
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
                        self.startup_read_failures += 1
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
            self.read_failures_total += 1
            time.sleep(.02)
        self.reconnects += 1
        print('Frame delivery stopped; reopening camera.', flush=True)
        self.open()
        return self.read()

DEFAULT_HSV = {
    'ranges': [dict(lower=[0, 130, 30], upper=[4, 255, 255]),
               dict(lower=[175, 130, 30], upper=[179, 255, 255])],
    'kernel_size': 5, 'min_area_px2': 300, 'min_circularity': .65,
}


def analyze_red(frame, settings=None, polygon=None):
    """Measure every red contour; passing these baseline checks is not identity."""
    settings = DEFAULT_HSV if settings is None else settings
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(frame.shape[:2], np.uint8)
    for band in settings['ranges']:
        mask |= cv2.inRange(hsv, np.array(band['lower'], np.uint8), np.array(band['upper'], np.uint8))
    size = int(settings['kernel_size'])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    if polygon is not None:
        roi = np.zeros_like(mask)
        cv2.fillConvexPoly(roi, np.int32(polygon), 255)
        mask &= roi
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    candidates = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))
        circularity = float(4*np.pi*area/perimeter**2) if perimeter else 0.0
        (x, y), radius = cv2.minEnclosingCircle(contour)
        reasons = []
        if area < settings['min_area_px2']:
            reasons.append('area too small')
        if perimeter <= 0:
            reasons.append('zero perimeter')
        if circularity < settings['min_circularity']:
            reasons.append('not circular enough')
        candidates.append(dict(id=len(candidates)+1, x_px=float(x), y_px=float(y),
                               radius_px=float(radius), area_px2=area, circularity=circularity,
                               accepted=not reasons, reasons=reasons, contour=contour))
    return candidates, mask


def detect(frame, polygon=None):
    """Legacy best-circle API retained for existing trackers."""
    candidates, mask = analyze_red(frame, polygon=polygon)
    eligible = [(c['circularity'], c['x_px'], c['y_px'], c['radius_px'])
                for c in candidates if c['accepted']]
    return (max(eligible) if eligible else None), mask


def camera_arguments(parser):
    parser.add_argument('--source', default='0')
    parser.add_argument('--backend', choices=['auto', 'any', 'avfoundation', 'v4l2', 'gstreamer'], default='auto')
    parser.add_argument('--width', type=int)
    parser.add_argument('--height', type=int)
    parser.add_argument('--fps', type=float)
    parser.set_defaults(attempts=3, warmup=5, retry_delay=1, read_failures=10)


def validate_mode(args):
    for name in ('width', 'height', 'fps'):
        value = getattr(args, name)
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError(name + ' must be positive and finite')

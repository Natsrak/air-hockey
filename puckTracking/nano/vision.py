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
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / perimeter ** 2 if perimeter else 0
        if area >= 300 and circularity >= .65:
            (x, y), radius = cv2.minEnclosingCircle(contour)
            candidates.append((circularity, x, y, radius))
    return (max(candidates) if candidates else None), mask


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

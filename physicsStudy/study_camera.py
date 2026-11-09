"""Shared study capture and calibration helpers; reuses puckTracking algorithms."""
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np

TRACKING = Path(__file__).resolve().parents[1]/'puckTracking'
sys.path.insert(0, str(TRACKING))
from nano.vision import Camera, validate_mode
from auto_calibrate import detect_landmarks, measured_profile
from calibration import project, draw_axes


def open_camera(args):
    validate_mode(args)
    if args.fourcc and (sys.platform != 'linux' or args.backend not in ('auto', 'v4l2')):
        raise ValueError('Explicit FOURCC requires Linux/V4L2')
    def factory(*a, **kw):
        cap = cv2.VideoCapture(*a, **kw)
        if args.fourcc and cap.isOpened() and not cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.fourcc)):
            cap.release()
            raise RuntimeError('Camera rejected FOURCC')
        return cap
    camera = Camera(args, capture_factory=factory)
    camera.open()
    return camera


def camera_metadata(args):
    return {name: getattr(args, name) for name in ['source', 'backend', 'width', 'height', 'fps', 'fourcc']}


def capture_frame(camera, settle_seconds=2):
    camera.read()  # Discard cached startup frame.
    deadline = time.perf_counter()+settle_seconds
    frame = None
    while time.perf_counter() < deadline or frame is None:
        ok, frame = camera.cap.read()
        if not ok or frame is None or not frame.size:
            raise RuntimeError('Camera read failed during calibration capture')
    return frame


def automatic_profile(frame, measurements_path):
    measurements = json.loads(Path(measurements_path).read_text())
    if measurements.get('version') != 1 or measurements.get('units') != 'mm':
        raise ValueError('Use version-1 millimeter rink measurements')
    zone = measurements['zone_dots']
    points, mask, candidates = detect_landmarks(frame, min_saturation=80)
    profile = measured_profile(points, frame.shape[1::-1], zone['width_spacing_mm'],
        zone['length_spacing_mm'], zone['side_offset_mm'], zone['end_offset_mm'])
    matrix = np.asarray(profile['matrix'])
    border = project(np.linalg.inv(matrix), [[0, 0], [profile['table_width_mm'], 0],
        [profile['table_width_mm'], profile['table_length_mm']], [0, profile['table_length_mm']]])
    h, w = frame.shape[:2]
    profile['table_corners_in_image'] = bool(np.all((border >= 0) & (border <= [w-1, h-1])))
    profile['center_error_mm'] = float(np.linalg.norm(profile['center_error_xy_mm']))
    if profile['center_error_mm'] > 5:
        raise ValueError('Independent center error exceeds 5 mm: {:.2f}'.format(profile['center_error_mm']))
    profile['reviewed'] = False
    profile['blue_min_saturation'] = 80
    profile['measurements_source'] = str(Path(measurements_path).resolve())
    annotated = frame.copy()
    cv2.polylines(annotated, [np.int32(border)], True, (255, 0, 255), 2)
    draw_axes(annotated, matrix)
    for point, name in zip(points, profile['names']):
        cv2.circle(annotated, tuple(np.int32(point)), 8, (0, 255, 0), 2)
        cv2.putText(annotated, name, tuple(np.int32(point)), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 0), 1)
    return profile, annotated, mask

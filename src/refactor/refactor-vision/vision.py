"""Camera capture and vision diagnostics for RL interception."""
import argparse
from contextlib import ExitStack
import itertools
import json
import math
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np

DEFAULT_CONFIG = Path(__file__).with_name('settings.json')
NAMES = [
    'O-top (right upper)',
    'O-bottom (right lower)',
    'D-top (left upper)',
    'D-bottom (left lower)',
    'Center blue dot',
    'Upper-left table origin',
]


def add_opponent_tracking_flags(parser):
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument('--opponent-tracking', action='store_true', default=None,
                       help='Enable green opponent-paddle diagnostics')
    flags.add_argument('--no-opponent-tracking', dest='opponent_tracking', action='store_false',
                       help='Disable green opponent-paddle diagnostics')


CAMERA_FORMATS = ('MJPG', 'YUYV')
# The one default for gameplay and every benchmark. On the Jetson, CPU MJPEG decode
# took ~32 ms per frame against ~13 ms for YUYV (docs/work_summaries/Dec6_yuy2-k2-results.md).
# macOS AVFoundation delivers decoded BGR, so the V4L2 format does not apply there.
DEFAULT_CAMERA_FORMAT = 'YUYV'


def load_settings(path, *, opponent_tracking=None, camera_format=None):
    settings = json.loads(path.read_text())

    def field(section, key, valid, description):
        values = settings.get(section) if isinstance(settings, dict) else None
        value = values.get(key) if isinstance(values, dict) else None
        if not valid(value):
            raise ValueError(f'{section}.{key} must be {description}')
        return value

    def positive(value):
        return type(value) in (int, float) and math.isfinite(value) and value > 0

    def positive_int(value):
        return type(value) is int and value > 0

    field(
        'camera',
        'source',
        lambda v: isinstance(v, str) and bool(v.strip()),
        'a nonempty device path or index string',
    )
    for key in ('width', 'height'):
        field('camera', key, positive_int, 'a positive integer')
    options = settings['camera']
    if camera_format is not None:
        options['format'] = camera_format
    elif sys.platform == 'darwin':
        options['format'] = 'MJPG'  # AVFoundation ignores the V4L2 format setting.
    else:
        options['format'] = options.get('format', DEFAULT_CAMERA_FORMAT)
    field('camera', 'format', lambda v: v in CAMERA_FORMATS, 'MJPG or YUYV')
    if options['format'] == 'YUYV' and options['width'] % 2:
        raise ValueError('YUYV requires an even camera width')
    for key in ('fps', 'stall_timeout_s', 'max_age_ms'):
        field('camera', key, positive, 'positive and finite')
    field(
        'camera', 'downsample', lambda v: type(v) is int and v in (1, 2, 4, 8), 'one of 1, 2, 4, 8'
    )
    for key in ('width_mm', 'length_mm'):
        field('table', key, positive, 'positive and finite')
    for key in ('width_spacing_mm', 'length_spacing_mm', 'side_offset_mm', 'end_offset_mm'):
        field('zone_dots', key, positive, 'positive and finite')
    zone, table = settings['zone_dots'], settings['table']
    for axis, offset in [('width', 'side'), ('length', 'end')]:
        extent = zone[f'{axis}_spacing_mm'] + 2 * zone[f'{offset}_offset_mm']
        if not math.isclose(extent, table[f'{axis}_mm'], abs_tol=0.01):
            raise ValueError(f'table.{axis}_mm disagrees with symmetric zone dot measurements')
    for key in ('timeout_s', 'center_error_mm', 'drift_mm'):
        field('calibration', key, positive, 'positive and finite')
    field('calibration', 'stable_frames', positive_int, 'a positive integer')
    for key in (
        'min_dot_area_fraction', 'max_dot_area_fraction', 'min_dot_circularity',
        'min_dot_coverage', 'min_dot_aspect_ratio', 'min_layout_area_fraction',
        'max_normalized_center_error', 'min_center_area_ratio',
    ):
        field('calibration', key, lambda v: positive(v) and v <= 1, 'in (0, 1]')
    limits = settings['calibration']
    if limits['min_dot_area_fraction'] >= limits['max_dot_area_fraction']:
        raise ValueError('calibration.min_dot_area_fraction must be below max_dot_area_fraction')
    field('calibration', 'max_corner_area_ratio', lambda v: positive(v) and v >= 1, 'at least 1')
    field(
        'calibration', 'max_dot_candidates',
        lambda v: type(v) is int and 5 <= v <= 32, 'an integer between 5 and 32',
    )
    field('test', 'seconds', positive, 'positive and finite')
    field('test', 'one_dimensional', lambda v: type(v) is bool, 'true or false')
    field(
        'test', 'defensive_line_margin_mm',
        lambda v: type(v) in (int, float) and math.isfinite(v)
        and 0 <= v < table['length_mm'] - zone['end_offset_mm'],
        'nonnegative with the resulting cutoff inside the rink',
    )
    field(
        'test', 'log', lambda v: v is None or isinstance(v, str) and bool(v.strip()),
        'null or a nonempty log path',
    )
    def valid_band(band):
        if not isinstance(band, dict):
            return False
        lower, upper = band.get('lower'), band.get('upper')
        if not all(isinstance(edge, list) and len(edge) == 3 for edge in (lower, upper)):
            return False
        return all(
            type(lo) is int and type(hi) is int and 0 <= lo <= hi <= limit
            for lo, hi, limit in zip(lower, upper, (179, 255, 255))
        )

    field('calibration', 'blue_hsv', valid_band, 'ordered OpenCV HSV bounds')
    field(
        'calibration',
        'blue_kernel_size',
        lambda v: positive_int(v) and v % 2 == 1,
        'a positive odd integer',
    )
    def validate_detector(section):
        field(section, 'kernel_size', lambda v: positive_int(v) and v % 2 == 1,
              'a positive odd integer')
        field(section, 'min_area_px2', positive, 'positive and finite')
        field(section, 'min_circularity',
              lambda v: type(v) in (int, float) and 0 <= v <= 1, 'between 0 and 1')
        field(section, 'ranges',
              lambda v: isinstance(v, list) and bool(v) and all(map(valid_band, v)),
              'a nonempty list of ordered OpenCV HSV bounds')

    validate_detector('hsv')
    section = 'opponent_paddle'
    if opponent_tracking is False:
        if isinstance(settings.get(section), dict):
            settings[section]['enabled'] = False
        else:
            settings.pop(section, None)
    elif section in settings or opponent_tracking is True:
        try:
            enabled = opponent_tracking is True or field(section, 'enabled', lambda v: type(v) is bool,
                                                         'true or false')
            if enabled:
                field(section, 'sample_interval_s', positive, 'positive and finite')
                settings[section].setdefault('occlusion_hold_s', 1.5)
                field(section, 'occlusion_hold_s', positive, 'positive and finite')
                validate_detector(section)
                settings[section]['enabled'] = True
        except (ValueError, OverflowError) as error:
            if opponent_tracking is True:
                raise ValueError(f'Cannot enable opponent paddle tracking: {error}') from error
            print(f'Opponent paddle tracking disabled: {error}', file=sys.stderr, flush=True)
            settings.pop('opponent_paddle')
    return settings


def jpeg_geometry(packet):
    """Read the start-of-frame dimensions before a reduced decode can round them."""
    data = memoryview(packet).cast('B')
    if len(data) < 2 or data[0] != 255 or data[1] != 216:
        raise RuntimeError('Camera packet is missing the JPEG start marker')
    pos = 2
    frame_markers = (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                     0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF)
    while pos + 3 < len(data) and data[pos] == 255:
        marker = data[pos + 1]
        if marker == 255:
            pos += 1
            continue
        length = (data[pos + 2] << 8) | data[pos + 3]
        end = pos + 2 + length
        if marker in (0, 0xDA, 0xD9) or length < 2 or end > len(data):
            break
        if marker in frame_markers and length >= 8:
            height = (data[pos + 5] << 8) | data[pos + 6]
            width = (data[pos + 7] << 8) | data[pos + 8]
            return width, height
        pos = end
    raise RuntimeError('Camera JPEG has no valid frame header')


def decode_packet(packet, divisor, width=1280, height=720):
    flags = {
        1: cv2.IMREAD_COLOR,
        2: cv2.IMREAD_REDUCED_COLOR_2,
        4: cv2.IMREAD_REDUCED_COLOR_4,
        8: cv2.IMREAD_REDUCED_COLOR_8,
    }
    geometry = jpeg_geometry(packet)
    if geometry != (width, height):
        raise RuntimeError(f'Camera image size changed to {geometry}; expected {(width, height)}')
    decoded = cv2.imdecode(packet, flags[divisor])
    expected = ((width + divisor - 1) // divisor, (height + divisor - 1) // divisor)
    strategy = 'native_reduced_decode' if divisor > 1 else 'full_decode'
    # JetPack's patched JPEG decoder may ignore OpenCV's reduced-decode flag.
    if decoded is not None and divisor > 1 and decoded.shape[1::-1] == (width, height):
        decoded = cv2.resize(decoded, expected, interpolation=cv2.INTER_AREA)
        strategy = 'full_decode_then_resize'
    if decoded is None or decoded.shape[1::-1] != expected:
        raise RuntimeError('Camera JPEG decode failed or image size changed')
    return decoded, strategy


class LatestCamera:
    def __init__(self, source, width=1280, height=720, fps=120, stall_timeout_s=2, max_age_s=0.12,
                 *, camera_format='MJPG'):
        self.source, self.width, self.height, self.fps = source, width, height, fps
        self.camera_format = camera_format
        self.stall_timeout_s, self.max_age_s = stall_timeout_s, max_age_s
        self.cap = None
        self.received = None
        self.condition = threading.Condition()
        self.latest = None
        self.sequence = self.consumed = 0
        self.error = None
        self.stopping = False
        self.worker = None
        self.decode_ms = 0
        self.decode_strategy = None
        self.decoded_capture = sys.platform == 'darwin'
        self.paddle_calibration = None
        self.paddle_tracking = {}
        self.packet_sink = None
        self.negotiated = None

    def set_packet_sink(self, sink):
        with self.condition:
            self.packet_sink = sink

    def open(self):
        source = int(self.source) if str(self.source).isdigit() else self.source
        try:
            if self.decoded_capture:
                if self.camera_format == 'YUYV':
                    raise ValueError('Raw YUYV capture requires the Linux V4L2 backend')
                self._open_avfoundation(source)
            else:
                self._open_v4l2(source)
        except Exception:
            self.close()
            raise
        self.worker = threading.Thread(target=self._capture, daemon=True)
        self.worker.start()

    def _open_avfoundation(self, source):
        if not isinstance(source, int):
            raise ValueError('macOS needs a camera index. Set CAMERA to the external camera index.')
        self.cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
        if not self.cap.isOpened():
            raise RuntimeError(f'Cannot open macOS camera index {source}. Check Camera permission and the index.')
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not all(math.isfinite(value) and value > 0 for value in (width, height)):
            raise RuntimeError('macOS camera did not report a valid frame size')
        self.width, self.height = int(width), int(height)
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.negotiated = dict(backend='avfoundation', format='BGR', width=self.width, height=self.height,
                               fps=fps if math.isfinite(fps) and fps > 0 else None)
        rate = f'{fps:g} FPS reported' if math.isfinite(fps) and fps > 0 else 'FPS unavailable'
        print(f'CAMERA {self.width}x{self.height} AVFoundation BGR, {rate} '
              f'({self.fps:g} requested), index {source}', flush=True)

    def _open_v4l2(self, source):
        self.cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        fourcc = cv2.VideoWriter_fourcc(*self.camera_format)
        for prop, value in [
            (cv2.CAP_PROP_FOURCC, fourcc),
            (cv2.CAP_PROP_FRAME_WIDTH, self.width),
            (cv2.CAP_PROP_FRAME_HEIGHT, self.height),
            (cv2.CAP_PROP_FPS, self.fps),
        ]:
            self.cap.set(prop, value)
        actual = [
            self.cap.get(p)
            for p in (
                cv2.CAP_PROP_FRAME_WIDTH,
                cv2.CAP_PROP_FRAME_HEIGHT,
                cv2.CAP_PROP_FPS,
                cv2.CAP_PROP_FOURCC,
            )
        ]
        if not self.cap.isOpened() or any(
            not math.isfinite(a) or abs(a - b) > 0.5
            for a, b in zip(actual, [self.width, self.height, self.fps, fourcc])
        ):
            raise RuntimeError(f'Camera did not negotiate {self.camera_format} '
                               f'{self.width}x{self.height} @ {self.fps:g} FPS: {actual}')
        self.negotiated = dict(backend='v4l2', format=self.camera_format, width=int(actual[0]),
                               height=int(actual[1]), fps=actual[2])
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.set(cv2.CAP_PROP_CONVERT_RGB, 0):
            raise RuntimeError(f'Camera backend must deliver native {self.camera_format} frames')
        print(
            'CAMERA {}x{} {} @ {} FPS requested/reported; full frame, no crop'.format(
                self.width, self.height, self.camera_format, self.fps
            ),
            flush=True,
        )

    def _capture(self):
        try:
            while not self.stopping:
                ok, frame = self.cap.read()
                received = time.monotonic()
                if not ok or frame is None:
                    raise RuntimeError('Camera read failed')
                if self.decoded_capture:
                    if frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
                        raise RuntimeError(f'Unexpected BGR camera frame: {frame.shape}, {frame.dtype}')
                elif self.camera_format == 'YUYV':
                    if frame.dtype != np.uint8 or frame.size != self.width * self.height * 2:
                        raise RuntimeError(f'Unexpected YUYV camera frame: {frame.shape}, {frame.dtype}')
                elif frame.size < 2 or frame.flat[0] != 255 or frame.flat[1] != 216:
                    raise RuntimeError('Camera did not deliver a native MJPEG packet')
                with self.condition:
                    self.latest = (frame, received)
                    self.sequence += 1
                    if self.packet_sink is not None:
                        self.packet_sink(self.sequence, received, frame)
                    self.condition.notify_all()
        except Exception as error:
            with self.condition:
                self.error = error
                self.condition.notify_all()
        finally:
            if self.stopping and self.cap is not None:
                self.cap.release()
                self.cap = None

    def read(self, divisor=1):
        if divisor not in (1, 2, 4, 8):
            raise ValueError('Camera downsample divisor must be 1, 2, 4 or 8')
        with self.condition:
            deadline = time.monotonic() + self.stall_timeout_s
            while self.sequence == self.consumed and self.error is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('Camera capture stalled')
                self.condition.wait(remaining)
            if self.error:
                raise self.error
            frame, self.received = self.latest
            self.consumed = self.sequence
            age = time.monotonic() - self.received
            if age > self.max_age_s:
                raise RuntimeError(f'Stale camera frame at {age * 1000:.1f} ms')
        started = time.monotonic()
        if self.decoded_capture or self.camera_format == 'YUYV':
            if self.decoded_capture:
                self.decode_strategy = 'avfoundation-bgr'
            else:
                frame = cv2.cvtColor(frame.reshape(self.height, self.width, 2), cv2.COLOR_YUV2BGR_YUY2)
                self.decode_strategy = 'yuyv-to-bgr'
            size = ((self.width + divisor - 1) // divisor, (self.height + divisor - 1) // divisor)
            decoded = frame if divisor == 1 else cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        else:
            decoded, self.decode_strategy = decode_packet(frame, divisor, self.width, self.height)
        self.decode_ms = (time.monotonic() - started) * 1000
        if self.paddle_calibration is not None:
            try:
                settings, full_matrix, table = self.paddle_calibration
                if divisor not in self.paddle_tracking:
                    self.paddle_tracking[divisor] = (
                        PaddleReporter(settings, divisor), tracking_matrix(full_matrix, divisor)
                    )
                reporter, matrix = self.paddle_tracking[divisor]
                reporter.sample(decoded, matrix, table, self.received, self.max_age_s)
            except Exception:
                self.paddle_calibration = None
        return decoded

    def has_fresh_frame(self):
        with self.condition:
            return (not self.stopping and self.error is None and self.latest is not None
                    and time.monotonic() - self.latest[1] <= self.max_age_s)

    def close(self, *, timeout=2):
        self.stopping = True
        if self.worker:
            self.worker.join(timeout=timeout)
            if self.worker.is_alive():
                return  # Do not release a capture concurrently with a blocked native read.
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def project(matrix, points):
    points = np.asarray(points, np.float64).reshape(-1, 2)
    homogeneous = np.column_stack([points, np.ones(len(points))]) @ np.asarray(matrix).T
    if not np.isfinite(homogeneous).all() or np.any(abs(homogeneous[:, 2]) < 1e-9):
        raise ValueError('Point lies outside valid projection')
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def build_profile(points, size, width_mm=387.35, length_mm=920.75):
    p = np.asarray(points, np.float32)
    if p.shape != (6, 2) or not np.isfinite(p).all():
        raise ValueError('Select all six landmarks')
    w, h = size
    if min(w, h) <= 0 or np.any(p < 0) or np.any(p[:, 0] >= w) or np.any(p[:, 1] >= h):
        raise ValueError('All landmarks must be inside the image')
    if not np.isfinite([width_mm, length_mm]).all() or min(width_mm, length_mm) <= 0:
        raise ValueError('Dot spacing must be positive and finite')
    polygon = p[[0, 1, 3, 2]]
    if not cv2.isContourConvex(polygon) or abs(cv2.contourArea(polygon)) < 100:
        raise ValueError('Zone dots must be a distinct rectangle in the requested order')
    if not (p[0, 0] > p[2, 0] and p[1, 0] > p[3, 0] and p[0, 1] < p[1, 1] and p[2, 1] < p[3, 1]):
        raise ValueError(
            'Check labels: offensive dots right, defensive dots left; top dots above bottom dots'
        )
    if cv2.pointPolygonTest(polygon, tuple(map(float, p[4])), False) <= 0:
        raise ValueError('Center blue dot must be inside the four zone dots')
    targets = np.float32([[0, length_mm], [width_mm, length_mm], [0, 0], [width_mm, 0]])
    matrix = cv2.getPerspectiveTransform(p[:4], targets)
    origin = project(matrix, [p[5]])[0]
    shift = np.array([[1, 0, -origin[0]], [0, 1, -origin[1]], [0, 0, 1]])
    matrix = shift @ matrix
    world = project(matrix, p)
    if np.any(world[:4] < -0.01):
        raise ValueError('Upper-left origin must be above and left of the zone-dot rectangle')
    error = float(np.linalg.norm(world[4] - np.mean(world[:4], axis=0)))
    return dict(
        schema_version=2,
        units='mm',
        frame_name='table_top_left_x_width_y_length',
        image_size=[int(w), int(h)],
        points=p.tolist(),
        names=NAMES,
        matrix=matrix.tolist(),
        dot_width_mm=width_mm,
        dot_length_mm=length_mm,
        center_consistency_mm=error,
        axes=dict(
            origin='selected upper-left playing-surface corner',
            x='down across width',
            y='right along length',
        ),
        rink_orientation=dict(robot_defends='left', robot_scores='right'),
        method='four zone dots for scale/perspective; clicked corner for origin',
    )


def detect_landmarks(frame, settings):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    band = settings['blue_hsv']
    mask = cv2.inRange(hsv, np.array(band['lower'], np.uint8), np.array(band['upper'], np.uint8))
    size = settings['blue_kernel_size']
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((size, size), np.uint8))
    candidates = []
    total = frame.shape[0] * frame.shape[1]
    min_area = total * settings['min_dot_area_fraction']
    max_area = total * settings['max_dot_area_fraction']
    min_layout_area = total * settings['min_layout_area_fraction']
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if not min_area < area < max_area or perimeter <= 0:
            continue
        _, radius = cv2.minEnclosingCircle(contour)
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        coverage = area / (np.pi * radius * radius) if radius else 0
        _, _, w, h = cv2.boundingRect(contour)
        if (
            circularity < settings['min_dot_circularity']
            or coverage < settings['min_dot_coverage']
            or min(w, h) / max(w, h) < settings['min_dot_aspect_ratio']
        ):
            continue
        m = cv2.moments(contour)
        candidates.append(dict(point=[m['m10'] / m['m00'], m['m01'] / m['m00']], area=area))
    # Larger disks take priority over small neutral-zone dots; geometry decides the set.
    candidates = sorted(candidates, key=lambda c: c['area'], reverse=True)[:settings['max_dot_candidates']]
    best = None
    for indices in itertools.combinations(range(len(candidates)), 4):
        group = sorted(indices, key=lambda i: candidates[i]['point'][0])
        left = sorted(group[:2], key=lambda i: candidates[i]['point'][1])
        right = sorted(group[2:], key=lambda i: candidates[i]['point'][1])
        order = right + left
        p = np.float32([candidates[i]['point'] for i in order])
        polygon = p[[0, 1, 3, 2]]
        layout_area = abs(cv2.contourArea(polygon))
        if not cv2.isContourConvex(polygon) or layout_area < min_layout_area:
            continue
        areas = np.array([candidates[i]['area'] for i in order])
        if max(areas) / min(areas) > settings['max_corner_area_ratio']:
            continue
        transform = cv2.getPerspectiveTransform(p, np.float32([[0, 1], [1, 1], [0, 0], [1, 0]]))
        for k, c in enumerate(candidates):
            if k in indices or cv2.pointPolygonTest(polygon, tuple(c['point']), False) <= 0:
                continue
            normalized = project(transform, [c['point']])[0]
            error = np.linalg.norm(normalized - [0.5, 0.5])
            if (
                error > settings['max_normalized_center_error']
                or c['area'] < settings['min_center_area_ratio'] * np.median(areas)
            ):
                continue
            score = (
                error
                + 0.01 * np.std(areas) / np.mean(areas)
                - 0.01 * layout_area / total
            )
            if best is None or score < best[0]:
                best = (score, p.tolist() + [c['point']])
    if best is None:
        raise ValueError('No consistent five-dot layout found; keep all five dots visible')
    return best[1]


def measured_profile(points, size, width, length, side, end):
    if min(width, length, side, end) <= 0 or not np.isfinite([width, length, side, end]).all():
        raise ValueError('Measurements must be positive and finite')
    targets = np.float32(
        [[side, end + length], [side + width, end + length], [side, end], [side + width, end]]
    )
    matrix = cv2.getPerspectiveTransform(np.float32(points[:4]), targets)
    origin = project(np.linalg.inv(matrix), [[0, 0]])[0]
    profile = build_profile(list(points) + [origin.tolist()], size, width, length)
    profile[
        'method'
    ] = 'automatic blue-circle layout; measured wall offsets; center independently checked'
    profile['point_methods'] = ['automatic blue circle'] * 5 + [
        'inferred from measured wall offsets'
    ]
    profile['measured_side_offset_mm'] = side
    profile['measured_end_offset_mm'] = end
    profile['table_width_mm'] = 2 * side + width
    profile['table_length_mm'] = 2 * end + length
    expected = np.array([side + width / 2, end + length / 2])
    measured = project(profile['matrix'], [points[4]])[0]
    profile['center_expected_mm'] = expected.tolist()
    profile['center_measured_mm'] = measured.tolist()
    profile['center_error_xy_mm'] = (measured - expected).tolist()
    return profile


def tracking_matrix(matrix, divisor):
    if divisor not in (1, 2, 4, 8):
        raise ValueError('Divisor must be 1, 2, 4 or 8')
    # Reduced-image pixel centers map back to the source pixel centers.
    offset = (divisor - 1) / 2
    return np.asarray(matrix) @ np.array([[divisor, 0, offset], [0, divisor, offset], [0, 0, 1]])


def detector_settings(settings, divisor):
    result = dict(settings)
    result['min_area_px2'] = settings['min_area_px2'] / (divisor * divisor)
    size = max(1, int(round(settings['kernel_size'] / divisor)))
    result['kernel_size'] = size if size % 2 else size + 1
    return result


def color_contours(frame, settings):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(frame.shape[:2], np.uint8)
    for band in settings['ranges']:
        mask |= cv2.inRange(
            hsv, np.array(band['lower'], np.uint8), np.array(band['upper'], np.uint8)
        )
    size = int(settings['kernel_size'])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]


def analyze_color(frame, settings):
    """Return HSV contour circles that pass the configured area and shape checks."""
    contours = color_contours(frame, settings)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if area >= settings['min_area_px2'] and perimeter > 0:
            circularity = 4 * np.pi * area / perimeter**2
            if circularity >= settings['min_circularity']:
                center, radius = cv2.minEnclosingCircle(contour)
                candidates.append((center, radius, area))
    return candidates, contours


def calibrate(camera, settings):
    zone, limits = settings['zone_dots'], settings['calibration']
    deadline = time.monotonic() + limits['timeout_s']
    previous, stable = None, 0
    rejected, last_reason = 0, None
    while time.monotonic() < deadline:
        frame = camera.read()
        try:
            points = detect_landmarks(frame, limits)
            profile = measured_profile(
                points,
                frame.shape[1::-1],
                zone['width_spacing_mm'],
                zone['length_spacing_mm'],
                zone['side_offset_mm'],
                zone['end_offset_mm'],
            )
            if np.linalg.norm(profile['center_error_xy_mm']) > limits['center_error_mm']:
                raise ValueError('center dot exceeds calibration tolerance')
            mapped = project(profile['matrix'], points[:5])
            drift = (
                np.max(np.abs(project(previous, points[:5]) - mapped))
                if previous is not None
                else None
            )
        except (ValueError, np.linalg.LinAlgError) as error:
            stable = 0
            previous = None
            rejected += 1
            last_reason = str(error)
            continue
        if drift is not None and drift < limits['drift_mm']:
            stable += 1
        else:
            stable = 1
            if previous is not None and drift >= limits['drift_mm']:
                rejected += 1
                last_reason = f'landmarks shifted by {drift:.2f} mm'
        previous = profile['matrix']
        if stable >= limits['stable_frames'] and time.monotonic() < deadline:
            paddle = settings.get('opponent_paddle', {})
            if paddle.get('enabled') and isinstance(camera, LatestCamera):
                camera.paddle_tracking.clear()
                camera.paddle_calibration = paddle, profile['matrix'], settings['table']
            return profile, rejected, last_reason
    raise TimeoutError(
        f'No stable five-dot calibration ({rejected} rejected frames, '
        f'last reason: {last_reason or "no stable sequence"})'
    )


def eligible_colors(frame, matrix, hsv, table, min_y_m=0):
    candidates, contours = analyze_color(frame, hsv)
    eligible = []
    for center, radius, area in candidates:
        x, y = project(matrix, [center])[0] / 1000
        if 0 <= x <= table['width_mm'] / 1000 and min_y_m < y <= table['length_mm'] / 1000:
            eligible.append(([float(x), float(y)], center, radius, area))
    return eligible, contours


def observe(frame, matrix, hsv, table, min_y_m, goal_mouth=None):
    lower_y = min_y_m if goal_mouth is None else min(min_y_m, goal_mouth[2])
    candidates, contours = eligible_colors(frame, matrix, hsv, table, lower_y)
    eligible = [candidate for candidate in candidates if candidate[0][1] > min_y_m]
    reading = dict(puck_xy_m=eligible[0][0] if len(eligible) == 1 else None,
                   eligible_count=len(eligible), contour_count=len(contours))
    if goal_mouth is not None:
        xmin, xmax, ymin, ymax = goal_mouth
        in_mouth = [(x, y) for (x, y), *_ in candidates if xmin <= x <= xmax and ymin <= y <= ymax]
        reading['goal_puck_xy_m'] = in_mouth[0] if len(in_mouth) == 1 and len(candidates) == 1 else None
    return reading


class PaddleReporter:
    """Sample green paddle positions off the interception loop, with no backlog."""

    def __init__(self, settings, divisor):
        self.hsv = detector_settings(settings, divisor)
        self.interval = settings['sample_interval_s']
        self.occlusion_hold_s = settings.get('occlusion_hold_s', 1.5)
        self.last_paddle = None
        self.next_sample = 0
        self.worker = None
        self.disabled = False
        self.last_status = None

    def sample(self, frame, matrix, table, received, max_age_s):
        if self.disabled or received < self.next_sample or (self.worker and self.worker.is_alive()):
            return
        self.next_sample = received + self.interval
        try:
            self.worker = threading.Thread(target=self.report, daemon=True,
                                           args=(frame, matrix, table, received, max_age_s))
            self.worker.start()
        except RuntimeError:
            self.disabled = True

    def report(self, frame, matrix, table, received, max_age_s):
        try:
            eligible, contours = eligible_colors(frame, matrix, self.hsv, table)
            position = None
            estimated = False
            prior = self.last_paddle
            if prior and not 0 < received-prior[0] <= self.occlusion_hold_s:
                prior = None
            if len(eligible) == 1 and (
                prior is None or (eligible[0][2] >= .8*prior[3] and eligible[0][3] >= .7*prior[4])
            ):
                position, center, radius, area = eligible[0]
            elif prior and len(eligible) <= 1:
                _, last_position, last_center, last_radius, _ = prior
                # A hand can clip the green region and shift its apparent center.
                # Keep the last center only when nearby green still supports it.
                nearby = [contour for contour in contours
                          if cv2.contourArea(contour) >= .15*self.hsv['min_area_px2']
                          and cv2.pointPolygonTest(contour, last_center, True) >= -last_radius]
                if len(nearby) == 1:
                    position, estimated = last_position, True
            if time.monotonic() - received > max_age_s:
                self.status('stale', 'sample was stale; position skipped')
            elif position is None:
                if len(eligible) > 1:
                    self.status('ambiguous', f'{len(eligible)} eligible green contours; position skipped')
                elif contours:
                    self.status('filtered', f'{len(contours)} green contours, no reliable paddle center')
                else:
                    self.status('missing', 'no green contour found')
            else:
                if not estimated:
                    self.last_paddle = received, position, center, radius, area
                x_mm, y_mm = (value * 1000 for value in position)
                self.last_status = 'detected'
                label = ' · estimated (partial view)' if estimated else ''
                print(f'OPPONENT PADDLE · x={x_mm:.1f} mm · y={y_mm:.1f} mm{label}', flush=True)
        except Exception:
            # Optional observation only. A failed sample must stay off the policy path.
            self.status('error', 'sample processing failed')

    def status(self, state, message):
        if self.last_status == state:
            return
        self.last_status = state
        try:
            print(f'OPPONENT PADDLE · {message}', flush=True)
        except OSError:
            self.disabled = True


DETECTION_WARMUP_S = 5.


class DetectionTiming:
    def __init__(self, start, deadline):
        self.start = start
        self.deadline = deadline
        self.samples = []
        self.previous = None
        self.skipped = 0

    def consume(self, sequence, received):
        collecting = self.start <= received < self.deadline
        if collecting:
            if self.previous is not None:
                self.skipped += sequence - self.previous - 1
        self.previous = sequence if collecting else None
        return collecting

    def report(self, emit, complete):
        latencies = []
        for sequence, received, finished, detected in self.samples:
            elapsed_ms = (finished - received) * 1000
            if detected:
                latencies.append(elapsed_ms)
            emit('detection_timing_sample', terminal=False, frame_sequence=sequence, received_monotonic_s=received,
                 result_monotonic_s=finished, detected=detected, elapsed_ms=elapsed_ms)
        latencies.sort()
        late = sum(ms > 20 for ms in latencies)
        # Strict K2 rule, unchanged: pass only if no successful detection exceeds 20 ms.
        passed = complete and bool(latencies) and late == 0

        def rank(fraction):  # nearest-rank percentile of the successful detections
            return latencies[math.ceil(fraction * len(latencies)) - 1] if latencies else None

        no_puck_fix = len(self.samples) - len(latencies)
        emit('detection_timing_summary', complete=complete, passed=passed, processed=len(self.samples),
             detected=len(latencies), no_puck_fix=no_puck_fix, superseded_frames=self.skipped,
             misses=no_puck_fix, skipped=self.skipped,
             mean_ms=math.fsum(latencies) / len(latencies) if latencies else None,
             median_ms=rank(.5), p95_ms=rank(.95), p99_ms=rank(.99),
             maximum_ms=latencies[-1] if latencies else None, over_20_ms=late,
             over_20_ms_percent=100 * late / len(latencies) if latencies else None,
             within_20_ms_percent=100 * (len(latencies) - late) / len(latencies) if latencies else None)
        return passed


def track(camera, divisor, matrix, hsv, table, min_y_m, max_age_s,
          deadline, next_report, report, timing):
    while time.monotonic() < deadline:
        frame = camera.read(divisor)
        received = camera.received
        reading = observe(frame, matrix, hsv, table, min_y_m)
        now = time.monotonic()
        if timing is not None:
            if timing.consume(camera.consumed, received):
                timing.samples.append((camera.consumed, received, now, reading['puck_xy_m'] is not None))
        age = now - received
        if age > max_age_s:
            raise RuntimeError(f'Observation became stale at {age * 1000:.1f} ms')
        if timing is not None:
            continue
        report(
            'observation',
            terminal=now >= next_report,
            received_monotonic_s=received,
            frame_age_ms=age * 1000,
            decode_ms=camera.decode_ms,
            decode_strategy=camera.decode_strategy,
            **reading,
        )
        if now >= next_report:
            next_report = now + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    add_opponent_tracking_flags(parser)
    parser.add_argument('--source', help='Camera device path or index')
    parser.add_argument('--camera-format', choices=CAMERA_FORMATS, help='Override the V4L2 capture format')
    parser.add_argument(
        '--seconds', type=float, help='Tracking duration after calibration'
    )
    parser.add_argument('--log', type=Path, help='New JSONL file with per-frame observations')
    parser.add_argument(
        '--one-dimensional', dest='one_dimensional', action='store_true', default=None,
        help='Apply the configured exclusion beyond the defensive dot line',
    )
    parser.add_argument(
        '--two-dimensional', dest='one_dimensional', action='store_false',
        help='Track across the full rink',
    )
    parser.add_argument('--trace-detection-timing', action='store_true',
                        help='Measure detection after a five-second warm-up; requires --log')
    args = parser.parse_args()
    if args.trace_detection_timing and args.log is None:
        parser.error('--trace-detection-timing requires --log')
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error('--seconds must be positive and finite')

    phase = 'configuration'
    try:
        settings = load_settings(args.config, opponent_tracking=args.opponent_tracking,
                                 camera_format=args.camera_format)
        test = settings['test']
        seconds = test['seconds'] if args.seconds is None else args.seconds
        one_dimensional = (
            test['one_dimensional'] if args.one_dimensional is None else args.one_dimensional
        )
        log_path = args.log
        if log_path is None and test['log'] is not None:
            log_path = args.config.resolve().parent / test['log']
        phase = 'diagnostic log'
        with ExitStack() as stack:
            log = stack.enter_context(log_path.open('x', buffering=1)) if log_path else None

            def report(event, terminal=True, **fields):
                entry = json.dumps(dict(event=event, **fields), allow_nan=False)
                if terminal:
                    print(entry, flush=True)
                if log:
                    log.write(entry + '\n')

            phase = 'camera startup'
            options = settings['camera']
            max_age_s = options['max_age_ms'] / 1000
            camera = LatestCamera(
                args.source if args.source is not None else options['source'],
                options['width'],
                options['height'],
                options['fps'],
                options['stall_timeout_s'],
                max_age_s,
                camera_format=options['format'],
            )
            stack.callback(camera.close)
            camera.open()
            phase = 'calibration'
            report('calibrating', message='Keep all five blue dots visible')
            profile, rejected, last_reason = calibrate(camera, settings)
            report('calibrated', profile=profile, rejected_frames=rejected, last_reason=last_reason)
            divisor = options['downsample']
            matrix = tracking_matrix(profile['matrix'], divisor)
            hsv = detector_settings(settings['hsv'], divisor)
            min_y_m = (
                (settings['zone_dots']['end_offset_mm'] + test['defensive_line_margin_mm']) / 1000
                if one_dimensional else 0
            )
            report('tracking', camera_format=options['format'], camera=getattr(camera, 'negotiated', None), downsample=divisor,
                   min_y_m=min_y_m, calibration_center_error_xy_mm=profile.get('center_error_xy_mm'))
            start = next_report = time.monotonic()
            timing = None
            if args.trace_detection_timing:
                start += DETECTION_WARMUP_S
                timing = DetectionTiming(start, start + seconds)
                report('ready')
            phase = 'tracking'
            try:
                track(camera, divisor, matrix, hsv, settings['table'], min_y_m, max_age_s,
                      start + seconds, next_report, report, timing)
            except (Exception, KeyboardInterrupt):
                if timing is not None:
                    timing.report(report, complete=False)
                raise
            report('complete')
            if timing is not None:
                return 0 if timing.report(report, complete=True) else 2

    except KeyboardInterrupt:
        print('Vision check interrupted', file=sys.stderr)
        return 130
    except BrokenPipeError:
        return 1
    except Exception as error:
        print(
            f'Vision check failed during {phase} ({type(error).__name__}): {error}', file=sys.stderr
        )
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

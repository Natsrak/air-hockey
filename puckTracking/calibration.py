"""Version-2 table coordinates: millimeters, upper-left origin, X down/Y right."""
import json
from pathlib import Path
import cv2
import numpy as np
from nano.geometry import project

ROOT = Path(__file__).resolve().parent
# Keep physical click order right pair, then left pair; only team roles changed.
NAMES = ['O-top (right upper)', 'O-bottom (right lower)', 'D-top (left upper)',
         'D-bottom (left lower)', 'Center blue dot', 'Upper-left table origin']
DEFAULT_OUTPUT = ROOT/'configs/table_calibration.json'


def local_blue_center(frame, click, radius=30):
    """Refine near a click; broad S/V limits accommodate dark or pale blue dots."""
    x, y = map(int, click)
    h, w = frame.shape[:2]
    x0, y0 = max(0, x-radius), max(0, y-radius)
    roi = frame[y0:min(h, y+radius+1), x0:min(w, x+radius+1)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([85, 25, 10]), np.array([145, 255, 255]))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    choices = []
    for contour in contours:
        m = cv2.moments(contour)
        if m['m00'] < 3:
            continue
        _, _, cw, ch = cv2.boundingRect(contour)
        if min(cw, ch)/max(cw, ch) < .45:
            continue
        center = np.array([x0+m['m10']/m['m00'], y0+m['m01']/m['m00']])
        distance = np.linalg.norm(center-click)
        if distance <= radius:
            choices.append((distance, center))
    if not choices:
        return list(map(float, click)), 'manual (no nearby blue dot)'
    return min(choices, key=lambda item: item[0])[1].tolist(), 'local blue refinement'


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
    if not (p[0, 0] > p[2, 0] and p[1, 0] > p[3, 0] and
            p[0, 1] < p[1, 1] and p[2, 1] < p[3, 1]):
        raise ValueError('Check labels: offensive dots right, defensive dots left; top dots above bottom dots')
    if cv2.pointPolygonTest(polygon, tuple(map(float, p[4])), False) <= 0:
        raise ValueError('Center blue dot must be inside the four zone dots')
    targets = np.float32([[0, length_mm], [width_mm, length_mm], [0, 0], [width_mm, 0]])
    matrix = cv2.getPerspectiveTransform(p[:4], targets)
    origin = project(matrix, [p[5]])[0]
    shift = np.array([[1, 0, -origin[0]], [0, 1, -origin[1]], [0, 0, 1]])
    matrix = shift @ matrix
    world = project(matrix, p)
    if np.any(world[:4] < -.01):
        raise ValueError('Upper-left origin must be above and left of the zone-dot rectangle')
    error = float(np.linalg.norm(world[4]-np.mean(world[:4], axis=0)))
    return dict(schema_version=2, units='mm', frame_name='table_top_left_x_width_y_length',
                image_size=[int(w), int(h)], points=p.tolist(), names=NAMES,
                matrix=matrix.tolist(), dot_width_mm=width_mm, dot_length_mm=length_mm,
                center_consistency_mm=error,
                axes=dict(origin='selected upper-left playing-surface corner', x='down across width', y='right along length'),
                rink_orientation=dict(robot_defends='left', robot_scores='right'),
                method='four zone dots for scale/perspective; clicked corner for origin')


def load_profile(path):
    data = json.loads(Path(path).read_text())
    if data.get('schema_version') != 2 or data.get('units') != 'mm' or data.get('frame_name') != 'table_top_left_x_width_y_length':
        raise ValueError('Use the new calibrate.py export (version 2, millimeters); legacy centered files are incompatible')
    matrix = np.asarray(data['matrix'], np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < 3:
        raise ValueError('Invalid calibration matrix')
    size = data['image_size']
    if len(size) != 2 or any(type(n) is not int or n <= 0 for n in size):
        raise ValueError('Invalid calibration image size')
    return data, matrix


def draw_axes(frame, matrix):
    origin, x_end, y_end = project(np.linalg.inv(matrix), [[0, 0], [100, 0], [0, 100]])
    for end, label, color in [(x_end, '+X 100 mm', (0, 255, 255)), (y_end, '+Y 100 mm', (255, 255, 0))]:
        a, b = tuple(np.int32(origin)), tuple(np.int32(end))
        cv2.arrowedLine(frame, a, b, color, 2, tipLength=.15)
        cv2.putText(frame, label, b, cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)


def scoped_output(path):
    path = Path(path).resolve()
    try:
        path.relative_to(ROOT.resolve())
    except ValueError:
        raise ValueError('Save calibration inside puckTracking')
    return path

"""Portable pixel-to-centimeter calibration; contains no camera detection."""
import json
from pathlib import Path
import cv2
import numpy as np

NAMES = ['D-top (right upper)', 'D-bottom (right lower)',
         'O-top (left upper)', 'O-bottom (left lower)', 'Center']


def project(matrix, points):
    points = np.asarray(points, np.float64).reshape(-1, 2)
    homogeneous = np.column_stack([points, np.ones(len(points))]) @ np.asarray(matrix).T
    if not np.isfinite(homogeneous).all() or np.any(abs(homogeneous[:, 2]) < 1e-9):
        raise ValueError('Point lies outside valid projection')
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def build_calibration(points, image_size, width_cm=38.735, length_cm=92.075):
    points = np.asarray(points, np.float32)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        raise ValueError('Select the four zone dots and the center dot')
    if not np.isfinite([width_cm, length_cm]).all() or min(width_cm, length_cm) <= 0:
        raise ValueError('Dimensions must be positive and finite')
    w, h = image_size
    if np.any(points < 0) or np.any(points[:, 0] >= w) or np.any(points[:, 1] >= h):
        raise ValueError('Landmarks must be inside the image')
    polygon = points[[0, 1, 3, 2]]
    if not cv2.isContourConvex(polygon) or abs(cv2.contourArea(polygon)) < 100:
        raise ValueError('Zone dots must form a nondegenerate quadrilateral in the requested order')
    if cv2.pointPolygonTest(polygon, tuple(map(float, points[4])), False) <= 0:
        raise ValueError('Center must be inside the zone-dot rectangle')
    targets = np.float32([[-width_cm/2, -length_cm/2], [width_cm/2, -length_cm/2],
                          [-width_cm/2, length_cm/2], [width_cm/2, length_cm/2]])
    matrix = cv2.getPerspectiveTransform(points[:4], targets)
    residual = project(matrix, [points[4]])[0]
    shift = np.array([[1, 0, -residual[0]], [0, 1, -residual[1]], [0, 0, 1]])
    matrix = shift @ matrix
    return dict(schema_version=1, image_size=[int(w), int(h)], points=points.tolist(),
                matrix=matrix.tolist(), width_cm=width_cm, length_cm=length_cm,
                center_offset_cm=float(np.linalg.norm(residual)),
                axes=dict(origin='selected center dot', x='toward image bottom',
                          y='toward image left, away from robot goal'),
                method='four-point perspective, measured center offset')


def load_calibration(path):
    data = json.loads(Path(path).read_text())
    if data.get('schema_version') != 1:
        raise ValueError('Use calibrate_rink.py to export a version-1 calibration')
    matrix = np.asarray(data['matrix'], np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
        raise ValueError('Invalid calibration matrix')
    size = data['image_size']
    if len(size) != 2 or any(not isinstance(n, int) or n <= 0 for n in size):
        raise ValueError('Invalid calibration image size')
    return data, matrix


def draw_axes(frame, matrix):
    inverse = np.linalg.inv(matrix)
    origin, x_end, y_end = project(inverse, [[0, 0], [10, 0], [0, 10]])
    for endpoint, label, color in [(x_end, '+X 10 cm', (0, 255, 255)),
                                   (y_end, '+Y 10 cm', (255, 255, 0))]:
        start, end = tuple(np.int32(origin)), tuple(np.int32(endpoint))
        cv2.arrowedLine(frame, start, end, color, 2, tipLength=.15)
        cv2.putText(frame, label, end, cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
    cv2.drawMarker(frame, tuple(np.int32(origin)), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)

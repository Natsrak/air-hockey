"""Calibrate from five blue rink dots, then track a red puck."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from puck_tracker import Camera, detect

NAMES = ['D-top', 'D-bottom', 'O-top', 'O-bottom', 'Center']
WIDTH_CM = 38.735
LENGTH_CM = 92.075
# Robot goal is at image right. +X goes down the image; +Y goes left.
TARGETS = np.float32([[-WIDTH_CM/2, -LENGTH_CM/2],
                      [WIDTH_CM/2, -LENGTH_CM/2],
                      [-WIDTH_CM/2, LENGTH_CM/2],
                      [WIDTH_CM/2, LENGTH_CM/2], [0, 0]])


def blue_dots(frame, hue_low=90, hue_high=135, saturation=80, min_area=5, details=False):
    """Find filled blue circles using color, roundness, and disk coverage."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([hue_low, saturation, 35]), np.array([hue_high, 255, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    points = []
    features = []
    # A dark circle may be a filled disk or an outlined ring; RETR_LIST
    # retains both boundaries. Require its center to align with the blue dot.
    dark = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([179, 255, 85]))
    dark_contours, _ = cv2.findContours(dark, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    black_circles = []
    for boundary in dark_contours:
        perimeter = cv2.arcLength(boundary, True)
        area = cv2.contourArea(boundary)
        if perimeter <= 0 or area < 30:
            continue
        (bx, by), br = cv2.minEnclosingCircle(boundary)
        _, _, bw, bh = cv2.boundingRect(boundary)
        if 4*np.pi*area/perimeter**2 >= .60 and min(bw, bh)/max(bw, bh) >= .65:
            black_circles.append((bx, by, br))
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if area < min_area or area > frame.shape[0]*frame.shape[1]*.01 or perimeter <= 0:
            continue
        # Color alone is insufficient: reject lines, squares, irregular patches,
        # and heavily obscured dots. Allow modest ellipticity from perspective.
        circularity = 4*np.pi*area/perimeter**2
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        _, _, width, height = cv2.boundingRect(contour)
        aspect = min(width, height) / max(width, height)
        disk_coverage = area / (np.pi*radius**2) if radius else 0
        if circularity < .65 or aspect < .65 or disk_coverage < .72:
            continue
        # External contours alone would also accept blue rings. Require a
        # mostly blue interior so the selected landmark is a filled dot.
        interior = np.zeros_like(mask)
        cv2.drawContours(interior, [contour], -1, 255, cv2.FILLED)
        interior_pixels = cv2.countNonZero(interior)
        blue_pixels = cv2.countNonZero(cv2.bitwise_and(mask, interior))
        if not interior_pixels or blue_pixels / interior_pixels < .85:
            continue
        m = cv2.moments(contour)
        point = [m['m10']/m['m00'], m['m01']/m['m00']]
        enclosed = any(br >= 1.4*radius and
                       np.linalg.norm(np.array(point)-[bx, by]) <= .22*br
                       for bx, by, br in black_circles)
        points.append(point)
        features.append(dict(point=point, area=area, black_circle=enclosed))
    if details:
        return features, mask
    return np.asarray(points, dtype=np.float32).reshape(-1, 2), mask


def rink_landmarks(features):
    """Largest blue circle is center; four largest black-enclosed dots are zones."""
    if not features:
        return np.empty((0, 2), np.float32)
    center = max(range(len(features)), key=lambda i: features[i]['area'])
    zones = sorted((f for i, f in enumerate(features)
                    if i != center and f['black_circle']),
                   key=lambda f: f['area'], reverse=True)[:4]
    # Strong size outliers are unlikely to be one of four matching zone dots.
    if zones:
        zones = [f for f in zones if f['area'] >= .4*zones[0]['area']]
    return np.float32([f['point'] for f in zones] + [features[center]['point']])


def infer_three_zones(slots):
    """Approximate a fourth zone and center with an affine (parallelogram) model."""
    indices = [i for i, point in enumerate(slots) if point is not None]
    if len(indices) != 3:
        raise ValueError('Select three identified zone dots')
    affine = cv2.getAffineTransform(TARGETS[indices], np.float32([slots[i] for i in indices]))
    points = cv2.transform(TARGETS.reshape(1, -1, 2), affine)[0]
    fit_calibration(points)
    return points


def order_five(points, center_index=None):
    """Propose identities only when exactly five candidates are available."""
    if len(points) != 5:
        return None
    center = (np.argmin(np.linalg.norm(points - np.mean(points, axis=0), axis=1))
              if center_index is None else center_index % len(points))
    zones = np.delete(points, center, axis=0)
    by_x = zones[np.argsort(zones[:, 0])]
    offensive = by_x[:2][np.argsort(by_x[:2, 1])]
    defensive = by_x[2:][np.argsort(by_x[2:, 1])]
    return np.vstack([defensive, offensive, points[center]])


def match_dots(candidates, seeds, radius):
    """Reject ambiguous matches rather than silently using a nearby blue marking."""
    matches = [None] * 5
    if seeds is None:
        return matches
    distances = np.linalg.norm(np.asarray(seeds)[:, None, :] - candidates[None, :, :], axis=2)
    for i in range(5):
        nearby = np.flatnonzero(distances[i] <= radius)
        if len(nearby) == 1:
            j = nearby[0]
            if np.count_nonzero(distances[:, j] <= radius) == 1:
                matches[i] = candidates[j]
    return matches


def estimate_dots(history, now, seeds=None, allow_clicks=False):
    """Use independent recent observations; do not require simultaneous visibility."""
    points, quality = [], []
    for i in range(5):
        samples = [point for stamp, index, point in history if index == i and now-stamp <= 3]
        if samples:
            points.append(np.median(samples, axis=0))
            quality.append(f'estimate ({len(samples)} samples)')
        elif allow_clicks and seeds is not None:
            points.append(seeds[i])
            quality.append('manual guess')
        else:
            return None, []
    return np.float32(points), quality


def coordinates(matrix, points):
    return cv2.perspectiveTransform(np.float32(points).reshape(1, -1, 2), matrix)[0]


def fit_calibration(points):
    p = np.float32(points)
    if p.shape != (5, 2) or not np.isfinite(p).all():
        raise ValueError('All five dots must be visible')
    polygon = p[[0, 1, 3, 2]]
    if not cv2.isContourConvex(polygon) or abs(cv2.contourArea(polygon)) < 100:
        raise ValueError('Invalid zone-dot layout; reset and select the correct dots')
    if cv2.pointPolygonTest(polygon, tuple(map(float, p[4])), False) <= 0:
        raise ValueError('Center dot must lie inside the four zone dots')
    matrix = cv2.getPerspectiveTransform(p[:4], TARGETS[:4])
    residual = coordinates(matrix, [p[4]])[0]
    error = float(np.linalg.norm(residual))
    if error > 3:
        raise ValueError(f'Center differs from rectangle midpoint by {error:.1f} cm; check dot identities/geometry')
    # Preserve the measured scale and make the actual center dot exactly (0, 0).
    shift = np.array([[1, 0, -residual[0]], [0, 1, -residual[1]], [0, 0, 1]], dtype=np.float64)
    return shift @ matrix, error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='0')
    parser.add_argument('--recalibrate', action='store_true', help='Ignore saved calibration')
    parser.add_argument('--backend', choices=['auto', 'any', 'avfoundation', 'v4l2', 'gstreamer'], default='auto')
    parser.add_argument('--width', type=int)
    parser.add_argument('--height', type=int)
    parser.add_argument('--fps', type=float)
    parser.add_argument('--calibration', default='rink_calibration.json', help='Saved calibration; automatically reused unless --recalibrate')
    parser.add_argument('--blue-low', type=int, default=90)
    parser.add_argument('--blue-high', type=int, default=135)
    parser.add_argument('--blue-saturation', type=int, default=80)
    parser.add_argument('--min-dot-area', type=float, default=5)
    args = parser.parse_args()
    if not 0 <= args.blue_low <= args.blue_high <= 179 or not 0 <= args.blue_saturation <= 255:
        parser.error('Invalid blue HSV bounds')
    for name in ('width', 'height', 'fps', 'min_dot_area'):
        value = getattr(args, name)
        if value is not None and (not np.isfinite(value) or value <= 0):
            parser.error(f'{name} must be positive and finite')
    args.attempts, args.warmup, args.retry_delay, args.read_failures = 3, 5, 1, 10
    camera = Camera(args)
    name = 'Rink calibration and puck tracking'
    seeds = None
    manual = []
    history = []
    matrix = reference = image_size = None
    center_error = None
    note = 'Remove puck. Verify dot labels, then ENTER to calibrate.'
    window_scale = 1.0
    image_width = 0
    capture = None
    three_mode = False
    approximate = False
    saved = None
    if Path(args.calibration).exists() and not args.recalibrate:
        saved = json.loads(Path(args.calibration).read_text())
        if saved.get('source') != args.source:
            saved = None

    def finish_three():
        nonlocal seeds, approximate, note
        if sum(point is not None for point in manual) == 3:
            slots = manual + [None]*(4-len(manual))
            seeds = infer_three_zones(slots)
            approximate = True
            note = 'Three-dot APPROXIMATION ready. ENTER locks; r resets.'

    def click(event, x, y, flags, param):
        nonlocal seeds, matrix, reference, note
        if matrix is not None or event != cv2.EVENT_LBUTTONDOWN or x >= image_width:
            return
        if len(manual) == 0:
            matrix = reference = seeds = None
            history.clear()
        if three_mode:
            if seeds is not None or len(manual) >= 4:
                return
            manual.append([x/window_scale, y/window_scale])
            finish_three()
            if seeds is None:
                note = f'Click {NAMES[len(manual)]}; s skips hidden dot.'
            return
        if len(manual) < 5:
            manual.append([x/window_scale, y/window_scale])
            note = f'Manual selection {len(manual)}/5: D-top, D-bottom, O-top, O-bottom, Center'
            if len(manual) == 5:
                seeds = np.float32(manual)
                note = 'Verify labels and visible dots, then ENTER.'

    try:
        camera.open()
        cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(name, click)
        print('Robot goal: RIGHT. X positive down; Y positive left. Remove puck for calibration.')
        print('ENTER calibrates; r resets; q quits. Click five dots in D-top, D-bottom, O-top, O-bottom, Center order if auto detection is ambiguous.')
        last_report = 0
        while True:
            frame = camera.read()
            if capture is not None and camera.cap is not capture:
                matrix = reference = seeds = image_size = None
                manual.clear()
                history.clear()
                note = 'Camera reconnected: verify dots and recalibrate.'
            capture = camera.cap
            size = list(frame.shape[1::-1])
            if image_size is not None and size != image_size:
                matrix = reference = seeds = None
                manual.clear()
                history.clear()
                image_size = None
                note = 'Resolution changed: recalibrate.'
            puck, _ = detect(frame)
            features, mask = blue_dots(frame, args.blue_low, args.blue_high, args.blue_saturation, args.min_dot_area, details=True)
            # Black surrounds are a preference, not a hard gate under real lighting.
            ranked = sorted(features, key=lambda f: f['area'], reverse=True)
            if len(ranked) >= 5:
                center = ranked[0]
                zones = sorted(ranked[1:], key=lambda f: (f['black_circle'], f['area']), reverse=True)[:4]
                candidates = np.float32([f['point'] for f in zones] + [center['point']])
            else:
                candidates = np.float32([f['point'] for f in ranked]).reshape(-1, 2)
            if saved is not None:
                if saved.get('image_size') == size:
                    matrix = np.asarray(saved['matrix'], np.float64)
                    reference = seeds = np.float32(saved['points'])
                    image_size = size
                    approximate = saved.get('approximate', False)
                    note = 'Saved calibration LOCKED. r recalibrates.'
                saved = None
            if seeds is None and not manual and not three_mode:
                seeds = order_five(candidates, center_index=-1)
            radius = max(12, min(frame.shape[:2])*.035)
            visible = match_dots(candidates, seeds, radius)
            now = time.monotonic()
            history[:] = [(stamp, index, point) for stamp, index, point in history if now-stamp <= 3]
            for i, point in enumerate(visible):
                if point is not None:
                    history.append((now, i, point.copy()))
            estimates, quality = estimate_dots(history, now, seeds, len(manual) == 5 or (three_mode and seeds is not None))
            if three_mode and seeds is not None:
                estimates = seeds.copy()
                quality = ['three-dot affine approximation']*5
            ready = estimates is not None
            status = (('LOCKED - APPROXIMATE' if approximate else 'CALIBRATION LOCKED') if matrix is not None else 'NOT CALIBRATED')
            lines = [status, '+X: down | +Y: left (away from robot)',
                     f'Zone spacing: {WIDTH_CM:.3f} x {LENGTH_CM:.3f} cm',
                     f'Rink dots: {len(candidates)} / blue circles: {len(features)} | ready: {ready}',
                     'ENTER: lock | 3: three-dot mode | s: skip | r: reset | q: quit', note]
            if center_error is not None and matrix is not None:
                lines.append(f'Center offset before adjustment: {center_error:.2f} cm')
            for i, point in enumerate(visible):
                if point is None:
                    if estimates is not None:
                        guess = estimates[i]
                        cm = coordinates(matrix, [guess])[0] if matrix is not None else None
                        suffix = f' | ({cm[0]:.2f}, {cm[1]:.2f}) cm' if cm is not None else ''
                        lines.append(f'{NAMES[i]}: ESTIMATED ({guess[0]:.1f}, {guess[1]:.1f}) px{suffix}')
                    else:
                        lines.append(f'{NAMES[i]}: MISSING / OBSCURED / ambiguous')
                    if seeds is not None:
                        cv2.circle(frame, tuple(np.int32(seeds[i])), round(radius), (0, 165, 255), 2)
                    continue
                px = f'({point[0]:.1f}, {point[1]:.1f}) px'
                cm = coordinates(matrix, [point])[0] if matrix is not None else None
                suffix = f' | ({cm[0]:.2f}, {cm[1]:.2f}) cm' if cm is not None else ''
                lines.append(f'{NAMES[i]}: {px}{suffix}')
                loc = tuple(np.int32(point))
                cv2.circle(frame, loc, 7, (255, 255, 0), 2)
                cv2.putText(frame, NAMES[i], (loc[0]+10, loc[1]-8), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 0), 1)
            if puck is not None:
                _, x, y, r = puck
                label = f'PUCK: ({x:.1f}, {y:.1f}) px'
                if matrix is not None:
                    cm = coordinates(matrix, [[x, y]])[0]
                    label += f' | ({cm[0]:.2f}, {cm[1]:.2f}) cm'
                else:
                    label += ' | cm unavailable'
                cv2.circle(frame, (round(x), round(y)), round(r), (0, 255, 0), 2)
                cv2.circle(frame, (round(x), round(y)), 3, (0, 255, 0), -1)
            else:
                label = 'PUCK: not detected'
            lines.extend([label, 'Missing dots: saved calibration retained.', 'Calibration fixed until r; keep camera mounted.', 'Coordinates outside zone-dot rectangle are extrapolated.'])
            if seeds is not None:
                cv2.polylines(frame, [np.int32(seeds[[0, 1, 3, 2]])], True, (120, 120, 120), 1)
            window_scale = min(1.0, 1000/frame.shape[1], 750/frame.shape[0])
            shown = cv2.resize(frame, None, fx=window_scale, fy=window_scale)
            image_width = shown.shape[1]
            panel = np.zeros((max(shown.shape[0], len(lines)*27+20), 820, 3), np.uint8)
            canvas = np.zeros((panel.shape[0], shown.shape[1]+panel.shape[1], 3), np.uint8)
            canvas[:shown.shape[0], :shown.shape[1]] = shown
            for i, line in enumerate(lines):
                color = (0, 165, 255) if 'MISSING' in line or 'ESTIMATED' in line or 'NOT CALIBRATED' in line else (220, 220, 220)
                cv2.putText(panel, line, (12, 25+i*27), cv2.FONT_HERSHEY_SIMPLEX, .51, color, 1, cv2.LINE_AA)
            canvas[:, shown.shape[1]:] = panel
            cv2.imshow(name, canvas)
            cv2.imshow('Blue dot mask', mask)
            now = time.monotonic()
            if now-last_report >= 2:
                missing = ', '.join(NAMES[i] for i, p in enumerate(visible) if p is None) or 'none'
                print(f'{status} | missing/obscured: {missing} | {label}', flush=True)
                last_report = now
            key = cv2.waitKey(1) & 0xff
            if key in (ord('q'), 27):
                break
            if key == ord('r'):
                seeds = matrix = reference = image_size = None
                center_error = None
                manual.clear()
                history.clear()
                three_mode = approximate = False
                note = 'Remove puck; verify labels. 3 selects three-dot mode.'
            if key == ord('3') and matrix is None:
                three_mode = True
                manual.clear()
                history.clear()
                seeds = None
                note = 'Click D-top (right upper); s skips a hidden zone dot.'
            if key == ord('s') and three_mode and seeds is None and len(manual) < 4:
                if any(point is None for point in manual):
                    note = 'Only one zone dot can be skipped. r resets.'
                else:
                    manual.append(None)
                    finish_three()
                    if seeds is None and len(manual) < 4:
                        note = f'Click {NAMES[len(manual)]}; order D-top, D-bottom, O-top, O-bottom.'
            if key in (10, 13) and matrix is None:
                if not ready:
                    note = 'Need a position for each dot: show dots briefly or click all five centers.'
                    continue
                try:
                    points = estimates
                    new_matrix, error = fit_calibration(points)
                    data = dict(source=args.source, image_size=size, names=NAMES,
                                points=points.tolist(), estimate_quality=quality, matrix=new_matrix.tolist(),
                                width_cm=WIDTH_CM, length_cm=LENGTH_CM, approximate=approximate,
                                center_offset_cm=error, x_direction='image down', y_direction='image left')
                    Path(args.calibration).write_text(json.dumps(data, indent=2)+'\n')
                    matrix, center_error = new_matrix, error
                    reference = seeds = points.copy()
                    image_size = size
                    note = 'Calibration LOCKED. Place puck; check cm against a ruler.'
                    print(note, args.calibration, flush=True)
                except (ValueError, OSError, cv2.error) as error:
                    note = f'Calibration rejected: {error}'
    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped; camera released.')
    except (RuntimeError, ValueError, OSError, cv2.error) as error:
        raise SystemExit(str(error))

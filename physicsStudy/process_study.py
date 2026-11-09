"""Decode captured frames and extract calibrated positions offline, at full resolution."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from study_camera import TRACKING, automatic_profile
from calibration import load_profile, project
from nano.vision import analyze_red


def packets(run):
    with (run/'frames.csv').open() as index, (run/'frames.mjpg').open('rb') as video:
        for row in csv.DictReader(index):
            frame = None
            if row['ok'] == '1':
                size = int(row['nbytes'])
                video.seek(int(row['offset']))
                raw = video.read(size)
                if len(raw) == size:
                    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            yield row, frame


def puck_sized_candidates(candidates, matrix, radius_mm):
    """Filter in physical table units; do not pick a red object merely by size rank."""
    sized = []
    for c in candidates:
        x, y, radius = c['x_px'], c['y_px'], c['radius_px']
        mapped = project(matrix, [[x, y], [x+radius, y], [x-radius, y], [x, y+radius], [x, y-radius]])
        measured = float(np.mean(np.linalg.norm(mapped[1:]-mapped[0], axis=1)))
        if .65*radius_mm <= measured <= 1.35*radius_mm:
            sized.append(c)
    return sized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--calibrate-only', action='store_true', help='Save calibration/preview, then stop before extracting positions')
    parser.add_argument('--puck-size-filter', action='store_true', help='Reject red paddle-sized contours using calibrated puck radius')
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--measurements', type=Path, default=TRACKING/'configs/rink_measurements.json')
    args = parser.parse_args()
    metadata = json.loads((args.run/'metadata.json').read_text())
    if args.calibration:
        profile, matrix = load_profile(args.calibration)
        if profile.get('camera', {}).get('source') != metadata['camera']['source']:
            raise ValueError('Calibration source differs from recorded camera')
        for key in ('width', 'height', 'fps', 'fourcc'):
            value = profile.get('camera', {}).get(key)
            if value is not None and value != metadata['camera'][key]:
                raise ValueError('Calibration mode differs: '+key)
    else:
        first = next((frame for _, frame in packets(args.run) if frame is not None), None)
        if first is None:
            raise ValueError('No decodable frames')
        profile, annotated, _ = automatic_profile(first, args.measurements)
        profile['camera'] = metadata['camera']
        matrix = np.asarray(profile['matrix'])
        (args.run/'calibration.json').write_text(json.dumps(profile, indent=2)+'\n')
        cv2.imwrite(str(args.run/'calibration.preview.png'), annotated)
    if args.calibrate_only:
        print('Calibration ready:', args.calibration or args.run/'calibration.json')
        print('Inspect preview; center error mm:', profile.get('center_error_mm'), 'all table corners visible:', profile.get('table_corners_in_image'))
        return
    hsv = json.loads((TRACKING/'configs/diagnostics.json').read_text())['hsv']
    polygon = project(np.linalg.inv(matrix), [[0, 0], [profile['table_width_mm'], 0],
            [profile['table_width_mm'], profile['table_length_mm']], [0, profile['table_length_mm']]])
    segment, detected, total = 0, 0, 0
    with (args.run/'positions.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 't_s', 'status', 'segment', 'x_px', 'y_px', 'x_mm', 'y_mm', 'candidate_count'])
        for row, frame in packets(args.run):
            total += 1
            status, pixel, world, count = 'decode_failed', ['', ''], ['', ''], 0
            if frame is not None:
                if list(frame.shape[1::-1]) != profile['image_size']:
                    raise ValueError('Calibration/recording image dimensions differ')
                contours, _ = analyze_red(frame, hsv, polygon)
                candidates = [c for c in contours if c['accepted']]
                if args.puck_size_filter:
                    candidates = puck_sized_candidates(candidates, matrix, metadata['puck_radius_mm'])
                count = len(candidates)
                status = 'missing' if not count else 'ambiguous'
                if count == 1:
                    pixel = [candidates[0]['x_px'], candidates[0]['y_px']]
                    world = project(matrix, [pixel])[0].tolist()
                    status = 'ok'
                    detected += 1
            if status != 'ok':
                segment += 1
            writer.writerow([row['frame'], row['t_s'], status, segment, *pixel, *world, count])
    metadata.update(table_width_mm=profile['table_width_mm'], table_length_mm=profile['table_length_mm'],
                    calibration=profile, puck_size_filter=args.puck_size_filter, processed_frames=total, detected_frames=detected)
    (args.run/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print('Processed {} frames; puck detected in {}. Original capture timestamps retained.'.format(total, detected))


if __name__ == '__main__':
    main()

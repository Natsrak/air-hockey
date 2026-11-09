"""Capture one settled frame and calibrate automatically, without keyboard or GUI."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import cv2
from study_camera import TRACKING, open_camera, capture_frame, automatic_profile, camera_metadata
from nano.vision import camera_arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    camera_arguments(parser)
    parser.set_defaults(source='/dev/video0', width=1280, height=720, fps=120)
    parser.add_argument('--fourcc', choices=['MJPG', 'YUYV'], default='YUYV')
    parser.add_argument('--measurements', type=Path, default=TRACKING/'configs/rink_measurements.json')
    parser.add_argument('--image', type=Path, help='Optional offline calibration frame')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'runs')
    args = parser.parse_args()
    run = args.output/('calibration_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    run.mkdir(parents=True, exist_ok=False)
    camera = None
    result = dict(status='starting', camera=camera_metadata(args))
    try:
        if args.image:
            frame = cv2.imread(str(args.image))
            if frame is None:
                raise ValueError('Cannot read calibration image')
        else:
            camera = open_camera(args)
            frame = capture_frame(camera)
            camera.close()
        if not cv2.imwrite(str(run/'frame.png'), frame):
            raise OSError('Could not save captured frame')
        profile, annotated, mask = automatic_profile(frame, args.measurements)
        identity = camera_metadata(args) if not args.image else dict(source='offline_image', width=frame.shape[1], height=frame.shape[0], fps=None, fourcc=None, backend='image')
        profile.update(camera=identity, created_utc=datetime.now(timezone.utc).isoformat())
        for name, pixels in [('preview.png', annotated), ('mask.png', mask)]:
            if not cv2.imwrite(str(run/name), pixels):
                raise OSError('Could not save '+name)
        (run/'calibration.json').write_text(json.dumps(profile, indent=2)+'\n')
        result.update(status='completed', center_error_mm=profile['center_error_mm'],
                      table_corners_in_image=profile['table_corners_in_image'])
        if not profile['table_corners_in_image']:
            result['warning'] = 'Some table corners are outside view; do not study collisions in unseen regions.'
    except Exception as error:
        result.update(status='failed', error=str(error))
    finally:
        if camera is not None:
            camera.close()
        (run/'result.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result, indent=2), flush=True)
        print('Saved:', run, flush=True)
    return 0 if result['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())

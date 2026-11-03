"""One-time click-assisted calibration; writes no files until Enter accepts."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import cv2
import numpy as np
from calibration import (DEFAULT_OUTPUT, NAMES, local_blue_center, build_profile,
                         draw_axes, scoped_output, project)
from diagnostics import load_settings, camera_args, DEFAULT_CONFIG
from nano.vision import Camera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--image', help='Optional unchanged camera image instead of live capture')
    parser.add_argument('--width-mm', type=float, default=387.35)
    parser.add_argument('--length-mm', type=float, default=920.75)
    args = parser.parse_args()
    output = scoped_output(args.output)
    settings, _ = load_settings(args.config)
    camera = Camera(camera_args(settings))
    points, methods = [], []
    frozen = bool(args.image)
    frame = None
    scale = 1
    mouse = None
    message = 'SPACE freezes a clear image; q quits.'
    title = 'One-time calibration - six clicks - no motors'
    def click(event, x, y, flags, param):
        nonlocal mouse
        mouse = [x/scale, y/scale]
        if event != cv2.EVENT_LBUTTONDOWN or not frozen or len(points) >= 6:
            return
        if not (0 <= mouse[0] < frame.shape[1] and 0 <= mouse[1] < frame.shape[0]):
            return
        if len(points) < 5 and not flags & cv2.EVENT_FLAG_SHIFTKEY:
            point, method = local_blue_center(frame, mouse)
        else:
            point, method = mouse.copy(), 'manual click'
        points.append(point)
        methods.append(method)
    try:
        if args.image:
            frame = cv2.imread(args.image)
            if frame is None:
                raise ValueError('Cannot read calibration image')
        else:
            camera.open()
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(title, click)
        print('SPACE freezes. Click: O-top (right), O-bottom (right), D-top (left), D-bottom (left), center, upper-left origin.')
        print('SHIFT-click forces manual point; u undoes; r resets; ENTER exports; q cancels.')
        print('For a rounded table corner, use the implied intersection of the straight inner boundaries.')
        while True:
            if not frozen:
                frame = camera.read()
            shown = frame.copy()
            data = None
            if len(points) == 6:
                try:
                    data = build_profile(points, frame.shape[1::-1], args.width_mm, args.length_mm)
                    draw_axes(shown, data['matrix'])
                    message = 'ENTER saves axes. Center consistency: {:.1f} mm (not an accuracy guarantee)'.format(data['center_consistency_mm'])
                except (ValueError, cv2.error) as error:
                    message = str(error)
            elif frozen:
                message = 'Click '+NAMES[len(points)]
            for i, point in enumerate(points):
                loc = tuple(np.int32(point))
                cv2.circle(shown, loc, 6, (0, 255, 0), 2)
                cv2.putText(shown, '{} {}'.format(i+1, NAMES[i]), loc, cv2.FONT_HERSHEY_SIMPLEX, .5, (0,255,0), 1)
            scale = min(1, 1200/shown.shape[1], 680/shown.shape[0])
            shown = cv2.resize(shown, None, fx=scale, fy=scale)
            lines = [message, 'SPACE freeze/live | SHIFT-click manual | u undo | r reset | ENTER save | q quit']
            if methods:
                lines.append('Last point: '+methods[-1])
            if data is not None and mouse is not None:
                cm = project(data['matrix'], [mouse])[0]
                lines.append('Cursor X={:.1f} mm, Y={:.1f} mm'.format(*cm))
            panel = np.zeros((28*len(lines)+12, shown.shape[1], 3), np.uint8)
            for i, line in enumerate(lines):
                cv2.putText(panel,line,(8,23+28*i),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
            cv2.imshow(title,np.vstack([shown,panel]))
            key=cv2.waitKey(20)&255
            if key in (ord('q'),27) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                break
            if key==ord(' ') and not args.image:
                frozen=not frozen
                points.clear(); methods.clear()
                message='SPACE freezes a clear image.'
            if key==ord('r'):
                points.clear(); methods.clear()
            if key==ord('u') and points:
                points.pop(); methods.pop()
            if key in (10,13) and data is not None:
                data['point_methods']=methods
                data['created_utc']=datetime.now(timezone.utc).isoformat()
                data['camera']=vars(camera_args(settings))
                output.parent.mkdir(parents=True,exist_ok=True)
                # Store a raw reference and an annotated preview alongside the accepted export.
                for suffix,pixels in [('.raw.png',frame),('.preview.png',shown)]:
                    if not cv2.imwrite(str(output.with_suffix(suffix)),pixels):
                        raise OSError('Could not save calibration reference image')
                output.write_text(json.dumps(data,indent=2)+'\n')
                print('Saved calibration:',output)
                break
    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError,ValueError,RuntimeError,KeyError,cv2.error) as error:
        raise SystemExit(str(error))

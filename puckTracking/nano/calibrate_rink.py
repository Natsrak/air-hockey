"""Click five rink landmarks once, preview axes, and export calibration JSON."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np
from geometry import NAMES, build_calibration, draw_axes, project
from vision import Camera, camera_arguments, validate_mode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    camera_arguments(parser)
    parser.add_argument('--image', help='Calibrate from an unresized frame captured on the Nano')
    parser.add_argument('--output', default='calibration.json')
    parser.add_argument('--width-cm', type=float, default=38.735)
    parser.add_argument('--length-cm', type=float, default=92.075)
    args = parser.parse_args()
    validate_mode(args)
    camera = Camera(args)
    points = []
    mouse = None
    frame = None
    scale = 1.0
    message = 'Remove puck. SPACE freezes a clear image.'
    frozen = bool(args.image)
    window = 'One-time rink calibration'
    def click(event, x, y, flags, param):
        nonlocal mouse
        mouse = [x/scale, y/scale]
        if event == cv2.EVENT_LBUTTONDOWN and frozen and len(points) < 5:
            if 0 <= mouse[0] < frame.shape[1] and 0 <= mouse[1] < frame.shape[0]:
                points.append(mouse.copy())
    try:
        if args.image:
            frame = cv2.imread(args.image)
            if frame is None:
                raise ValueError('Cannot read image: '+args.image)
            message = 'Click landmarks in order. u undoes; r resets.'
        else:
            camera.open()
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window, click)
        print('Click D-top, D-bottom, O-top, O-bottom, Center. Robot goal must be at image right.')
        print('SPACE freeze/live; u undo; r reset; ENTER export; q cancel. Hover to check coordinates.')
        while True:
            if not frozen:
                frame = camera.read()
            shown = frame.copy()
            data = None
            if len(points) == 5:
                try:
                    data = build_calibration(points, frame.shape[1::-1], args.width_cm, args.length_cm)
                    draw_axes(shown, data['matrix'])
                    offset = data['center_offset_cm']
                    message = f'ENTER exports. Center consistency offset: {offset:.2f} cm'
                    if offset > 3:
                        message = f'CHECK CLICKS: center offset {offset:.2f} cm. ENTER accepts.'
                except (ValueError, cv2.error) as error:
                    message = str(error)
            for i, point in enumerate(points):
                loc = tuple(np.int32(point))
                cv2.circle(shown, loc, 6, (0, 255, 0), 2)
                cv2.putText(shown, NAMES[i], loc, cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 0), 2)
            text = [message, ('Click '+NAMES[len(points)]) if frozen and len(points) < 5 else
                    'SPACE: freeze/live | u: undo | r: reset | ENTER: save | q: quit']
            if data is not None and mouse is not None:
                cm = project(data['matrix'], [mouse])[0]
                text.append(f'Cursor: ({mouse[0]:.1f}, {mouse[1]:.1f}) px = ({cm[0]:.2f}, {cm[1]:.2f}) cm')
            scale = min(1, 1400/shown.shape[1], 800/shown.shape[0])
            shown = cv2.resize(shown, None, fx=scale, fy=scale)
            panel = np.zeros((95, shown.shape[1], 3), np.uint8)
            for i, line in enumerate(text):
                cv2.putText(panel, line, (8, 25+i*28), cv2.FONT_HERSHEY_SIMPLEX, .52, (255, 255, 255), 1)
            cv2.imshow(window, np.vstack([shown, panel]))
            key = cv2.waitKey(20) & 0xff
            if key in (ord('q'), 27):
                return
            if key == ord(' ') and not args.image:
                frozen = not frozen
                points.clear()
                message = 'Click the five dot centers.' if frozen else 'SPACE freezes a clear image.'
            if key == ord('r'):
                points.clear()
            if key == ord('u') and points:
                points.pop()
            if key in (10, 13) and data is not None:
                data['created_utc'] = datetime.now(timezone.utc).isoformat()
                data['capture'] = dict(source=args.source, backend=args.backend,
                                       requested_fps=args.fps, from_image=args.image)
                output = Path(args.output)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(data, indent=2)+'\n')
                cv2.imwrite(str(output.with_suffix('.preview.png')), shown)
                print('Exported', output.resolve())
                return
    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (RuntimeError, ValueError, OSError, cv2.error) as error:
        raise SystemExit(str(error))

"""Save an unresized Nano camera frame for calibration on another computer."""
import argparse
import cv2
from vision import Camera, camera_arguments, validate_mode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    camera_arguments(parser)
    parser.add_argument('--output', default='rink_frame.png')
    args = parser.parse_args()
    validate_mode(args)
    camera = Camera(args)
    try:
        camera.open()
        frame = camera.read()
        if not cv2.imwrite(args.output, frame):
            raise OSError('Could not save '+args.output)
        print('Saved unresized frame:', args.output, frame.shape[1::-1])
    finally:
        camera.close()


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError, cv2.error) as error:
        raise SystemExit(str(error))

"""Measure calibrated stationary puck detection accuracy interactively over SSH."""
import argparse
from contextlib import closing
import sys
import time

from benchmark_io import REFACTOR, open_csv, read_pair

COLUMNS = (
    'measured_x_mm', 'measured_y_mm', 'camera_x_mm', 'camera_y_mm',
    'error_x_mm', 'error_y_mm',
)


def sample(camera, observe, divisor, after, timeout, max_age):
    deadline = after + timeout
    first = None
    while time.monotonic() < deadline:
        try:
            frame = camera.read(divisor)
        except TimeoutError:
            return None
        except RuntimeError as error:
            if str(error).startswith('Stale camera frame'):
                return None
            raise
        received = camera.received
        if received <= after:
            continue
        puck = observe(frame)['puck_xy_m']
        now = time.monotonic()
        if now >= deadline:
            return None
        if puck is None or now - received > max_age:
            first = None
        elif first is None:
            first = puck
        else:
            return tuple((a + b) * 500 for a, b in zip(first, puck))
    return None


def collect(camera, observe, options):
    with open_csv('detection', COLUMNS) as writer:
        while True:
            measured = read_pair('Enter the stationary puck center x y in mm (or quit): ')
            if measured is None:
                return
            detected = sample(camera, observe, options['downsample'], time.monotonic(),
                              options['stall_timeout_s'], options['max_age_ms'] / 1000)
            if detected is None:
                print('No valid two-frame sample. Re-enter the same coordinates to retry.')
                continue
            x, y = measured
            camera_x, camera_y = detected
            writer.writerow((x, y, round(camera_x, 6), round(camera_y, 6),
                             round(camera_x - x, 6), round(camera_y - y, 6)))
            print(f'Camera average: ({camera_x:.2f}, {camera_y:.2f}) mm')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', help='Camera device path')
    args = parser.parse_args()

    sys.path.insert(0, str(REFACTOR / 'refactor-vision'))
    try:
        import vision

        settings = vision.load_settings(vision.DEFAULT_CONFIG)
        options = settings['camera']
        camera = vision.LatestCamera(
            args.source if args.source is not None else options['source'],
            options['width'], options['height'], options['fps'],
            options['stall_timeout_s'], options['max_age_ms'] / 1000,
            camera_format=options['format'],
        )
        with closing(camera):
            camera.open()
            print('Calibrating. Keep all five blue dots visible.', flush=True)
            profile, _, _ = vision.calibrate(camera, settings)
            matrix = vision.tracking_matrix(profile['matrix'], options['downsample'])
            hsv = vision.detector_settings(settings['hsv'], options['downsample'])

            def observe(frame):
                return vision.observe(frame, matrix, hsv, settings['table'], min_y_m=0)

            print('Calibration complete.')
            collect(camera, observe, options)
    except EOFError:
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f'Detection benchmark ended: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

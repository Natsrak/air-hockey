"""K1: locate a stationary puck within 2 cm, using the gameplay camera path.

Same camera format (YUYV on the Jetson), calibration, downsample and detector
as gameplay. At each position the script averages at least 60 frames and
records the per-axis standard deviation and the detection rate.
Pass: every position's mean within 20 mm (radial) of the tape-measured center.
Motor power can stay OFF; push the mallet out of view.
"""
import argparse
from contextlib import closing
import csv
import math
from pathlib import Path
import statistics
import sys
import time

from benchmark_io import (REFACTOR, add_run_arguments, finish_run, open_csv, open_run, panel_event, pyplot,
                          read_pair, save_figure, write_meta)

LIMIT_MM = 20.0
MIN_POSITIONS = 9
FRAMES = 60
MIN_DETECTION_RATE = .9
COLUMNS = ('position', 'measured_x_mm', 'measured_y_mm', 'camera_x_mm', 'camera_y_mm', 'error_x_mm',
           'error_y_mm', 'radial_mm', 'std_x_mm', 'std_y_mm', 'detected_frames', 'processed_frames',
           'detection_rate')

PROCEDURE = """
K1 measurement procedure (motor power off, mallet out of the camera view)
  Table frame: origin at the playing-surface corner on the robot's end (the
  upper-left corner in the camera image), +x across the width, +y toward the
  opponent.
  1. Plan at least 9 positions spread over the whole table: near both side
     rails, near the robot-end wall, the center, and the opponent's half.
  2. Place the puck. Measure its center:
       x = distance from the -X side rail to the puck's near edge + puck radius
       y = distance from the robot-end wall to the puck's near edge + puck radius
     Measure along the table surface with a steel rule or tape, square to the
     wall. Measure the puck diameter once with calipers.
  3. Step away, keep the puck still and the five blue dots visible, and enter
     "x y". The script averages {} frames.
  Type quit when done. Each position is saved as it is measured.
""".format(FRAMES)


def sample(camera, observe, divisor, after, timeout, max_age, frames=FRAMES):
    """Average >= frames detections of a still puck. Returns a dict or None on timeout."""
    deadline = after + timeout
    points, processed = [], 0
    # Read fresh frames until enough detections or the timeout.
    while time.monotonic() < deadline and len(points) < frames:
        try:
            frame = camera.read(divisor)
        except TimeoutError:
            return None
        except RuntimeError as error:
            if str(error).startswith('Stale camera frame'):  # skip stale frames, retry
                continue
            raise
        received = camera.received
        if received <= after:  # frame predates this position's request
            continue
        processed += 1
        puck = observe(frame)['puck_xy_m']
        if puck is not None and time.monotonic() - received <= max_age:  # fresh detection, m to mm
            points.append((puck[0] * 1000, puck[1] * 1000))
    if len(points) < frames:  # timed out short of the frame count
        return None
    xs, ys = zip(*points)
    return dict(x=statistics.mean(xs), y=statistics.mean(ys), std_x=statistics.stdev(xs),
                std_y=statistics.stdev(ys), detected=len(points), processed=processed,
                rate=len(points) / processed)


def collect(camera, observe, options, writer, timeout, panel=False):
    """Prompt for measured puck centers, sample each, and save a CSV row per position."""
    rows = []
    note = ''
    # One iteration per puck position until the operator quits.
    while True:
        if panel:
            # The touchscreen asks for X then Y; Done sends quit.
            panel_event('benchmark_prompt', mode='xy', title='Position {}'.format(len(rows) + 1), done='Done',
                        detail='{}Center: rail/wall to edge + radius. Done after {}+.'.format(
                            note, MIN_POSITIONS))
            measured = read_pair('')
        else:
            measured = read_pair('Position {}: enter the measured puck center x y in mm (or quit): '.format(
                len(rows) + 1))
        if measured is None:  # operator quit
            return rows
        if panel:  # tell the touchscreen sampling started
            panel_event('benchmark_phase', phase='sampling')
        result = sample(camera, observe, options['downsample'], time.monotonic(), timeout,
                        options['max_age_ms'] / 1000)
        if result is None:  # too few detections: re-measure this position
            print('Fewer than {} detections before the timeout. Check the puck and retry the same position.'
                  .format(FRAMES))
            note = 'No puck fix, retry. '
            continue
        x, y = measured
        error_x, error_y = result['x'] - x, result['y'] - y
        row = (len(rows) + 1, x, y, round(result['x'], 3), round(result['y'], 3), round(error_x, 3),
               round(error_y, 3), round(math.hypot(error_x, error_y), 3), round(result['std_x'], 3),
               round(result['std_y'], 3), result['detected'], result['processed'], round(result['rate'], 4))
        writer.writerow(row)
        rows.append(dict(zip(COLUMNS, row)))
        print('Camera mean ({:.2f}, {:.2f}) mm, error {:.2f} mm, std ({:.2f}, {:.2f}) mm, {:.0%} detected'.format(
            result['x'], result['y'], row[7], result['std_x'], result['std_y'], result['rate']))
        note = 'Last {:.1f} mm, {:.0%} seen. '.format(row[7], result['rate'])
        if result['rate'] < MIN_DETECTION_RATE:  # warn only; the position still counts
            print('Warning: detection rate below {:.0%} at this position.'.format(MIN_DETECTION_RATE))


def summarize(rows):
    """Aggregate per-position errors and grade K1: pass, fail, inconclusive or invalid."""
    if not rows:  # nothing measured
        return dict(count=0), 'invalid'
    radial = [row['radial_mm'] for row in rows]
    result = dict(count=len(rows), mean_radial_mm=statistics.mean(radial), max_radial_mm=max(radial),
                  max_abs_x_mm=max(abs(r['error_x_mm']) for r in rows),
                  max_abs_y_mm=max(abs(r['error_y_mm']) for r in rows),
                  mean_error_x_mm=statistics.mean(r['error_x_mm'] for r in rows),
                  mean_error_y_mm=statistics.mean(r['error_y_mm'] for r in rows),
                  max_std_mm=max(max(r['std_x_mm'], r['std_y_mm']) for r in rows),
                  min_detection_rate=min(r['detection_rate'] for r in rows),
                  over_20_mm=sum(value > LIMIT_MM for value in radial), minimum_positions=MIN_POSITIONS)
    if len(rows) < MIN_POSITIONS:  # too few positions to grade
        return result, 'inconclusive'
    return result, 'pass' if result['over_20_mm'] == 0 else 'fail'


def headline(result):
    """One-line K1 result summary for the run record."""
    if not result.get('count'):  # nothing measured
        return 'no positions measured'
    return ('{count} positions; radial mean {mean_radial_mm:.2f} max {max_radial_mm:.2f} mm; '
            'max frame std {max_std_mm:.2f} mm; min detection {min_detection_rate:.0%}').format(**result)


def plot(directory, table_mm=(660.4, 1348.74)):
    """True vs reported positions on the table outline, error vectors scaled up."""
    plt = pyplot()
    paths = sorted(Path(directory).glob('detection*.csv'))
    if plt is None or not paths:  # no matplotlib or no data
        return None
    with paths[-1].open(newline='') as stream:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    scale = 10
    figure, axis = plt.subplots(figsize=(4.6, 8))
    axis.plot([0, table_mm[0], table_mm[0], 0, 0], [0, 0, table_mm[1], table_mm[1], 0], 'k-', linewidth=1)
    # Mark each true center with its scaled error arrow and 20 mm pass circle.
    for row in rows:
        axis.plot(row['measured_x_mm'], row['measured_y_mm'], 'k+')
        axis.arrow(row['measured_x_mm'], row['measured_y_mm'], row['error_x_mm'] * scale,
                   row['error_y_mm'] * scale, color='C3', width=2, length_includes_head=True)
        axis.add_patch(plt.Circle((row['measured_x_mm'], row['measured_y_mm']), LIMIT_MM * scale,
                                  fill=False, linestyle='--', color='0.6', linewidth=.8))
    axis.set_aspect('equal')
    axis.set_xlabel('Table x (mm)')
    axis.set_ylabel('Table y (mm), robot end at 0')
    axis.set_title('K1 puck location error\n(arrows and dashed 20 mm circles x{})'.format(scale))
    path = Path(directory) / 'k1_detection_error.png'
    save_figure(figure, path)
    plt.close(figure)
    return path


def main():
    """Run K1: calibrate the camera, measure puck positions, grade and plot."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', help='Camera device path')
    parser.add_argument('--camera-format', choices=('MJPG', 'YUYV'), help='Override settings.json')
    parser.add_argument('--panel', action='store_true', help=argparse.SUPPRESS)  # touchscreen prompts
    add_run_arguments(parser)
    args = parser.parse_args()

    sys.path.insert(0, str(REFACTOR / 'refactor-vision'))
    directory = None
    try:
        import vision

        settings = vision.load_settings(vision.DEFAULT_CONFIG, camera_format=args.camera_format)
        options = settings['camera']
        directory = open_run(args, 'k1', motor_power='off')
        print(PROCEDURE)
        camera = vision.LatestCamera(
            args.source if args.source is not None else options['source'],
            options['width'], options['height'], options['fps'],
            options['stall_timeout_s'], options['max_age_ms'] / 1000,
            camera_format=options['format'],
        )
        with closing(camera):
            camera.open()
            print('Calibrating. Keep all five blue dots visible.', flush=True)
            if args.panel:  # tell the touchscreen calibration started
                panel_event('benchmark_phase', phase='calibrating')
            profile, _, _ = vision.calibrate(camera, settings)
            matrix = vision.tracking_matrix(profile['matrix'], options['downsample'])
            hsv = vision.detector_settings(settings['hsv'], options['downsample'])
            write_meta(directory, camera=getattr(camera, 'negotiated', None), camera_format=options['format'],
                       downsample=options['downsample'], calibration=profile,
                       calibration_center_error_xy_mm=profile.get('center_error_xy_mm'))

            def observe(frame):
                """Detect the puck in one frame with the gameplay detector."""
                return vision.observe(frame, matrix, hsv, settings['table'], min_y_m=0)

            print('Calibration complete. Center-dot error {} mm.'.format(
                [round(v, 2) for v in profile.get('center_error_xy_mm', [])]))
            with open_csv('detection', COLUMNS, directory) as writer:
                rows = collect(camera, observe, options, writer, max(10., options['stall_timeout_s']),
                               args.panel)
        result, status = summarize(rows)
        finish_run(directory, result, status, headline(result))
        plot(directory, (settings['table']['width_mm'], settings['table']['length_mm']))
        return 0 if status == 'pass' else 2
    except EOFError:
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print('Detection benchmark ended: {}'.format(error), file=sys.stderr)
        return 1


if __name__ == '__main__':  # run as a script
    sys.exit(main())

"""K4: reach a commanded position within 2 cm (operator-measured endpoint offsets).

Two modes:
  homed    (default) switch-home once, then command absolute table-frame targets.
           This is the K4 result to report: it includes any homing frame error.
  set-pos  the old relative mode: no homing, SET_POS declares the start point.

Motor power must be ON. The route is the 254 mm square plus both diagonals
(14 moves), repeated --repetitions times (default 3). At every stop the operator
measures the mallet center's offset from the target mark with calipers.
Pass: every stop within 20 mm radial (the K4 spec). Per-axis and radial
mean/max and the spread across repetitions are reported too.
"""
import argparse
from contextlib import closing
import csv
import math
from pathlib import Path
import statistics
import sys

from benchmark_io import (add_run_arguments, finish_run, open_csv, open_run, panel_event, pyplot, read_numbers,
                          read_pair, save_figure, write_meta)
from gantry_bench import (ROUTE, SIDE_MM, checked_state, collect_move, homing, movement, open_gantry,
                          preflight, set_reference, square)

LIMIT_MM = 20.0
POSITION_TOLERANCE_MM = 0.1
DEFAULT_ORIGIN = (200.0, 200.0)
COLUMNS = ('repetition', 'move', 'target_x_mm', 'target_y_mm', 'offset_x_mm', 'offset_y_mm', 'radial_mm',
           'readings_mm', 'pico_x_mm', 'pico_y_mm', 'accepted_t_ms', 'planned_arrival_us',
           'observed_arrival_us', 'arrival_error_us')

PROCEDURE = """
K4 measurement procedure
  Before the run (motor power OFF, gantry pushed clear):
    1. For each corner A B C D, tape two long, thin crossing lines on the table:
       one parallel to X at the target y, one parallel to Y at the target x.
       Measure x from the -X side rail and y from the robot-end wall, both at
       table-surface level, with a tape or steel rule (target +/-0.5 mm).
  At each stop the script prints the target. Measure with calipers (depth rod):
       L = from the Y-parallel line to the mallet rim's leftmost (-X) edge
       R = from the Y-parallel line to the rim's rightmost (+X) edge
       N = from the X-parallel line to the rim's near (-Y, robot-end) edge
       F = from the X-parallel line to the rim's far (+Y) edge
    Enter "L R N F". The script computes dx = (R - L)/2, dy = (F - N)/2.
    Or enter "dx dy" directly: the signed offset of the mallet center from the
    target, + toward +X / +Y.
  Type quit to stop. Saved stops stay in the CSV.
"""


def offsets_from(readings):
    """Signed (dx, dy) mm from either "dx dy" or the four caliper gaps "L R N F"."""
    if len(readings) == 2:  # offsets entered directly
        return readings[0], readings[1]
    left, right, near, far = readings
    return (right - left) / 2, (far - near) / 2


def target_state(client, reference, target):
    """Checked Pico STATE, failing unless its position is within 0.1 mm of target."""
    state = checked_state(client, reference)
    # The Pico's own position must match the commanded target.
    if any(abs(state[axis + '_mm'] - value) > POSITION_TOLERANCE_MM for axis, value in zip('xy', target)):
        raise RuntimeError('Pico did not reach the commanded target {}: {}'.format(target, state))
    return state


def run_route(client, settings, points, reference, repetitions, writer, arrival, panel=False):
    """Drive the square route, asking for the measured offset at each stop; (rows, completed)."""
    timeout = settings['park_timeout_s']
    rows = []
    stops = repetitions * (len(ROUTE) - 1)
    # Each repetition walks the whole route, one MOVE per leg.
    for repetition in range(1, repetitions + 1):
        for start, end in zip(ROUTE, ROUTE[1:]):
            target = points[end]
            if panel:  # touchscreen shows "moving"
                panel_event('benchmark_phase', phase='moving')
            try:
                accepted, timing = collect_move(client, target, timeout, arrival=arrival)
                state = target_state(client, reference, target)
            except (Exception, KeyboardInterrupt):
                # Stop the gantry before propagating any failure.
                try:
                    client.stop(confirm=True)
                except Exception as error:
                    print('Could not confirm STOP: {}'.format(error), file=sys.stderr)
                raise
            label = 'r{} {}->{}'.format(repetition, start, end)
            if panel:  # ask on the touchscreen, else in the terminal
                # The touchscreen asks for the four caliper gaps; Done sends quit.
                panel_event('benchmark_prompt', mode='xy', labels=['L', 'R', 'N', 'F'], done='Done',
                            title='Stop {}/{} at {}'.format(len(rows) + 1, stops, end),
                            detail='Gaps from the tape lines to the rim: L/R = -X/+X edge, N/F = -Y/+Y edge.')
                readings = read_numbers('', (4,))
            else:
                readings = read_numbers('{} target {} ({:g}, {:g}) mm. Enter L R N F or dx dy (or quit): '.format(
                    label, end, target[0], target[1]), (2, 4))
            if readings is None:  # operator quit: run incomplete
                return rows, False
            dx, dy = offsets_from(readings)
            planned = (timing or {}).get('planned_arrival_us')
            observed = (timing or {}).get('observed_arrival_us')
            row = (repetition, '{}->{}'.format(start, end), target[0], target[1], round(dx, 3), round(dy, 3),
                   round(math.hypot(dx, dy), 3), ' '.join('{:g}'.format(v) for v in readings),
                   state['x_mm'], state['y_mm'], accepted.get('t_ms'), planned, observed,
                   observed - planned if type(planned) is int and type(observed) is int else None)
            writer.writerow(row)
            rows.append(dict(zip(COLUMNS, row)))
    return rows, True


def stats(values):
    """Mean, max absolute and sample std dev (mm) of a list of offsets."""
    return dict(mean_mm=statistics.mean(values), max_abs_mm=max(map(abs, values)),
                std_mm=statistics.stdev(values) if len(values) > 1 else None)


def summarize(rows, complete, repetitions):
    """Aggregate stop offsets, per-corner repeatability and arrival timing; grade K4."""
    if not rows:  # no stops measured
        return dict(count=0), 'invalid' if not complete else 'fail'
    result = dict(count=len(rows), complete=complete, repetitions_planned=repetitions,
                  x=stats([r['offset_x_mm'] for r in rows]), y=stats([r['offset_y_mm'] for r in rows]),
                  radial=stats([r['radial_mm'] for r in rows]),
                  over_20_mm=sum(r['radial_mm'] > LIMIT_MM for r in rows))
    spread = {}
    # Repeatability: offset spread of all stops at each corner.
    for corner in 'ABCD':
        stops = [r for r in rows if r['move'].endswith(corner)]
        if len(stops) > 1:  # std dev needs two stops
            spread[corner] = dict(count=len(stops),
                                  std_x_mm=statistics.stdev(r['offset_x_mm'] for r in stops),
                                  std_y_mm=statistics.stdev(r['offset_y_mm'] for r in stops))
    result['spread_by_corner'] = spread
    timing = [r['arrival_error_us'] for r in rows if r['arrival_error_us'] is not None]
    if timing:  # only with arrival-timing firmware
        result['arrival_error_us'] = dict(min=min(timing), max=max(timing))
    if not complete:  # stopped early: not gradable
        return result, 'invalid'
    return result, 'pass' if result['over_20_mm'] == 0 else 'fail'


def headline(result):
    """One-line K4 result summary for the run record."""
    if not result.get('count'):  # nothing measured
        return 'no stops measured'
    return '{} stops; radial mean {:.2f} max {:.2f} mm; |x| max {:.2f}, |y| max {:.2f} mm; {} over 20 mm'.format(
        result['count'], result['radial']['mean_mm'], result['radial']['max_abs_mm'], result['x']['max_abs_mm'],
        result['y']['max_abs_mm'], result['over_20_mm'])


def read_rows(path):
    """Read a saved K4 CSV, converting offsets and targets to floats."""
    with Path(path).open(newline='') as stream:
        return [dict(row, offset_x_mm=float(row['offset_x_mm']), offset_y_mm=float(row['offset_y_mm']),
                     target_x_mm=float(row['target_x_mm']), target_y_mm=float(row['target_y_mm']))
                for row in csv.DictReader(stream)]


def plot(directory):
    """Targets with each stop's error vector (scaled up so millimeters are visible)."""
    plt = pyplot()
    paths = sorted(Path(directory).glob('movement_square*.csv'))
    if plt is None or not paths:  # no matplotlib or no data
        return None
    rows = read_rows(paths[-1])
    figure, (route, errors) = plt.subplots(1, 2, figsize=(10, 4.6))
    scale = 5
    for row in rows:  # target mark plus scaled error arrow per stop
        route.plot(row['target_x_mm'], row['target_y_mm'], 'k+')
        route.arrow(row['target_x_mm'], row['target_y_mm'], row['offset_x_mm'] * scale,
                    row['offset_y_mm'] * scale, color='C3', width=.6, length_includes_head=True)
    route.set_aspect('equal')
    route.set_xlabel('Table x (mm)')
    route.set_ylabel('Table y (mm)')
    route.set_title('Targets and endpoint error (arrows x{})'.format(scale))
    errors.plot([r['offset_x_mm'] for r in rows], [r['offset_y_mm'] for r in rows], 'o', markersize=4)
    circle = plt.Circle((0, 0), LIMIT_MM, fill=False, linestyle='--', color='k')
    errors.add_patch(circle)
    errors.set_xlim(-LIMIT_MM * 1.2, LIMIT_MM * 1.2)
    errors.set_ylim(-LIMIT_MM * 1.2, LIMIT_MM * 1.2)
    errors.set_aspect('equal')
    errors.axhline(0, color='0.7', linewidth=.8)
    errors.axvline(0, color='0.7', linewidth=.8)
    errors.set_xlabel('dx (mm)')
    errors.set_ylabel('dy (mm)')
    errors.set_title('Offsets; dashed circle = 20 mm spec')
    path = Path(directory) / 'k4_endpoint_offsets.png'
    save_figure(figure, path)
    plt.close(figure)
    return path


def main():
    """Run K4: set the reference, drive the route, record offsets, grade and plot."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', default='auto', help='Pico serial device path, or auto')
    parser.add_argument('--mode', choices=('homed', 'set-pos'), default='homed')
    parser.add_argument('--origin', nargs=2, type=float, metavar=('X', 'Y'),
                        help='Corner A in table mm (homed default {:g} {:g})'.format(*DEFAULT_ORIGIN))
    parser.add_argument('--side-mm', type=float, default=SIDE_MM)
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--motor-power-on', action='store_true', required=True,
                        help='Confirm motor power is on and the table is clear')
    parser.add_argument('--panel', action='store_true', help=argparse.SUPPRESS)  # touchscreen prompts
    add_run_arguments(parser)
    args = parser.parse_args()
    if args.repetitions < 1:  # need at least one lap
        parser.error('--repetitions must be at least 1')
    print(PROCEDURE)
    try:
        client, settings = open_gantry(args.port)
        with closing(client):
            # Arrival timing is recorded when the benchmark image is flashed. K4 itself needs only
            # the gantry's normal safety configuration.
            config, workspace, home = preflight(client, settings)
            arrival = config.get('move_arrival_result') is True
            # Homed runs default corner A; set-pos asks where the mallet sits.
            if args.mode == 'homed':
                origin = tuple(args.origin) if args.origin else DEFAULT_ORIGIN
            else:
                origin = tuple(args.origin) if args.origin else read_pair(
                    'Place the mallet at A. Enter its table x y in mm (or quit): ')
                if origin is None:  # operator quit
                    return 0
            points = square(origin, workspace, args.side_mm)
            directory = open_run(args, 'k4', mode=args.mode, pico_config=config, workspace=workspace,
                                 targets_mm=points, repetitions=args.repetitions)
            # Home on the switches and park at A, or declare A with SET_POS.
            if args.mode == 'homed':
                if args.panel:  # confirm on the touchscreen, else the terminal
                    panel_event('benchmark_prompt', mode='continue', title='Home the gantry', button='Home',
                                detail='Motor power ON. Clear the table, then tap Home.')
                    input()
                    panel_event('benchmark_phase', phase='homing')
                else:
                    input('Clear the table, then press Enter to home the gantry. ')
                homing.home(client, workspace, home)
                reference = 'switch_homing'
                movement.move(client, tuple(mm / 1000 for mm in points['A']), workspace, settings['park_timeout_s'])
            else:
                set_reference(client, origin, settings['park_timeout_s'])
                reference = 'manual_set_pos'
            target_state(client, reference, points['A'])
            print('At A {}. Starting {} repetition(s).'.format(points['A'], args.repetitions))
            with open_csv('movement_square', COLUMNS, directory) as writer:
                try:
                    rows, complete = run_route(client, settings, points, reference, args.repetitions, writer,
                                               arrival, args.panel)
                except (Exception, KeyboardInterrupt) as error:
                    finish_run(directory, dict(error=str(error)), 'invalid', 'aborted: {}'.format(error))
                    raise
        result, status = summarize(rows, complete, args.repetitions)
        write_meta(directory, complete=complete)
        finish_run(directory, result, status, headline(result))
        plot(directory)
        return 0 if status == 'pass' else 2
    except EOFError:
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print('K4 benchmark ended: {}'.format(error), file=sys.stderr)
        return 1


if __name__ == '__main__':  # run as a script
    sys.exit(main())

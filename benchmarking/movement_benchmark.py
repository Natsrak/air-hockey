"""Measure gantry endpoint offsets and MOVE timing interactively over SSH."""
import argparse
from contextlib import closing
import math
import sys
import time

from benchmark_io import REFACTOR, open_csv, read_pair

ROUTE = 'ABCDADCBACABDBA'
SIDE_MM = 254.0
POSITION_TOLERANCE_MM = 0.5
MANUAL_SOURCE = 'manual_set_pos'
COLUMNS = (
    'move', 'target_x_mm', 'target_y_mm', 'offset_x_mm', 'offset_y_mm',
    'predicted_arrival_ms', 'pico_arrival_ms', 'pico_arrival_minus_prediction_ms',
)


def square(origin, workspace):
    x, y = origin
    points = {'A': (x, y), 'B': (x + SIDE_MM, y),
              'C': (x + SIDE_MM, y + SIDE_MM), 'D': (x, y + SIDE_MM)}
    for name, point in points.items():
        for axis, value in zip('xy', point):
            if not workspace[axis + 'min'] <= value <= workspace[axis + 'max']:
                raise ValueError(f'Target {name} {axis.upper()}={value} mm is outside the Pico workspace')
    return points


def timed_move(client, target, timeout):
    def reject_preemption(reply):
        if reply.get('status') in ('PREEMPTED', 'ABORTED'):
            raise RuntimeError(f"Pico MOVE was {reply['status'].lower()}")

    ident = client.send_move(target[0] / 1000, target[1] / 1000, angle_rad=0, measure_arrival=True)
    accepted = client.wait_for_status(ident, 'ACCEPTED', timeout, reject_preemption)
    predicted_ms = accepted.get('t_ms')
    if (type(predicted_ms) not in (int, float)
            or not math.isfinite(predicted_ms) or predicted_ms <= 0):
        raise RuntimeError(f'Invalid Pico arrival estimate: {predicted_ms}')
    done = client.wait_for_status(ident, 'DONE', timeout, reject_preemption)
    elapsed_us = done.get('arrival_elapsed_us')
    if type(elapsed_us) is not int or elapsed_us <= 0:
        raise RuntimeError('Pico DONE is missing a valid arrival_elapsed_us')
    arrival_ms = elapsed_us / 1000
    return predicted_ms, arrival_ms, arrival_ms - predicted_ms


def set_origin(client, movement, workspace, origin):
    ident = client.next_id
    client.next_id += 1
    movement.send(client.ser, dict(id=ident, cmd='SET_POS', x_mm=origin[0], y_mm=origin[1]))
    client.wait_for_status(ident, 'ACCEPTED', client.query_timeout)
    # SET_POS takes effect at the next firmware handoff.
    deadline = time.monotonic() + client.query_timeout
    while time.monotonic() < deadline:
        state = movement.query(client, 'STATE', 'state')
        if state.get('moving') is False:
            verify_origin(client, movement, workspace, origin)
            return
    raise TimeoutError('Pico did not settle after SET_POS')


def verify_origin(client, movement, workspace, origin):
    state = movement.idle_state(client, workspace, position_source=MANUAL_SOURCE)
    if any(abs(state[axis + '_mm'] - value) > POSITION_TOLERANCE_MM
           for axis, value in zip('xy', origin)):
        raise RuntimeError('Pico position differs from the declared start')


def run_route(client, movement, workspace, points, timeout):
    origin_x, origin_y = points['A']
    verify_origin(client, movement, workspace, points['A'])
    with open_csv('movement_square', COLUMNS) as writer:
        for start, end in zip(ROUTE, ROUTE[1:]):
            label = f'{start}->{end}'
            target = points[end]
            movement.idle_state(client, workspace, position_source=MANUAL_SOURCE)
            try:
                timing = timed_move(client, target, timeout)
                movement.idle_state(client, workspace, position_source=MANUAL_SOURCE)
                if client.limit_recovery_seen:
                    raise RuntimeError('Pico reported a limit recovery during the benchmark')
            except (Exception, KeyboardInterrupt):
                try:
                    client.stop(confirm=True)
                except Exception as error:
                    print(f'Could not confirm STOP: {error}', file=sys.stderr)
                raise
            x = round(target[0] - origin_x, 6)
            y = round(target[1] - origin_y, 6)
            offsets = read_pair(
                f'{label} target ({x:g}, {y:g}) mm from start. '
                'Enter signed dx dy from this target in mm (or quit): '
            )
            if offsets is None:
                return False
            writer.writerow((label, x, y, *offsets,
                             *(round(value, 3) for value in timing)))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', help='Pico serial device path, or auto')
    args = parser.parse_args()

    sys.path.insert(0, str(REFACTOR / 'refactor-movement'))
    try:
        import movement

        settings = movement.load_settings()
        if args.port is not None:
            settings['port'] = args.port
        if settings['port'] == 'auto':
            settings['port'] = movement.pico_port()
            if settings['port'] is None:
                raise RuntimeError('No Pico USB serial device found')
        with closing(movement.connect(settings)) as client:
            config, workspace = movement.configuration(client, settings)
            if config.get('move_arrival_timing') is not True:
                raise RuntimeError('Flash the Pico firmware with MOVE arrival timing before benchmarking')
            movement.disable_stream(client)
            origin = read_pair('Place the paddle at A. Enter its table x y in mm (or quit): ')
            if origin is None:
                return 0
            points = square(origin, workspace)
            set_origin(client, movement, workspace, origin)
            print('Start set to (0, 0) for benchmark measurements.')
            while True:
                command = input('Type run to benchmark or quit to exit: ').strip().lower()
                if command == 'quit':
                    return 0
                if command != 'run':
                    continue
                if not run_route(client, movement, workspace, points, settings['park_timeout_s']):
                    return 0
                print('Movement run complete.')
    except EOFError:
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f'Movement benchmark ended: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())

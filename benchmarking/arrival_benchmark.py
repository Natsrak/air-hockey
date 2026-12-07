"""Collect Pico-planned and emitted-step arrival times along the square route."""
import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import sys
import time

from benchmark_io import REFACTOR, open_csv
from movement_benchmark import ROUTE, SIDE_MM, square

for folder in ('refactor-movement', 'refactor-homing'):
    sys.path.insert(0, str(REFACTOR / folder))
import homing
import movement
from transport import send


def open_gantry(port):
    settings = movement.load_settings()
    settings['port'] = movement.pico_port() if port == 'auto' else port
    if not settings['port']:
        raise RuntimeError('No gantry Pico USB port found')
    return movement.connect(settings), settings


def preflight(client, settings, capability):
    movement.disable_stream(client)
    config, workspace = movement.configuration(client, settings)
    home = homing.load_settings()
    homing.verify_config(config, home)
    if (config.get(capability) is not True or config.get('motor_pulldowns') is not True
            or config.get('limit_recovery') != 'backoff_or_pause'):
        raise RuntimeError(f'Expected motion benchmark firmware with {capability} and current gantry safety')
    return config, workspace, home


def checked_state(client, reference):
    state = movement.query(client, 'STATE', 'state')
    if (state.get('homed') is not True or state.get('position_source') != reference
            or state.get('moving') is not False or 'move_id' in state or state.get('faults')
            or state.get('limits') or state.get('homing') or state.get('recovery_failed')
            or client.limit_recovery_seen or client.safety_recovery_active):
        raise RuntimeError(f'Unexpected gantry state or recovery event: {state}')
    return state


def collect_move(client, point, timeout, duration_ms=0, *, arrival=False, trace=False):
    ident = client.next_id
    client.next_id += 1
    samples = []

    def collect(reply):
        if reply.get('status') == 'ARRIVAL':
            samples.append(reply)
        if reply.get('status') in ('PREEMPTED', 'ABORTED'):
            raise RuntimeError(f'MOVE interrupted: {reply}')

    send(client.ser, dict(id=ident, cmd='MOVE', x_mm=point[0], y_mm=point[1],
                          t_ms=duration_ms, measure_arrival=arrival, trace_trajectory=trace))
    accepted = client.wait_for_status(ident, 'ACCEPTED', timeout, collect)
    client.wait_for_status(ident, 'DONE', timeout, collect)
    if arrival and not samples:
        client.wait_for_status(ident, 'ARRIVAL', timeout, collect)
    return accepted, samples[0] if samples else None


def summary(errors):
    absolute = sorted(map(abs, errors))
    return dict(count=len(errors), p95_absolute_us=absolute[math.ceil(.95 * len(errors)) - 1],
                worst_early_us=min(0, min(errors)), worst_late_us=max(0, max(errors)),
                over_2000_us=sum(value > 2000 for value in absolute), step_timing_faults=0)


def run(client, settings, workspace, home, powered, writer):
    timeout = settings['park_timeout_s']
    origin = (workspace['xmin'] + 20, workspace['ymin'] + 20)
    points = square(origin, workspace)
    reference = 'switch_homing' if powered else 'manual_set_pos'
    if powered:
        homing.home(client, workspace, home)
        movement.move(client, tuple(mm / 1000 for mm in origin), workspace, timeout)
    else:
        movement.query(client, 'SET_POS', 'ACCEPTED', x_mm=origin[0], y_mm=origin[1])
        time.sleep(.02)
    errors = []
    previous = checked_state(client, reference)
    if any(abs(previous[axis + '_mm'] - value) > .1 for axis, value in zip('xy', origin)):
        raise RuntimeError(f'Benchmark origin was not reached: {previous}')
    for duration in (0, 1500):
        print(json.dumps(dict(event='benchmark_phase', phase='scheduled' if duration else 'automatic')),
              flush=True)
        for repetition in range(1, 4):
            for start, end in zip(ROUTE, ROUTE[1:]):
                _, arrival = collect_move(client, points[end], timeout, duration, arrival=True)
                planned, observed = (arrival.get(k) for k in ('planned_arrival_us', 'observed_arrival_us'))
                requested = arrival.get('requested_arrival_us')
                valid = (arrival['outcome'] == 'measured' and not arrival['faults']
                         and type(planned) is int and type(observed) is int
                         and (not duration or type(requested) is int))
                error = observed - planned if valid else None
                writer.writerow(('move', powered, duration, repetition, start + end, arrival['id'],
                                 requested, planned, observed, error,
                                 planned - requested if valid and requested is not None else None,
                                 json.dumps(arrival)))
                if not valid:
                    raise RuntimeError(f'Pico arrival is invalid: {arrival}')
                state = checked_state(client, reference)
                if state['t_ms'] < previous['t_ms']:
                    raise RuntimeError('Pico reset during benchmark')
                previous = state
                errors.append(error)
    result = summary(errors)
    writer.writerow(('summary', powered, '', '', '', '', '', '', '', '', '', json.dumps(result)))
    print(json.dumps(result))
    return 2 if result['over_2000_us'] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='auto')
    parser.add_argument('--output-dir', type=Path)
    power = parser.add_mutually_exclusive_group(required=True)
    power.add_argument('--motor-power-off', action='store_true')
    power.add_argument('--motor-power-on', action='store_true',
                       help='Confirm the table is clear and authorize homing and powered motion')
    args = parser.parse_args()
    client, settings = open_gantry(args.port)
    with closing(client):
        config, workspace, home = preflight(client, settings, 'move_arrival_result')
        columns = ('kind', 'powered', 'requested_duration_ms', 'repetition', 'move', 'id',
                   'requested_us', 'planned_us', 'observed_us', 'error_us', 'plan_minus_request_us', 'details')
        options = {'directory': args.output_dir} if args.output_dir else {}
        with open_csv('k5_arrival', columns, **options) as writer:
            writer.writerow(('config', args.motor_power_on, '', '', '', '', '', '', '', '', '', json.dumps(config)))
            try:
                return run(client, settings, workspace, home, args.motor_power_on, writer)
            except (Exception, KeyboardInterrupt) as error:
                writer.writerow(('invalid', args.motor_power_on, '', '', '', '', '', '', '', '', '', str(error)))
                client.stop()
                raise


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as error:
        sys.exit(f'K5 benchmark failed: {error}')

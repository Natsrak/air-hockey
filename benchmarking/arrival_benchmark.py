"""K5: Pico arrival timing along the square route, automatic and scheduled (1,500 ms) moves.

"Observed" arrival is when both motors' emitted step counts reached their
target and stayed there. There are no encoders, so this checks that the Pico
keeps the schedule it planned; physical endpoint error is K4. Use the powered
run for the report.

Pass (all must hold):
  * |observed - planned| <= 2 ms for every move, both phases (the original K5 rule);
  * |planned - requested| <= 2 ms for every scheduled move (added 12/6);
  * zero step-timing faults and every move measured.
"""
import argparse
from contextlib import closing
import csv
import json
from pathlib import Path
import sys
import time

from benchmark_io import (add_run_arguments, finish_run, nearest_rank, open_csv, open_run, pyplot, save_figure,
                          write_meta)
from gantry_bench import (ROUTE, checked_state, collect_move, fault_count, homing, movement, open_gantry,
                          preflight, square)

LIMIT_US = 2000
SCHEDULED_MS = 1500
REPETITIONS = 3
PHASES = (('automatic', 0), ('scheduled', SCHEDULED_MS))
COLUMNS = ('kind', 'powered', 'requested_duration_ms', 'repetition', 'move', 'id',
           'requested_us', 'planned_us', 'observed_us', 'error_us', 'plan_minus_request_us', 'details')


def phase_summary(errors, plan_minus_request=()):
    """Statistics for one phase. errors are observed - planned, in microseconds."""
    absolute = sorted(map(abs, errors))
    result = dict(count=len(errors), p95_absolute_us=nearest_rank(absolute, .95),
                  worst_early_us=min([0] + list(errors)), worst_late_us=max([0] + list(errors)),
                  over_2000_us=sum(value > LIMIT_US for value in absolute))
    if plan_minus_request:
        request = sorted(map(abs, plan_minus_request))
        result.update(max_abs_plan_minus_request_us=request[-1],
                      plan_request_over_2000_us=sum(value > LIMIT_US for value in request))
    return result


def summary(errors, step_timing_faults=0, by_phase=None):
    """Pooled K5 summary. step_timing_faults is the Pico's fault-counter increase during the run."""
    result = phase_summary(errors)
    result['step_timing_faults'] = step_timing_faults
    if by_phase is not None:
        result['phases'] = by_phase
    return result


def verdict(result, complete):
    phases = result.get('phases', {})
    request_late = sum(phase.get('plan_request_over_2000_us', 0) for phase in phases.values())
    passed = (complete and result['count'] > 0 and result['over_2000_us'] == 0 and request_late == 0
              and result['step_timing_faults'] == 0)
    return 'pass' if passed else ('fail' if complete else 'invalid')


def headline(result):
    parts = []
    for name, phase in sorted(result.get('phases', {}).items()):
        if phase['count']:
            text = '{} p95 {:.3f} ms, {:+.3f}/{:+.3f} ms'.format(
                name, phase['p95_absolute_us'] / 1000, phase['worst_early_us'] / 1000,
                phase['worst_late_us'] / 1000)
            if 'max_abs_plan_minus_request_us' in phase:
                text += ', |plan-request| max {:.3f} ms'.format(phase['max_abs_plan_minus_request_us'] / 1000)
            parts.append(text)
    parts.append('{} faults'.format(result['step_timing_faults']))
    return '; '.join(parts)


class Run:
    def __init__(self, client, settings, workspace, home, powered, writer):
        self.client, self.settings, self.workspace, self.home = client, settings, workspace, home
        self.powered, self.writer = powered, writer
        self.rows = {name: [] for name, _ in PHASES}
        self.requests = {name: [] for name, _ in PHASES}
        self.faults_start = None
        self.faulted_arrivals = 0
        self.complete = False

    def result(self, faults_now=None):
        by_phase = {name: phase_summary(self.rows[name], self.requests[name]) for name, _ in PHASES}
        errors = [value for name, _ in PHASES for value in self.rows[name]]
        faults = self.faulted_arrivals
        if self.faults_start is not None and faults_now is not None:
            faults = max(faults, faults_now - self.faults_start)
        return summary(errors, faults, by_phase)

    def collect(self):
        timeout = self.settings['park_timeout_s']
        origin = (self.workspace['xmin'] + 20, self.workspace['ymin'] + 20)
        points = square(origin, self.workspace)
        reference = 'switch_homing' if self.powered else 'manual_set_pos'
        if self.powered:
            homing.home(self.client, self.workspace, self.home)
            movement.move(self.client, tuple(mm / 1000 for mm in origin), self.workspace, timeout)
        else:
            movement.query(self.client, 'SET_POS', 'ACCEPTED', x_mm=origin[0], y_mm=origin[1])
            time.sleep(.02)
        previous = checked_state(self.client, reference)
        self.faults_start = fault_count(previous)
        if any(abs(previous[axis + '_mm'] - value) > .1 for axis, value in zip('xy', origin)):
            raise RuntimeError('Benchmark origin was not reached: {}'.format(previous))
        for name, duration in PHASES:
            print(json.dumps(dict(event='benchmark_phase', phase=name)), flush=True)
            for repetition in range(1, REPETITIONS + 1):
                for start, end in zip(ROUTE, ROUTE[1:]):
                    _, arrival = collect_move(self.client, points[end], timeout, duration, arrival=True)
                    planned, observed = (arrival.get(k) for k in ('planned_arrival_us', 'observed_arrival_us'))
                    requested = arrival.get('requested_arrival_us')
                    if arrival.get('outcome') == 'faulted':
                        self.faulted_arrivals += 1
                    valid = (arrival.get('outcome') == 'measured' and not arrival.get('faults')
                             and type(planned) is int and type(observed) is int
                             and (not duration or type(requested) is int))
                    error = observed - planned if valid else None
                    request_error = planned - requested if valid and requested is not None else None
                    self.writer.writerow(('move', self.powered, duration, repetition, start + end, arrival['id'],
                                          requested, planned, observed, error, request_error,
                                          json.dumps(arrival)))
                    if not valid:
                        raise RuntimeError('Pico arrival is invalid: {}'.format(arrival))
                    state = checked_state(self.client, reference)
                    if state['t_ms'] < previous['t_ms']:
                        raise RuntimeError('Pico reset during benchmark')
                    previous = state
                    self.rows[name].append(error)
                    if request_error is not None:
                        self.requests[name].append(request_error)
        self.complete = True
        return fault_count(previous)


def read_moves(path):
    with Path(path).open(newline='') as stream:
        return [row for row in csv.DictReader(stream) if row['kind'] == 'move' and row['error_us']]


def plot(directory):
    """Observed - planned arrival per move, with the +/-2 ms band."""
    plt = pyplot()
    paths = sorted(Path(directory).glob('k5_arrival*.csv'))
    if plt is None or not paths:
        return None
    rows = read_moves(paths[-1])
    figure, axis = plt.subplots(figsize=(7, 3.5))
    for name, duration in PHASES:
        values = [(index, int(row['error_us']) / 1000) for index, row in enumerate(rows)
                  if int(row['requested_duration_ms']) == duration]
        if values:
            axis.plot(*zip(*values), 'o', markersize=3,
                      label='{} ({})'.format(name, 'fastest time' if not duration else '{} ms'.format(duration)))
    for limit in (-LIMIT_US / 1000, LIMIT_US / 1000):
        axis.axhline(limit, color='k', linestyle='--', linewidth=1)
    axis.set_xlabel('Move number')
    axis.set_ylabel('Observed - planned arrival (ms)')
    axis.set_title('K5 arrival timing (emitted steps on the Pico clock)')
    axis.legend(loc='best', fontsize=8)
    path = Path(directory) / 'k5_arrival_error.png'
    save_figure(figure, path)
    plt.close(figure)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', default='auto')
    power = parser.add_mutually_exclusive_group(required=True)
    power.add_argument('--motor-power-off', action='store_true')
    power.add_argument('--motor-power-on', action='store_true',
                       help='Confirm the table is clear and authorize homing and powered motion')
    add_run_arguments(parser)
    args = parser.parse_args()
    directory = open_run(args, 'k5', motor_power='on' if args.motor_power_on else 'off')
    client, settings = open_gantry(args.port)
    with closing(client):
        config, workspace, home = preflight(client, settings, 'move_arrival_result')
        write_meta(directory, pico_config=config, workspace=workspace)
        with open_csv('k5_arrival', COLUMNS, directory) as writer:
            writer.writerow(('config', args.motor_power_on, '', '', '', '', '', '', '', '', '', json.dumps(config)))
            run = Run(client, settings, workspace, home, args.motor_power_on, writer)
            faults_now = None
            try:
                faults_now = run.collect()
            except (Exception, KeyboardInterrupt) as error:
                writer.writerow(('invalid', args.motor_power_on, '', '', '', '', '', '', '', '', '', str(error)))
                client.stop()
                try:
                    faults_now = fault_count(movement.query(client, 'STATE', 'state'))
                except Exception:
                    pass
                result = run.result(faults_now)
                finish_run(directory, dict(result, error=str(error)), 'invalid', headline(result))
                raise
            result = run.result(faults_now)
            writer.writerow(('summary', args.motor_power_on, '', '', '', '', '', '', '', '', '', json.dumps(result)))
    status = verdict(result, run.complete)
    finish_run(directory, result, status, headline(result))
    plot(directory)
    return 0 if status == 'pass' else 2


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as error:
        sys.exit('K5 benchmark failed: {}'.format(error))

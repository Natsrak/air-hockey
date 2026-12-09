"""K5: Pico arrival timing along the square route, automatic and scheduled (1,500 ms) moves.

"Observed" arrival is when both motors' emitted step counts reached their
target and stayed there. There are no encoders, so this checks that the Pico
keeps the schedule it planned; physical endpoint error is K4. Use the powered
run for the report.

Pass (official from Dec 7, all must hold):
  * |observed - predicted last step| <= 2 ms for every move, both phases. k5_replay.py
    replays the firmware's step generator to predict when the last step is due. A
    rest-to-rest cubic finishes its last fraction of a step a few ms before the
    trajectory's end, so observed - planned is early by a geometric amount, not a
    timing fault;
  * |planned - requested| <= 2 ms for every scheduled move (added 12/6);
  * zero step-timing faults and every move measured.
The original rule, |observed - planned| <= 2 ms, is reported beside it as `literal`.
Rescore an existing run with --rescore RUN.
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
from k5_replay import predict_last_step

LIMIT_US = 2000
SCHEDULED_MS = 1500
REPETITIONS = 3
PHASES = (('automatic', 0), ('scheduled', SCHEDULED_MS))
COLUMNS = ('kind', 'powered', 'requested_duration_ms', 'repetition', 'move', 'id',
           'requested_us', 'planned_us', 'observed_us', 'error_us', 'plan_minus_request_us', 'details')
REPLAY_COLUMNS = ('phase', 'requested_duration_ms', 'repetition', 'move', 'id', 'start_x_mm', 'start_y_mm',
                  'end_x_mm', 'end_y_mm', 'rx_us', 'planned_us', 'predicted_last_step_us', 'observed_us',
                  'replay_error_us', 'literal_error_us')
PASS_RULE = '|observed - predicted last step| <= 2 ms (firmware replay)'
LITERAL_RULE = '|observed - planned| <= 2 ms'


def error_stats(errors):
    """count, p95 |error|, worst early/late and count over 2 ms, all in microseconds."""
    absolute = sorted(map(abs, errors))
    return dict(count=len(errors), p95_absolute_us=nearest_rank(absolute, .95),
                worst_early_us=min([0] + list(errors)), worst_late_us=max([0] + list(errors)),
                over_2000_us=sum(value > LIMIT_US for value in absolute))


def phase_summary(errors, plan_minus_request=(), replay_errors=None):
    """Statistics for one phase. errors are observed - planned (literal), in microseconds;
    replay_errors are observed - predicted last step, None where the replay found no step."""
    result = error_stats(errors)
    if replay_errors is not None:  # add the official replay statistics
        result['replay'] = replay_stats(replay_errors)
    if plan_minus_request:  # scheduled moves: how far the plan strayed from the request
        request = sorted(map(abs, plan_minus_request))
        result.update(max_abs_plan_minus_request_us=request[-1],
                      plan_request_over_2000_us=sum(value > LIMIT_US for value in request))
    return result


def replay_stats(replay_errors):
    """Error statistics over replayed moves, plus how many the replay could not predict."""
    found = [value for value in replay_errors if value is not None]
    result = error_stats(found)
    result['missing'] = len(replay_errors) - len(found)
    return result


def summary(errors, step_timing_faults=0, by_phase=None, replay_errors=None):
    """Pooled K5 summary. step_timing_faults is the Pico's fault-counter increase during the run.
    Top-level count/p95/worst/over_2000 keys are the literal observed - planned statistics."""
    result = phase_summary(errors, (), replay_errors)
    result['step_timing_faults'] = step_timing_faults
    result['pass_rule'] = PASS_RULE
    if by_phase is not None:  # include per-phase breakdown
        result['phases'] = by_phase
    return result


def rule_statuses(result, complete):
    """Status under the official replay rule and under the original literal rule."""
    phases = result.get('phases', {})
    request_late = sum(phase.get('plan_request_over_2000_us', 0) for phase in phases.values())
    common = complete and result['count'] > 0 and request_late == 0 and result['step_timing_faults'] == 0
    replay = result.get('replay')
    replay_ok = (replay is not None and replay['missing'] == 0 and replay['count'] == result['count']
                 and replay['over_2000_us'] == 0)
    statuses = {}
    # Both rules share the completeness, request and fault conditions.
    for rule, timing_ok in (('replay', replay_ok), ('literal', result['over_2000_us'] == 0)):
        statuses[rule] = 'pass' if common and timing_ok else ('fail' if complete else 'invalid')
    return statuses


def verdict(result, complete):
    """The official K5 status: the replay rule."""
    return rule_statuses(result, complete)['replay']


def headline(result):
    """One-line K5 result summary for the run record."""
    parts = []
    replay = result.get('replay')
    if replay is not None and replay['count']:  # official replay numbers first
        parts.append('replay |obs-pred| p95 {:.3f} ms, {:+.3f}/{:+.3f} ms, {} over 2 ms{}'.format(
            replay['p95_absolute_us'] / 1000, replay['worst_early_us'] / 1000, replay['worst_late_us'] / 1000,
            replay['over_2000_us'], ', {} not replayed'.format(replay['missing']) if replay['missing'] else ''))
    # Then literal timing for each phase that measured moves.
    for name, phase in sorted(result.get('phases', {}).items()):
        if phase['count']:
            text = '{} literal p95 {:.3f} ms, {:+.3f}/{:+.3f} ms'.format(
                name, phase['p95_absolute_us'] / 1000, phase['worst_early_us'] / 1000,
                phase['worst_late_us'] / 1000)
            if 'max_abs_plan_minus_request_us' in phase:  # scheduled phase only
                text += ', |plan-request| max {:.3f} ms'.format(phase['max_abs_plan_minus_request_us'] / 1000)
            parts.append(text)
    parts.append('{} faults'.format(result['step_timing_faults']))
    return '; '.join(parts)


def replay_moves(moves):
    """Add predicted_last_step_us and replay_error_us to each move dict (in place)."""
    for move in moves:  # replay each MOVE's step schedule
        predicted = predict_last_step(move['start_mm'], move['end_mm'], move['rx_us'], move['planned_us'],
                                      move['requested_duration_ms'])
        move['predicted_last_step_us'] = predicted
        move['replay_error_us'] = None if predicted is None else move['observed_us'] - predicted
    return moves


def score(moves, step_timing_faults):
    """Summary from replayed move dicts (see replay_moves)."""
    by_phase = {}
    for name, _ in PHASES:  # automatic and scheduled summarized separately
        rows = [move for move in moves if move['phase'] == name]
        by_phase[name] = phase_summary([m['literal_error_us'] for m in rows],
                                       [m['plan_minus_request_us'] for m in rows
                                        if m['plan_minus_request_us'] is not None],
                                       [m['replay_error_us'] for m in rows])
    return summary([m['literal_error_us'] for m in moves], step_timing_faults, by_phase,
                   [m['replay_error_us'] for m in moves])


def write_replay(directory, moves):
    """Write per-move replay predictions and errors to k5_replay.csv."""
    with (Path(directory) / 'k5_replay.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(REPLAY_COLUMNS)
        for m in moves:  # one row per MOVE
            writer.writerow((m['phase'], m['requested_duration_ms'], m['repetition'], m['move'], m['id'],
                             m['start_mm'][0], m['start_mm'][1], m['end_mm'][0], m['end_mm'][1], m['rx_us'],
                             m['planned_us'], m['predicted_last_step_us'], m['observed_us'], m['replay_error_us'],
                             m['literal_error_us']))


def finish(directory, result, complete, notes=None):
    """Record both rule statuses, write the verdict and plot."""
    statuses = rule_statuses(result, complete)
    result = dict(result, rule_statuses=statuses, literal_rule=LITERAL_RULE)
    finish_run(directory, result, statuses['replay'],
               headline(result) + '; replay rule {}, literal rule {}'.format(statuses['replay'],
                                                                             statuses['literal']),
               notes=notes)
    plot(directory)
    return statuses['replay']


class Run:
    """One K5 collection: drives both phases and keeps every measured move."""
    def __init__(self, client, settings, workspace, home, powered, writer):
        """Hold the gantry connection, settings and CSV writer for the run."""
        self.client, self.settings, self.workspace, self.home = client, settings, workspace, home
        self.powered, self.writer = powered, writer
        self.moves = []
        self.faults_start = None
        self.faulted_arrivals = 0
        self.complete = False

    def result(self, faults_now=None):
        """Replays every measured move (after collection, so it never delays a move)."""
        faults = self.faulted_arrivals
        if self.faults_start is not None and faults_now is not None:  # use the counter delta if larger
            faults = max(faults, faults_now - self.faults_start)
        return score(replay_moves(self.moves), faults)

    def collect(self):
        """Run both phases over the route; return the final fault counter."""
        timeout = self.settings['park_timeout_s']
        origin = (self.workspace['xmin'] + 20, self.workspace['ymin'] + 20)
        points = square(origin, self.workspace)
        reference = 'switch_homing' if self.powered else 'manual_set_pos'
        # Powered: home and park at the origin. Unpowered: declare it with SET_POS.
        if self.powered:
            homing.home(self.client, self.workspace, self.home)
            movement.move(self.client, tuple(mm / 1000 for mm in origin), self.workspace, timeout)
        else:
            movement.query(self.client, 'SET_POS', 'ACCEPTED', x_mm=origin[0], y_mm=origin[1])
            time.sleep(.02)
        previous = checked_state(self.client, reference)
        self.faults_start = fault_count(previous)
        if any(abs(previous[axis + '_mm'] - value) > .1 for axis, value in zip('xy', origin)):  # not at origin
            raise RuntimeError('Benchmark origin was not reached: {}'.format(previous))
        # Each phase repeats the route REPETITIONS times, one MOVE per leg.
        for name, duration in PHASES:
            print(json.dumps(dict(event='benchmark_phase', phase=name)), flush=True)
            for repetition in range(1, REPETITIONS + 1):  # laps of the route
                for start, end in zip(ROUTE, ROUTE[1:]):  # legs of one lap
                    _, arrival = collect_move(self.client, points[end], timeout, duration, arrival=True)
                    planned, observed = (arrival.get(k) for k in ('planned_arrival_us', 'observed_arrival_us'))
                    requested = arrival.get('requested_arrival_us')
                    if arrival.get('outcome') == 'faulted':  # step-timing fault during this move
                        self.faulted_arrivals += 1
                    valid = (arrival.get('outcome') == 'measured' and not arrival.get('faults')
                             and type(planned) is int and type(observed) is int
                             and (not duration or type(requested) is int))
                    error = observed - planned if valid else None
                    request_error = planned - requested if valid and requested is not None else None
                    self.writer.writerow(('move', self.powered, duration, repetition, start + end, arrival['id'],
                                          requested, planned, observed, error, request_error,
                                          json.dumps(arrival)))
                    if not valid:  # row saved for diagnosis, then abort
                        raise RuntimeError('Pico arrival is invalid: {}'.format(arrival))
                    state = checked_state(self.client, reference)
                    if state['t_ms'] < previous['t_ms']:  # Pico clock went backwards
                        raise RuntimeError('Pico reset during benchmark')
                    previous = state
                    self.moves.append(dict(phase=name, requested_duration_ms=duration, repetition=repetition,
                                           move=start + end, id=arrival['id'], start_mm=points[start],
                                           end_mm=points[end], rx_us=arrival['rx_us'], planned_us=planned,
                                           observed_us=observed, literal_error_us=error,
                                           plan_minus_request_us=request_error))
        self.complete = True
        return fault_count(previous)


def plot(directory):
    """Official replay error (top) and literal observed - planned (bottom) per move, +/-2 ms band."""
    plt = pyplot()
    path = Path(directory) / 'k5_replay.csv'
    if plt is None or not path.is_file():  # no matplotlib or no data
        return None
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    figure, axes = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True)
    # One panel per rule; each phase is its own series.
    for axis, column, label in ((axes[0], 'replay_error_us', 'Observed - predicted last step (ms)'),
                                (axes[1], 'literal_error_us', 'Observed - planned (ms)')):
        for name, duration in PHASES:  # one series per phase
            values =[(index, int(row[column]) / 1000) for index, row in enumerate(rows)
                      if row['phase'] == name and row[column] != '']
            if values:  # skip phases with no measured moves
                axis.plot(*zip(*values), 'o', markersize=3, label='{} ({})'.format(
                    name, 'fastest time' if not duration else '{} ms'.format(duration)))
        for limit in (-LIMIT_US / 1000, LIMIT_US / 1000):  # +/-2 ms pass band
            axis.axhline(limit, color='k', linestyle='--', linewidth=1)
        axis.set_ylabel(label, fontsize=8)
        axis.legend(loc='best', fontsize=7)
    axes[0].set_title('K5 arrival timing on the Pico clock (official: firmware replay, top)')
    axes[1].set_xlabel('Move number')
    output = Path(directory) / 'k5_arrival_error.png'
    save_figure(figure, output)
    plt.close(figure)
    return output


def rescore(directory, notes=None):
    """Rescore a finished run from its k5_arrival.csv with the firmware replay."""
    directory = Path(directory)
    with (directory / 'k5_arrival.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    config = next(json.loads(row['details']) for row in rows if row['kind'] == 'config')
    old = [json.loads(row['details']) for row in rows if row['kind'] == 'summary']
    workspace = dict(xmin=config['x_min'], xmax=config['x_max'], ymin=config['y_min'], ymax=config['y_max'])
    points = square((workspace['xmin'] + 20, workspace['ymin'] + 20), workspace)
    names = dict((duration, name) for name, duration in PHASES)
    moves = []
    # Rebuild move dicts from the measured move rows.
    for row in rows:
        if row['kind'] != 'move' or not row['error_us']:  # config/summary rows or invalid moves
            continue
        details = json.loads(row['details'])
        duration = int(row['requested_duration_ms'])
        moves.append(dict(phase=names[duration], requested_duration_ms=duration, repetition=int(row['repetition']),
                          move=row['move'], id=int(row['id']), start_mm=points[row['move'][0]],
                          end_mm=points[row['move'][1]], rx_us=details['rx_us'], planned_us=int(row['planned_us']),
                          observed_us=int(row['observed_us']), literal_error_us=int(row['error_us']),
                          plan_minus_request_us=int(row['plan_minus_request_us'])
                          if row['plan_minus_request_us'] else None))
    expected = len(PHASES) * REPETITIONS * (len(ROUTE) - 1)
    complete = bool(old) and not any(row['kind'] == 'invalid' for row in rows) and len(moves) == expected
    faults = old[-1]['step_timing_faults'] if old else 0
    replay_moves(moves)
    write_replay(directory, moves)
    result = score(moves, faults)
    return finish(directory, result, complete, notes), result


def main():
    """Run K5 (or rescore a run): collect both phases, replay, grade and plot."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', default='auto')
    parser.add_argument('--rescore', type=Path, metavar='RUN',
                        help='Rescore a finished run folder with the firmware replay (--notes goes to the manifest); '
                             'moves nothing')
    power = parser.add_mutually_exclusive_group()
    power.add_argument('--motor-power-off', action='store_true')
    power.add_argument('--motor-power-on', action='store_true',
                       help='Confirm the table is clear and authorize homing and powered motion')
    add_run_arguments(parser)
    args = parser.parse_args()
    if args.rescore:  # re-analyze only; moves nothing
        status, _ = rescore(args.rescore, args.notes or None)
        return 0 if status == 'pass' else 2
    if not (args.motor_power_off or args.motor_power_on):  # power state must be stated
        parser.error('one of --motor-power-off / --motor-power-on is required')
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
                # Stop the gantry and save what was measured as an invalid run.
                writer.writerow(('invalid', args.motor_power_on, '', '', '', '', '', '', '', '', '', str(error)))
                client.stop()
                try:
                    faults_now = fault_count(movement.query(client, 'STATE', 'state'))
                except Exception:
                    pass
                result = run.result(faults_now)
                write_replay(directory, run.moves)
                finish_run(directory, dict(result, error=str(error)), 'invalid', headline(result))
                raise
            result = run.result(faults_now)
            writer.writerow(('summary', args.motor_power_on, '', '', '', '', '', '', '', '', '', json.dumps(result)))
    write_replay(directory, run.moves)
    status = finish(directory, result, run.complete)
    return 0 if status == 'pass' else 2


if __name__ == '__main__':  # run as a script; exit 130 on Ctrl-C
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as error:
        sys.exit('K5 benchmark failed: {}'.format(error))

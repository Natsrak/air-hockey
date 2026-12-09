"""K3 (Pico side): MOVE accept/reject decision latency, with gantry motor power off.

decision_elapsed_us runs from receipt of the complete JSON line to the moment an
accepted trajectory is handed to core 1, or a rejection is chosen. Batches of
100 cover the planner's different paths:

  rest         short (+/-15 mm) fastest-time moves from rest
  long         workspace-spanning fastest-time moves from rest
  replacement  a new MOVE replacing an active 500 ms move
  rejection    out_of_bounds targets (the original rejection batch)
  too_fast     scheduled moves needing more than the motor speed limit
  too_hard     scheduled moves within speed but over the acceleration limit

Pass (Patrick, Dec 7 evening): every batch's p99 decision time <= 3,000 us, so at most one
slow decision in each batch of 100 (the same call as K2 and K3a). The original rule, no
decision over 3,000 us in any batch, is reported beside it as `strict`.

Rescore a finished run from its CSV (rewrites summary.json, the manifest line and the plot):

    python3 move_decision_benchmark.py --rescore RUN --notes '...'
"""
import argparse
from contextlib import closing
import csv
import json
from pathlib import Path
import sys
import time

if __package__:  # imported as benchmarking.*, else run as a script
    from .benchmark_io import (REFACTOR, add_run_arguments, finish_run, nearest_rank, open_csv, open_run, pyplot,
                               read_meta, save_figure, write_meta)
else:
    from benchmark_io import (REFACTOR, add_run_arguments, finish_run, nearest_rank, open_csv, open_run, pyplot,
                              read_meta, save_figure, write_meta)

sys.path.insert(0, str(REFACTOR / 'refactor-movement'))
import movement
from transport import CommandRejected, send


LIMIT_US = 3000
PASS_RULE = "every batch's p99 decision time <= 3 ms"
STRICT_RULE = 'no decision over 3 ms in any batch'
REHOME = ('K3 left a temporary SET_POS reference on the Pico. '
          'Home the gantry (switch homing) before powered play.')
COMMANDS_PER_BATCH = 100
COLUMNS = ('batch', 'kind', 'command_id', 'status', 'reason', 'decision_elapsed_us', 'details')
BATCHES = ('rest', 'long', 'replacement', 'rejection', 'too_fast', 'too_hard')
LABELS = dict(rest='Rest', long='Long', replacement='Replace', rejection='Out of bounds',
              too_fast='Too fast', too_hard='Too hard')


def rejection_moves(x, config, workspace):
    """Scheduled x-only moves from rest at (x, y) that the planner must reject.

    A rest-to-rest cubic over distance d in time T peaks at 1.5 d/T speed and
    6 d/T^2 acceleration. Speed is checked before acceleration.
    Returns {batch: (target_x, t_ms)}.
    """
    vmax = config['v_mm_ms'] * 1000  # mm/s
    amax = min(config['a_mm_ms2'], config['ax_mm_ms2']) * 1e6  # mm/s^2, x-only move
    room = workspace['xmax'] - 10 - x
    fast_t = .1
    fast_d = min(room, 1.4 * vmax * fast_t)
    hard_t = .15
    hard_d = .4 * vmax * hard_t  # peak speed 0.6 vmax
    effective = hard_t - .005  # the Pico subtracts its 1-3 ms handoff from t_ms
    # Each batch must clearly exceed its limit (speed by 20%, acceleration by 50%).
    if 1.5 * fast_d / (fast_t - .005) < 1.2 * vmax or hard_d > room:
        raise RuntimeError('Workspace too small for the too_fast/too_hard batches: {}'.format(workspace))
    if 6 * hard_d / effective ** 2 < 1.5 * amax:
        raise RuntimeError('Acceleration limit {} mm/s^2 too high for the too_hard batch'.format(amax))
    return dict(too_fast=(x + fast_d, fast_t * 1000), too_hard=(x + hard_d, hard_t * 1000))


def batch_summary(samples):
    """Median, p95, p99, max and count over 3 ms of one batch's decision times (us)."""
    samples = sorted(samples)
    return dict(count=len(samples), median_us=nearest_rank(samples, .5), p95_us=nearest_rank(samples, .95),
                p99_us=nearest_rank(samples, .99), maximum_us=samples[-1],
                over_3000_us=sum(value > LIMIT_US for value in samples))


def verdicts(summaries):
    """p99 (the pass rule) and the original strict rule, over every batch."""
    def status(ok):
        """Grade one rule; invalid when no batch was measured."""
        return 'invalid' if not summaries else 'pass' if ok else 'fail'
    batches = summaries.values()
    return dict(p99=dict(rule=PASS_RULE, status=status(all(s['p99_us'] <= LIMIT_US for s in batches))),
                strict=dict(rule=STRICT_RULE, status=status(all(s['over_3000_us'] == 0 for s in batches))))


def result(summaries):
    """(summary.json fields, status) for a set of batch summaries."""
    rules = verdicts(summaries)
    return (dict(batches=summaries, limit_us=LIMIT_US, pass_rule=PASS_RULE, verdicts=rules,
                 strict_rule=STRICT_RULE, strict_status=rules['strict']['status']), rules['p99']['status'])


def rescore(directory, notes=None):
    """Recompute the batch summaries and verdicts from RUN/move_decision.csv."""
    directory = Path(directory)
    samples = {}
    with (directory / 'move_decision.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):  # group decision times by batch
            if row['kind'] == 'move' and row['decision_elapsed_us']:  # timed MOVE rows only
                samples.setdefault(row['batch'], []).append(int(float(row['decision_elapsed_us'])))
    summaries = {batch: batch_summary(samples[batch]) for batch in BATCHES if batch in samples}
    fields, status = result(summaries)
    finish_run(directory, fields, status, headline(summaries, fields['verdicts']), notes=notes)
    plot(directory)
    return status


class Benchmark:
    """Sends the K3 MOVE batches to an unpowered Pico and records decision times."""
    def __init__(self, client, writer, workspace, config=None):
        """Hold the Pico connection, CSV writer, workspace and CONFIG."""
        self.client = client
        self.writer = writer
        self.workspace = workspace
        self.config = config or {}
        self.uptime = None
        self.summaries = {}

    def state(self, require_reference=True):
        """Query STATE and fail on a reset, fault, limit trip or lost SET_POS reference."""
        state = movement.query(self.client, 'STATE', 'state')
        uptime = state.get('t_ms')
        if type(uptime) is not int or (self.uptime is not None and uptime < self.uptime):  # Pico rebooted
            raise RuntimeError(f'Pico uptime invalid or reset: {state}')
        self.uptime = uptime
        # Faults, limit trips, homing or recovery invalidate the run.
        if (state.get('faults') or state.get('limits') or state.get('recovery_failed')
                or state.get('homing') is not False or self.client.limit_recovery_seen
                or self.client.safety_recovery_active):
            raise RuntimeError(f'Pico fault or limit recovery: {state}')
        # The SET_POS reference must still be in force.
        if require_reference and (state.get('homed') is not True
                                  or state.get('position_source') != 'manual_set_pos'):
            raise RuntimeError(f'Pico lost its benchmark reference: {state}')
        return state

    def wait_idle(self, timeout, require_reference=True):
        """Poll STATE until the Pico has no active move; return that state."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:  # poll every 10 ms
            state = self.state(require_reference=require_reference)
            if state.get('moving') is False and 'move_id' not in state:  # idle
                return state
            time.sleep(.01)
        raise TimeoutError('Pico did not become idle')

    def move(self, batch, x, y, duration_ms=0, rejection=None, kind='move'):
        """Send one MOVE, log its decision time, and check it was accepted or rejected as expected."""
        ident = self.client.next_id
        self.client.next_id += 1
        packet = dict(id=ident, cmd='MOVE', x_mm=x, y_mm=y, t_ms=duration_ms)
        send(self.client.ser, packet)
        try:
            reply = self.client.wait_for_status(ident, 'ACCEPTED', self.client.query_timeout)
        except CommandRejected as error:
            reply = error.response
        elapsed = reply.get('decision_elapsed_us')
        self.writer.writerow((batch, kind, ident, reply.get('status'), reply.get('reason'),
                              elapsed, json.dumps(packet)))
        if type(elapsed) is not int or elapsed < 0:  # firmware lacks decision timing
            raise RuntimeError(f'Missing or invalid Pico decision timing: {reply}')
        # Expect ACCEPTED, or an ERROR with one of the expected reasons.
        if rejection is None:
            expected = reply.get('status') == 'ACCEPTED'
        else:
            expected = reply.get('status') == 'ERROR' and reply.get('reason') in rejection
        if not expected:  # planner took the wrong path
            raise RuntimeError(f'Unexpected result for {batch} command {ident}: {reply}')
        return ident, elapsed

    def run(self, settings):
        """SET_POS at the workspace center, then run every batch; True if none exceeded 3 ms."""
        start = self.state(require_reference=False)
        if start.get('moving') is not False or 'move_id' in start:  # must start idle
            raise RuntimeError(f'Pico must be idle before setting the reference: {start}')
        x = (self.workspace['xmin'] + self.workspace['xmax']) / 2
        y = (self.workspace['ymin'] + self.workspace['ymax']) / 2
        dx = min(15., (self.workspace['xmax'] - self.workspace['xmin']) / 8)
        movement.query(self.client, 'SET_POS', 'ACCEPTED', x_mm=x, y_mm=y)
        timeout = settings['park_timeout_s']
        reference = self.wait_idle(timeout)
        if abs(reference['x_mm'] - x) > .1 or abs(reference['y_mm'] - y) > .1:  # SET_POS not applied
            raise RuntimeError(f'Pico reference differs from SET_POS: {reference}')
        movement.query(self.client, 'STREAM', 'ACCEPTED', hz=settings['stream_hz'])
        rejections = rejection_moves(x, self.config, self.workspace)
        far = (self.workspace['xmin'] + 30, self.workspace['xmax'] - 30)
        passed = True
        # Run each batch from an idle gantry, logging state before and after.
        for batch in BATCHES:
            before = self.wait_idle(timeout)
            self.writer.writerow((batch, 'state_before', '', '', '', '', json.dumps(before)))
            print(json.dumps(dict(event='benchmark_phase', phase=batch)), flush=True)
            samples = []
            if batch == 'replacement':  # start a 500 ms move for the first MOVE to replace
                previous, _ = self.move(batch, x + dx, y, duration_ms=500, kind='seed')
            # Alternate targets either side of center, 100 commands per batch.
            for index in range(COMMANDS_PER_BATCH):
                goal = x + dx if index % 2 == 0 else x - dx
                # Pick the MOVE that exercises this batch's planner path.
                if batch in ('rest', 'long'):
                    target = goal if batch == 'rest' else far[index % 2 == 0]
                    ident, elapsed = self.move(batch, target, y)
                    self.client.wait_for_status(ident, 'DONE', timeout)
                    self.wait_idle(timeout)
                elif batch == 'replacement':
                    time.sleep(.02)
                    active = self.state()
                    if active.get('moving') is not True or active.get('move_id') != previous:  # nothing to replace
                        raise RuntimeError(f'Expected active MOVE {previous}: {active}')
                    previous, elapsed = self.move(batch, 2*x - goal, y, duration_ms=500)
                elif batch == 'rejection':
                    _, elapsed = self.move(batch, self.workspace['xmax'] + 10, y,
                                           duration_ms=2000, rejection=('out_of_bounds',))
                else:
                    target, duration = rejections[batch]
                    _, elapsed = self.move(batch, target, y, duration_ms=duration, rejection=(batch,))
                samples.append(elapsed)
            if batch == 'long':  # long moves end away from center
                # Return to the center so the later batches start where they expect.
                ident, _ = self.move('long', x, y, kind='return')
                self.client.wait_for_status(ident, 'DONE', timeout)
            after = self.wait_idle(timeout)
            self.writer.writerow((batch, 'state_after', '', '', '', '', json.dumps(after)))
            summary = batch_summary(samples)
            self.summaries[batch] = summary
            self.writer.writerow((batch, 'summary', '', '', '', '', json.dumps(summary)))
            print('{} {}'.format(batch, json.dumps(summary)), flush=True)
            passed = passed and summary['over_3000_us'] == 0
        return passed


def headline(summaries, rules=None):
    """One-line K3 result summary for the run record."""
    worst = max((s['maximum_us'] for s in summaries.values()), default=None)
    parts = ['{} med {:.0f} p95 {:.0f} max {:.0f} us'.format(LABELS[b], s['median_us'], s['p95_us'], s['maximum_us'])
             for b, s in summaries.items()]
    text = 'worst {} us; '.format(worst)
    if summaries and all('p99_us' in s for s in summaries.values()):  # older summaries lack p99
        text += 'worst batch p99 {} us; '.format(max(s['p99_us'] for s in summaries.values()))
    text += '; '.join(parts)
    if rules:  # append both rule outcomes once graded
        text += '; p99 rule {}, strict rule {}'.format(rules['p99']['status'], rules['strict']['status'])
    return text


def plot(directory):
    """Decision time per batch (box plot) with the 3 ms limit."""
    plt = pyplot()
    paths = sorted(Path(directory).glob('move_decision*.csv'))
    if plt is None or not paths:  # no matplotlib or no data
        return None
    with paths[-1].open(newline='') as stream:
        rows = [row for row in csv.DictReader(stream)
                if row['kind'] == 'move' and row['decision_elapsed_us'] and row['batch'] in BATCHES]
    batches = [b for b in BATCHES if any(row['batch'] == b for row in rows)]
    data = [[int(row['decision_elapsed_us']) / 1000 for row in rows if row['batch'] == b] for b in batches]
    figure, axis = plt.subplots(figsize=(7, 3.5))
    axis.boxplot(data, labels=[LABELS[b] for b in batches], whis=(0, 100))
    axis.axhline(LIMIT_US / 1000, color='k', linestyle='--', linewidth=1, label='3 ms limit')
    axis.set_ylabel('Pico decision time (ms)')
    axis.set_title('K3 MOVE decision latency (100 per batch, whiskers = min/max)')
    axis.legend(loc='best', fontsize=8)
    path = Path(directory) / 'k3_decision_time.png'
    save_figure(figure, path)
    plt.close(figure)
    return path


def main():
    """Run K3 on an unpowered gantry (or rescore a run), grade and plot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', help='Gantry Pico serial device or auto')
    parser.add_argument('--motor-power-off', action='store_true',
                        help='Confirm gantry motor power is disconnected and Pico USB is connected')
    parser.add_argument('--rescore', type=Path, metavar='RUN',
                        help='Re-score RUN/move_decision.csv in place (--notes goes to the manifest)')
    add_run_arguments(parser)
    args = parser.parse_args()
    if args.rescore:  # re-analyze only; talks to no Pico
        if not read_meta(args.rescore):  # not a run folder
            parser.error('{} is not a benchmark run folder'.format(args.rescore))
        return 0 if rescore(args.rescore, args.notes or None) == 'pass' else 2
    # A live run needs a port and confirmed motor power off.
    if not args.port:
        parser.error('--port is required (a device path or auto)')
    if not args.motor_power_off:
        parser.error('Disconnect gantry motor power and specify --motor-power-off')
    directory = None
    try:
        directory = open_run(args, 'k3', motor_power='off')
        settings = movement.load_settings()
        settings['port'] = movement.pico_port() if args.port == 'auto' else args.port
        if not settings['port']:  # auto-detect found no Pico
            raise RuntimeError('No gantry Pico USB serial port found')
        with closing(movement.connect(settings)) as client:
            config, workspace = movement.configuration(client, settings)
            # Require the decision-timing benchmark build with current limit recovery.
            if config.get('move_decision_timing') is not True:
                raise RuntimeError('Pico firmware must be built with COREXY_BENCH_MOVE_DECISION')
            if config.get('limit_recovery') != 'backoff_or_pause':
                raise RuntimeError('Benchmark requires the deployed backoff-or-pause gantry firmware')
            write_meta(directory, pico_config=config, workspace=workspace)
            with open_csv('move_decision', COLUMNS, directory) as writer:
                writer.writerow(('', 'config', '', '', '', '', json.dumps(config)))
                benchmark = Benchmark(client, writer, workspace, config)
                try:
                    benchmark.run(settings)
                except (Exception, KeyboardInterrupt) as error:
                    writer.writerow(('', 'invalid', '', '', str(error), '', ''))
                    finish_run(directory, dict(batches=benchmark.summaries, error=str(error)), 'invalid',
                               'invalid: {}'.format(error))
                    raise
                finally:
                    try:
                        state = movement.query(client, 'STATE', 'state')
                        if state.get('moving'):  # leave the gantry stopped
                            client.stop(confirm=True)
                        movement.query(client, 'STREAM', 'ACCEPTED', hz=0)
                    except Exception as error:
                        print(f'Pico cleanup failed: {error}', file=sys.stderr)
                    print(REHOME, flush=True)
                fields, status = result(benchmark.summaries)
                writer.writerow(('', 'result', '', status, '', '', ''))
        finish_run(directory, fields, status, headline(benchmark.summaries, fields['verdicts']))
        plot(directory)
        return 0 if status == 'pass' else 2
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f'K3 benchmark invalid: {error}', file=sys.stderr)
        if directory is not None and not read_meta(directory).get('status'):  # not yet recorded
            finish_run(directory, dict(error=str(error)), 'invalid', 'invalid: {}'.format(error))
        return 1


if __name__ == '__main__':  # run as a script
    sys.exit(main())

"""Measure Pico JSON MOVE decision latency with gantry motor power off."""
import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import sys
import time

if __package__:
    from .benchmark_io import REFACTOR, open_csv
else:
    from benchmark_io import REFACTOR, open_csv

sys.path.insert(0, str(REFACTOR / 'refactor-movement'))
import movement
from transport import CommandRejected, send


LIMIT_US = 3000
COMMANDS_PER_BATCH = 100
COLUMNS = ('batch', 'kind', 'command_id', 'status', 'reason', 'decision_elapsed_us', 'details')


class Benchmark:
    def __init__(self, client, writer, workspace):
        self.client = client
        self.writer = writer
        self.workspace = workspace
        self.uptime = None

    def state(self, require_reference=True):
        state = movement.query(self.client, 'STATE', 'state')
        uptime = state.get('t_ms')
        if type(uptime) is not int or (self.uptime is not None and uptime < self.uptime):
            raise RuntimeError(f'Pico uptime invalid or reset: {state}')
        self.uptime = uptime
        if (state.get('faults') or state.get('limits') or state.get('recovery_failed')
                or state.get('homing') is not False or self.client.limit_recovery_seen
                or self.client.safety_recovery_active):
            raise RuntimeError(f'Pico fault or limit recovery: {state}')
        if require_reference and (state.get('homed') is not True
                                  or state.get('position_source') != 'manual_set_pos'):
            raise RuntimeError(f'Pico lost its benchmark reference: {state}')
        return state

    def wait_idle(self, timeout, require_reference=True):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self.state(require_reference=require_reference)
            if state.get('moving') is False and 'move_id' not in state:
                return state
            time.sleep(.01)
        raise TimeoutError('Pico did not become idle')

    def move(self, batch, x, y, duration_ms=0, rejection=None, kind='move'):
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
        if type(elapsed) is not int or elapsed < 0:
            raise RuntimeError(f'Missing or invalid Pico decision timing: {reply}')
        if rejection is None:
            expected = reply.get('status') == 'ACCEPTED'
        else:
            expected = reply.get('status') == 'ERROR' and reply.get('reason') in rejection
        if not expected:
            raise RuntimeError(f'Unexpected result for {batch} command {ident}: {reply}')
        return ident, elapsed

    def run(self, settings):
        start = self.state(require_reference=False)
        if start.get('moving') is not False or 'move_id' in start:
            raise RuntimeError(f'Pico must be idle before setting the reference: {start}')
        x = (self.workspace['xmin'] + self.workspace['xmax']) / 2
        y = (self.workspace['ymin'] + self.workspace['ymax']) / 2
        dx = min(15., (self.workspace['xmax'] - self.workspace['xmin']) / 8)
        movement.query(self.client, 'SET_POS', 'ACCEPTED', x_mm=x, y_mm=y)
        timeout = settings['park_timeout_s']
        reference = self.wait_idle(timeout)
        if abs(reference['x_mm'] - x) > .1 or abs(reference['y_mm'] - y) > .1:
            raise RuntimeError(f'Pico reference differs from SET_POS: {reference}')
        movement.query(self.client, 'STREAM', 'ACCEPTED', hz=settings['stream_hz'])
        passed = True
        for batch in ('rest', 'replacement', 'rejection'):
            before = self.wait_idle(timeout)
            self.writer.writerow((batch, 'state_before', '', '', '', '', json.dumps(before)))
            print(json.dumps(dict(event='benchmark_phase', phase=batch)), flush=True)
            samples = []
            if batch == 'replacement':
                previous, _ = self.move(batch, x + dx, y, duration_ms=500, kind='seed')
            for index in range(COMMANDS_PER_BATCH):
                goal = x + dx if index % 2 == 0 else x - dx
                if batch == 'rest':
                    ident, elapsed = self.move(batch, goal, y)
                    self.client.wait_for_status(ident, 'DONE', timeout)
                    self.wait_idle(timeout)
                elif batch == 'replacement':
                    time.sleep(.02)
                    active = self.state()
                    if active.get('moving') is not True or active.get('move_id') != previous:
                        raise RuntimeError(f'Expected active MOVE {previous}: {active}')
                    previous, elapsed = self.move(batch, 2*x - goal, y, duration_ms=500)
                else:
                    _, elapsed = self.move(batch, self.workspace['xmax'] + 10, y,
                                           duration_ms=2000, rejection=('out_of_bounds',))
                samples.append(elapsed)
            after = self.wait_idle(timeout)
            self.writer.writerow((batch, 'state_after', '', '', '', '', json.dumps(after)))
            samples.sort()
            late = sum(elapsed > LIMIT_US for elapsed in samples)
            summary = dict(count=len(samples), p95_us=samples[math.ceil(.95 * len(samples)) - 1],
                           maximum_us=samples[-1], over_3000_us=late)
            self.writer.writerow((batch, 'summary', '', '', '', '', json.dumps(summary)))
            print(f'{batch} {json.dumps(summary)}', flush=True)
            passed = passed and late == 0
        return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True, help='Gantry Pico serial device or auto')
    parser.add_argument('--output-dir', type=Path, help='Directory for the result CSV')
    parser.add_argument('--motor-power-off', action='store_true',
                        help='Confirm gantry motor power is disconnected and Pico USB is connected')
    args = parser.parse_args()
    if not args.motor_power_off:
        parser.error('Disconnect gantry motor power and specify --motor-power-off')
    try:
        settings = movement.load_settings()
        settings['port'] = movement.pico_port() if args.port == 'auto' else args.port
        if not settings['port']:
            raise RuntimeError('No gantry Pico USB serial port found')
        with closing(movement.connect(settings)) as client:
            config, workspace = movement.configuration(client, settings)
            if config.get('move_decision_timing') is not True:
                raise RuntimeError('Pico firmware must be built with COREXY_BENCH_MOVE_DECISION')
            if config.get('limit_recovery') != 'backoff_or_pause':
                raise RuntimeError('Benchmark requires the deployed backoff-or-pause gantry firmware')
            output = {'directory': args.output_dir} if args.output_dir else {}
            with open_csv('move_decision', COLUMNS, **output) as writer:
                writer.writerow(('', 'config', '', '', '', '', json.dumps(config)))
                try:
                    passed = Benchmark(client, writer, workspace).run(settings)
                except (Exception, KeyboardInterrupt) as error:
                    writer.writerow(('', 'invalid', '', '', str(error), '', ''))
                    raise
                finally:
                    try:
                        state = movement.query(client, 'STATE', 'state')
                        if state.get('moving'):
                            client.stop(confirm=True)
                        movement.query(client, 'STREAM', 'ACCEPTED', hz=0)
                    except Exception as error:
                        print(f'Pico cleanup failed: {error}', file=sys.stderr)
                writer.writerow(('', 'result', '', 'pass' if passed else 'fail', '', '', ''))
        return 0 if passed else 2
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f'K3 benchmark invalid: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())

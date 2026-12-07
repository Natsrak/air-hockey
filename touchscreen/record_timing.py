"""Run a Jetson timing benchmark and forward its result to the touchscreen."""
import argparse
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import mkdtemp

from record_benchmark import DEFAULT_ROOT


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields)), flush=True)


def detection_result(log):
    with log.open() as source:
        summary = next((event for event in map(json.loads, source)
                        if event['event'] == 'detection_timing_summary' and event['complete']), None)
    if summary is None:
        raise ValueError('Detection timing run did not complete')
    metrics = [f'{label} {summary[key]:.2f} ms'
               for label, key in (('Max', 'maximum_ms'), ('Mean', 'mean_ms'), ('P95', 'p95_ms'))
               if summary.get(key) is not None]
    return (metrics or ['No puck detected']) + [f"{summary['over_20_ms']} over 20 ms",
                                                f"{summary['misses']} misses"]


def move_result(capture):
    (output,) = capture.glob('move_decision_*.csv')
    with output.open() as source:
        summaries = {row['batch']: json.loads(row['details']) for row in csv.DictReader(source)
                     if row['kind'] == 'summary'}
    names = dict(rest='Rest', replacement='Replacement', rejection='Rejection')
    return [f"{names[batch]} {summaries[batch]['maximum_us'] / 1000:.3f} ms max" for batch in names]


def record(args):
    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    capture = Path(mkdtemp(prefix=f'{args.kind}.', dir=str(root)))
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    refactor = args.launcher.resolve().parent
    if args.kind == 'k3':
        script = refactor.parent / 'benchmarking' / 'move_decision_benchmark.py'
        if not script.is_file():
            raise ValueError(f'Install the K3 benchmark at {script}')
        command = [sys.executable, str(script), '--port', os.environ.get('PICO_PORT', 'auto'),
                   '--motor-power-off', '--output-dir', str(capture)]
    else:
        log = capture / 'detection.jsonl'
        command = [sys.executable, str(refactor / 'refactor-vision' / 'vision.py'),
                   '--two-dimensional', '--trace-detection-timing',
                   '--seconds', str(args.seconds), '--log', str(log)]
        if env.get('CAMERA'):
            command.extend(('--source', env['CAMERA']))
    child = None
    interrupted = False

    def stop(_signum, _frame):
        nonlocal interrupted
        interrupted = True
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGINT)

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        child = subprocess.Popen(command, env=env, start_new_session=True)
        if interrupted:
            stop(None, None)
        code = child.wait()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if interrupted or code == 130:
        return 130
    if code not in (0, 2):
        return code
    metrics = move_result(capture) if args.kind == 'k3' else detection_result(log)
    emit('benchmark_saved', capture=capture.name, passed=code == 0, metrics=metrics)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=('k2-stationary', 'k2-moving', 'k3'), required=True)
    parser.add_argument('--launcher', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--seconds', type=int, default=60)
    args = parser.parse_args()
    if args.kind != 'k3' and args.seconds <= 0:
        parser.error('K2 requires a positive duration')
    try:
        return record(args)
    except (OSError, ValueError, KeyError) as error:
        emit('session_failed', reason=str(error))
        return 1


if __name__ == '__main__':
    sys.exit(main())

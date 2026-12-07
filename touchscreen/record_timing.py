"""Run a Jetson timing benchmark and forward its result to the touchscreen."""
import argparse
import csv
import json
import math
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
    superseded = summary.get('superseded_frames', summary.get('skipped', 0))
    no_puck_fix = summary.get('no_puck_fix', summary.get('misses', 0))
    return (metrics or ['No puck position']) + [f"{summary['over_20_ms']} over 20 ms",
                                               f'Superseded: {superseded}', f'No puck fix: {no_puck_fix}']


def move_result(capture):
    (output,) = capture.glob('move_decision_*.csv')
    with output.open() as source:
        summaries = {row['batch']: json.loads(row['details']) for row in csv.DictReader(source)
                     if row['kind'] == 'summary'}
    names = dict(rest='Rest', replacement='Replacement', rejection='Rejection')
    return [f"{names[batch]} {summaries[batch]['maximum_us'] / 1000:.3f} ms max" for batch in names]


def arrival_result(capture):
    (output,) = capture.glob('k5_arrival_*.csv')
    with output.open() as source:
        result = next((json.loads(row['details']) for row in csv.DictReader(source)
                       if row['kind'] == 'summary'), None)
    if result is None:
        raise ValueError('Missing Pico arrival summary')
    return [f"{result['count']} moves",
            f"P95 abs {result['p95_absolute_us'] / 1000:.3f} ms",
            f"Earliest {result['worst_early_us'] / 1000:+.3f} ms",
            f"Latest {result['worst_late_us'] / 1000:+.3f} ms",
            f"Outside +/-2 ms: {result['over_2000_us']}",
            f"Step faults {result['step_timing_faults']}"]


def trajectory_result(summary):
    moves = summary['moves']
    errors = [move['maximum_mm'] for move in moves if move['maximum_mm'] is not None]
    p95 = [move['p95_mm'] for move in moves if move['p95_mm'] is not None]
    validation = [item['radial_mm'] for item in summary['validation']]
    drift = summary['drift']
    return ['Host receipt timing',
            f"Max XY {max(errors):.1f} mm" if errors else 'Max XY unavailable',
            f"Worst move P95 {max(p95):.1f} mm" if p95 else 'P95 unavailable',
            f"Min coverage {min(move['coverage'] for move in moves):.0%}",
            f"Over 20 mm: {sum(move['over_20_mm'] for move in moves)}",
            f"Calibration max {max(validation):.1f} mm" if validation else 'Calibration unavailable',
            f"Net drift {drift['radial_mm']:.2f} mm" if 'radial_mm' in drift else 'Net drift unavailable',
            f"Drift allowance {drift['repeatability_allowance_mm']:.2f} mm"
            if 'repeatability_allowance_mm' in drift else '']


def record(args):
    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    capture = Path(mkdtemp(prefix=f'{args.kind}.', dir=str(root)))
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    refactor = args.launcher.resolve().parent
    bench = refactor.parent / 'benchmarking'
    pico_port = os.environ.get('PICO_PORT', 'auto')
    if args.kind in ('k3', 'k5', 'k6'):
        script = bench / {'k3': 'move_decision_benchmark.py', 'k5': 'arrival_benchmark.py',
                          'k6': 'trajectory_capture.py'}[args.kind]
        if not script.is_file():
            raise ValueError(f'Install the benchmark at {script}')
        command = [sys.executable, str(script), '--port', pico_port]
        if args.kind == 'k6':
            analyzer = bench / 'analyze_trajectory.py'
            if not analyzer.is_file() or not (refactor.parent / 'tools' / 'trajectory_video_overlay.py').is_file() \
                    or not (refactor.parent / 'tools' / 'compare_trajectories.py').is_file():
                raise ValueError('Install the K6 analyzer and its trajectory tools on the Jetson')
            emit('benchmark_prompt', mode='radius', title='Mallet rim radius',
                 detail='Enter the measured red rim radius in mm.')
            radius = float(input())
            if not math.isfinite(radius) or radius <= 0:
                raise ValueError('Mallet rim radius must be positive')
            command.extend(('--motor-power-on', '--panel', '--root', str(capture)))
            if env.get('CAMERA'):
                command.extend(('--source', env['CAMERA']))
        else:
            power = '--motor-power-off' if args.kind == 'k3' else args.power
            command.extend((power, '--output-dir', str(capture)))
    else:
        log = capture / 'detection.jsonl'
        command = [sys.executable, str(refactor / 'refactor-vision' / 'vision.py'),
                   '--two-dimensional', '--trace-detection-timing',
                   '--seconds', str(args.seconds), '--log', str(log)]
        if env.get('CAMERA'):
            command.extend(('--source', env['CAMERA']))
        camera_format = args.camera_format or ('YUYV' if sys.platform.startswith('linux') else 'MJPG')
        command.extend(('--camera-format', camera_format))
    child = None
    interrupted = False

    def stop(_signum, _frame):
        nonlocal interrupted
        interrupted = True
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGINT)

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}

    def run_child(command):
        nonlocal child
        child = subprocess.Popen(command, env=env, start_new_session=True)
        if interrupted:
            stop(None, None)
        return child.wait()

    try:
        code = run_child(command)
        if args.kind == 'k6' and code == 0 and not interrupted:
            (recording,) = capture.glob('k6.*')
            emit('benchmark_phase', phase='analysis')
            code = run_child([sys.executable, str(analyzer), str(recording), '--radius-mm', str(radius)])
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if interrupted or code == 130:
        return 130
    if code not in (0, 2):
        return code
    if args.kind == 'k5':
        emit('benchmark_saved', capture=capture.name, metrics=arrival_result(capture))
    elif args.kind == 'k6':
        summary = json.loads((recording / 'k6-report' / 'summary.json').read_text())
        emit('benchmark_saved', capture=capture.name, metrics=trajectory_result(summary))
    else:
        metrics = move_result(capture) if args.kind == 'k3' else detection_result(log)
        emit('benchmark_saved', capture=capture.name, passed=code == 0, metrics=metrics)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=('k2-stationary', 'k2-moving', 'k3', 'k5', 'k6'), required=True)
    parser.add_argument('--launcher', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--seconds', type=int, default=60)
    parser.add_argument('--camera-format', choices=('MJPG', 'YUYV'), help='Override the K2 camera format')
    power = parser.add_mutually_exclusive_group()
    power.add_argument('--motor-power-off', action='store_const', dest='power', const='--motor-power-off')
    power.add_argument('--motor-power-on', action='store_const', dest='power', const='--motor-power-on')
    args = parser.parse_args()
    if args.kind.startswith('k2') and args.seconds <= 0:
        parser.error('K2 requires a positive duration')
    if args.kind == 'k5' and not args.power:
        parser.error('Select the K5 motor power mode')
    try:
        return record(args)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError, EOFError) as error:
        emit('session_failed', reason=str(error))
        return 1


if __name__ == '__main__':
    sys.exit(main())

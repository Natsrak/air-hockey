"""Run a Jetson timing benchmark and forward its result to the touchscreen.

Each run gets a persistent folder, ~/benchmark-results/<session date>/<kind>/run-NN,
with meta.json, summary.json, the raw data and a line in that session's
MANIFEST.md (see benchmarking/benchmark_io.py). The session date comes from
BENCH_SESSION or the clock; a clock still at its 2023 boot default is refused.
Runs on the Jetson's Python 3.6.
"""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys

from record_benchmark import DEFAULT_ROOT


def emit(event, **fields):
    """Print one JSON event line for the touchscreen."""
    print(json.dumps(dict(event=event, **fields)), flush=True)


def load_benchmark_io(bench):
    """Import benchmark_io from the Jetson's benchmarking folder."""
    if str(bench) not in sys.path:  # avoid duplicate entries
        sys.path.insert(0, str(bench))
    import benchmark_io
    return benchmark_io


def detection_summary(log):
    """The completed K2 timing summary event from a vision log."""
    with log.open() as source:
        summary = next((event for event in map(json.loads, source)
                        if event['event'] == 'detection_timing_summary' and event['complete']), None)
    if summary is None:  # run stopped before its summary
        raise ValueError('Detection timing run did not complete')
    return summary


def detection_tracking(log):
    """The vision log's tracking event (camera and calibration details), or {}."""
    with log.open() as source:
        return next((event for event in map(json.loads, source) if event['event'] == 'tracking'), {})


K2_LIMIT_MS = 20
K2_PASS_RULE = 'p99 <= 20 ms'


def k2_verdicts(summary):
    """K2 verdicts: p99 (the pass rule), p95, and the original zero-frames-over-20-ms rule.

    Patrick chose p99 on Dec 7: a few slow frames in 6,000+ shouldn't fail the spec. The
    original strict rule and p95 are kept beside it so all three can be reported.
    """
    detected = bool(summary.get('detected'))

    def at_most(key):
        """Pass if the given percentile is within 20 ms and the puck was detected."""
        value = summary.get(key)
        return 'pass' if detected and value is not None and value <= K2_LIMIT_MS else 'fail'

    rules = dict(p99=dict(rule='p99 <= 20 ms', status=at_most('p99_ms')),
                 p95=dict(rule='p95 <= 20 ms', status=at_most('p95_ms')),
                 strict=dict(rule='zero successful detections over 20 ms',
                             status='pass' if detected and summary.get('over_20_ms') == 0 else 'fail'))
    return rules['p99']['status'], rules


def k2_summary(summary):
    """The stored K2 summary: vision's numbers plus the three verdicts."""
    status, rules = k2_verdicts(summary)
    result = {key: value for key, value in summary.items() if key not in ('event', 'passed')}
    result.update(pass_rule=K2_PASS_RULE, verdicts=rules,
                  strict_rule=rules['strict']['rule'], strict_status=rules['strict']['status'])
    return result, status


def k2_headline(result):
    """One-line K2 result summary with all three verdicts."""
    verdicts = result['verdicts']
    return '{}; p99 rule {}, p95 rule {}, strict rule {}'.format(
        detection_headline(result), verdicts['p99']['status'], verdicts['p95']['status'],
        verdicts['strict']['status'])


def detection_result(summary):
    """K2 metric lines for the touchscreen result screen."""
    metrics =['{} {:.2f} ms'.format(label, summary[key])
               for label, key in (('Max', 'maximum_ms'), ('Mean', 'mean_ms'), ('P95', 'p95_ms'),
                                  ('P99', 'p99_ms'))
               if summary.get(key) is not None]
    superseded = summary.get('superseded_frames', summary.get('skipped', 0))
    no_puck_fix = summary.get('no_puck_fix', summary.get('misses', 0))
    late = '{} over 20 ms'.format(summary['over_20_ms'])
    if summary.get('within_20_ms_percent') is not None:  # older summaries lack it
        late += ' ({:.2f}% within)'.format(summary['within_20_ms_percent'])
    rules = summary.get('verdicts')
    verdicts = (['P99 {} / P95 {} / strict {}'.format(rules['p99']['status'], rules['p95']['status'],
                                                      rules['strict']['status'])] if rules else [])
    return (metrics or ['No puck position']) + verdicts + [late, 'Superseded: {}'.format(superseded),
                                                           'No puck fix: {}'.format(no_puck_fix)]


def detection_headline(summary):
    """One-line K2 latency summary for the run record."""
    if not summary.get('detected'):  # nothing detected to report
        return 'no puck detections'
    return ('{detected}/{processed} detected; mean {mean_ms:.2f} median {median_ms:.2f} p95 {p95_ms:.2f} '
            'p99 {p99_ms:.2f} max {maximum_ms:.2f} ms; {over_20_ms} over 20 ms ({over_20_ms_percent:.3f}%); '
            'superseded {superseded_frames}'.format(**summary))


def plot_detection(benchmark_io, log, directory, summary=None):
    """Save a log-scale histogram of K2 detection latency with the 20 ms limit and p95/p99."""
    plt = benchmark_io.pyplot()
    if plt is None:  # no matplotlib
        return
    with log.open() as source:
        latencies = [event['elapsed_ms'] for event in map(json.loads, source)
                     if event['event'] == 'detection_timing_sample' and event['detected']]
    if not latencies:  # no detected frames
        return
    figure, axis = plt.subplots(figsize=(7, 3.5))
    axis.hist(latencies, bins=60, color='C0')
    axis.axvline(20, color='k', linestyle='--', linewidth=1, label='20 ms limit')
    for key, label, style in (('p95_ms', 'p95', ':'), ('p99_ms', 'p99', '-.')):  # percentile markers
        if summary and summary.get(key) is not None:  # only when the summary has it
            axis.axvline(summary[key], color='C1', linestyle=style, linewidth=1,
                         label='{} {:.2f} ms'.format(label, summary[key]))
    axis.set_yscale('log')
    axis.set_xlabel('Frame receipt to puck position (ms)')
    axis.set_ylabel('Frames')
    axis.set_title('K2 detection latency ({} detections)'.format(len(latencies)))
    axis.legend(loc='best', fontsize=8)
    benchmark_io.save_figure(figure, directory / 'k2_latency_histogram.png')
    plt.close(figure)


def verdict_line(summary):
    """K3a/K3b: the p99 pass rule and the strict every-decision rule, side by side."""
    rules = summary.get('verdicts')
    return ['P99 {} / strict {}'.format(rules['p99']['status'], rules['strict']['status'])] if rules else []


def move_result(summary):
    """K3 metric lines: verdicts and each batch's worst decision time."""
    names =dict(rest='Rest', long='Long', replacement='Replace', rejection='Out of bounds',
                 too_fast='Too fast', too_hard='Too hard')
    batches = summary['batches']
    return verdict_line(summary) + [
        '{} {:.3f} ms max'.format(names.get(batch, batch), batches[batch]['maximum_us'] / 1000)
        for batch in names if batch in batches]


def arrival_result(result):
    """K5 metric lines: replay timing, per-phase literal timing and step faults."""
    lines = []
    replay = result.get('replay')
    if replay is not None and replay['count']:  # official replay numbers first
        lines.append('Replay P95 {:.3f} ms, {} over 2 ms'.format(replay['p95_absolute_us'] / 1000,
                                                               replay['over_2000_us']))
        lines.append('  {:+.3f} / {:+.3f} ms'.format(replay['worst_early_us'] / 1000,
                                                      replay['worst_late_us'] / 1000))
    for name in ('automatic', 'scheduled'):  # each phase that measured moves
        phase = result.get('phases', {}).get(name)
        if phase and phase['count']:  # skip phases with no moves
            lines.append('{} literal P95 {:.3f} ms'.format(name.capitalize(), phase['p95_absolute_us'] / 1000))
            lines.append('  {:+.3f} / {:+.3f} ms'.format(phase['worst_early_us'] / 1000,
                                                          phase['worst_late_us'] / 1000))
            if 'max_abs_plan_minus_request_us' in phase:  # scheduled phase only
                lines.append('  Plan-request {:.3f} ms'.format(phase['max_abs_plan_minus_request_us'] / 1000))
    lines.append('Literal outside +/-2 ms: {}'.format(result['over_2000_us']))
    lines.append('Step faults {}'.format(result['step_timing_faults']))
    return lines


def position_result(result):
    """K1 (puck) and K4 (mallet): radial error against the operator's measurements."""
    if not result.get('count'):  # nothing measured
        return ['No positions measured']
    if 'radial' in result:  # K4
        lines = ['{} stops{}'.format(result['count'], '' if result.get('complete') else ' (stopped early)'),
                 'Radial mean {:.2f} mm'.format(result['radial']['mean_mm']),
                 'Radial max {:.2f} mm'.format(result['radial']['max_abs_mm'])]
    else:  # K1
        lines = ['{} positions'.format(result['count']),
                 'Radial mean {:.2f} mm'.format(result['mean_radial_mm']),
                 'Radial max {:.2f} mm'.format(result['max_radial_mm']),
                 'Max frame std {:.2f} mm'.format(result['max_std_mm'])]
    lines.append('{} over 20 mm'.format(result['over_20_mm']))
    if result.get('minimum_positions') and result['count'] < result['minimum_positions']:  # K1 too short
        lines.append('Need {}+ for a verdict'.format(result['minimum_positions']))
    return lines


def jetson_decision_result(summary):
    """K3a metric lines: verdicts and frame-to-MOVE latency."""
    if not summary.get('dispatched'):  # no MOVEs to report
        return ['No MOVEs sent']
    return verdict_line(summary) + [
            '{} MOVEs in {:.0f} s'.format(summary['dispatched'], summary['seconds_spanned']),
            'Median {:.2f} ms'.format(summary['median_ms']),
            'P99 {:.2f} ms'.format(summary['p99_ms']),
            'Max {:.2f} ms'.format(summary['maximum_ms']),
            '{:.1f}% within 50 ms'.format(summary['within_limit_percent']),
            'Pico rejections {:.1f}%'.format(summary.get('rejection_rate_percent') or 0.)]


def trajectory_result(summary):
    """K6 metric lines from the headline numbers that are present."""
    lines = ['Status {}'.format(summary.get('status', '?'))]
    # One line per available headline number.
    for key, label in (('validation_loo_max_mm', 'Calib LOO max {:.1f} mm'),
                       ('min_coverage', 'Min coverage {:.0%}'),
                       ('path_max_raw_mm', 'Path max raw {:.1f} mm'),
                       ('path_max_corrected_mm', 'Path max corr {:.1f} mm'),
                       ('lag_ms', 'Lag est {:.1f} ms'),
                       ('drift_camera_mm', 'Drift cam {:.2f} mm'),
                       ('drift_caliper_mm', 'Drift caliper {:.2f} mm')):
        value = summary.get('headline_numbers', {}).get(key)
        if value is not None:  # skip numbers this run lacks
            lines.append(label.format(value))
    return lines


def record(args):
    """Run one benchmark kind into a new run folder, then send its metrics to the touchscreen."""
    refactor = args.launcher.resolve().parent
    bench = refactor.parent / 'benchmarking'
    benchmark_io = load_benchmark_io(bench)
    session = benchmark_io.session_date(args.session)
    capture = benchmark_io.new_run_dir(args.kind, session, args.results_root)
    benchmark_io.write_meta(capture, spec=args.kind, session=session, notes='', final=False,
                            launched_by='touchscreen')
    print('Saving {} run to {}'.format(args.kind, capture), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED='1', BENCH_SESSION=session)
    pico_port = os.environ.get('PICO_PORT', 'auto')
    analyzer = radius = None
    cwd = None
    # Build the command line for this benchmark kind.
    if args.kind == 'k1':
        script = bench / 'detection_benchmark.py'
        if not script.is_file():  # benchmark not deployed
            raise ValueError('Install the benchmark at {}'.format(script))
        command = [sys.executable, str(script), '--output-dir', str(capture), '--panel']
        if env.get('CAMERA'):  # camera device override
            command.extend(('--source', env['CAMERA']))
    elif args.kind == 'k4':
        script = bench / 'movement_benchmark.py'
        if not script.is_file():  # benchmark not deployed
            raise ValueError('Install the benchmark at {}'.format(script))
        command = [sys.executable, str(script), '--port', pico_port, '--output-dir', str(capture),
                   '--motor-power-on', '--panel']
    elif args.kind == 'k3-jetson':
        # Real play with trajectory tracing (the Dec 7 command), then the K3a analysis.
        analyzer = bench / 'jetson_decision_timing.py'
        # Need the analysis script and a policy file.
        if not analyzer.is_file():
            raise ValueError('Install the K3a analysis at {}'.format(analyzer))
        if args.model is None or not args.model.is_file():
            raise ValueError('Pick a model file for K3 Jetson')
        game_log = capture / 'gameplay.jsonl'
        env.update(CONTROLLER='rl', MODEL=str(args.model.resolve()))
        benchmark_io.write_meta(capture, model=str(args.model.resolve()), seconds=args.seconds)
        command = ['bash', str(args.launcher.resolve()), '--trigger-mode', 'continuous', '--trace-trajectories',
                   '--seconds', str(args.seconds), '--log', str(game_log)]
        cwd = str(refactor)
    elif args.kind in ('k3', 'k5', 'k6'):
        script = bench / {'k3': 'move_decision_benchmark.py', 'k5': 'arrival_benchmark.py',
                          'k6': 'trajectory_capture.py'}[args.kind]
        if not script.is_file():  # benchmark not deployed
            raise ValueError('Install the benchmark at {}'.format(script))
        command = [sys.executable, str(script), '--port', pico_port, '--output-dir', str(capture)]
        # K6 needs its analyzer and the mallet rim radius; K3/K5 need a power mode.
        if args.kind == 'k6':
            analyzer = bench / 'analyze_trajectory.py'
            # The analyzer imports two trajectory tools from ~/tools.
            if not analyzer.is_file() or not (refactor.parent / 'tools' / 'trajectory_video_overlay.py').is_file() \
                    or not (refactor.parent / 'tools' / 'compare_trajectories.py').is_file():
                raise ValueError('Install the K6 analyzer and its trajectory tools on the Jetson')
            emit('benchmark_prompt', mode='radius', title='Mallet rim radius',
                 detail='Enter the measured red rim radius in mm.')
            radius = float(input())
            if not math.isfinite(radius) or radius <= 0:  # reject bad radius
                raise ValueError('Mallet rim radius must be positive')
            benchmark_io.write_meta(capture, mallet_rim_radius_mm=radius)
            command.extend(('--motor-power-on', '--panel'))
            if env.get('CAMERA'):  # camera device override
                command.extend(('--source', env['CAMERA']))
        else:
            command.append('--motor-power-off' if args.kind == 'k3' else args.power)
    else:
        log = capture / 'detection.jsonl'
        command = [sys.executable, str(refactor / 'refactor-vision' / 'vision.py'),
                   '--two-dimensional', '--trace-detection-timing',
                   '--seconds', str(args.seconds), '--log', str(log)]
        if env.get('CAMERA'):  # camera device override
            command.extend(('--source', env['CAMERA']))
        # vision.load_settings supplies the camera format (YUYV on the Jetson).
        if args.camera_format:
            command.extend(('--camera-format', args.camera_format))
        benchmark_io.write_meta(capture, motor_power='off', puck='stationary' if args.kind == 'k2-stationary'
                                else 'moving (hand-fed)', seconds=args.seconds)
    child = None
    interrupted = [False]

    def stop(_signum, _frame):
        """Signal handler: forward a stop to the running benchmark as SIGINT."""
        interrupted[0] = True
        if child is not None and child.poll() is None:  # child still running
            child.send_signal(signal.SIGINT)

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}

    def run_child(command):
        """Run one child process in its own session and return its exit code."""
        nonlocal child
        child = subprocess.Popen(command, env=env, cwd=cwd, start_new_session=True)
        if interrupted[0]:  # stop arrived while launching
            stop(None, None)
        return child.wait()

    try:
        code = run_child(command)
        # K6 and K3a follow a clean run with their analysis step.
        if args.kind == 'k6' and code == 0 and not interrupted[0]:
            emit('benchmark_phase', phase='analysis')
            code = run_child([sys.executable, str(analyzer), str(capture), '--radius-mm', str(radius)])
        elif args.kind == 'k3-jetson' and code == 0 and not interrupted[0]:
            if not game_log.is_file():  # gameplay produced nothing to analyze
                raise ValueError('The gameplay run wrote no log')
            emit('benchmark_phase', phase='analysis')
            code = run_child([sys.executable, str(analyzer), str(game_log), '--output-dir', str(capture)])
            if code in (0, 2) and (capture / 'runner.jsonl').is_file():  # analysis finished (pass or fail)
                game_log.unlink()  # the analysis keeps its own copy as runner.jsonl
    finally:
        for sig, handler in previous.items():  # restore original handlers
            signal.signal(sig, handler)
    # K2 runs vision directly, so grade and record its result here.
    if args.kind.startswith('k2'):
        try:
            summary = detection_summary(log)
        except (OSError, ValueError):
            summary = None
        if summary is None:  # run incomplete: record as invalid
            benchmark_io.finish_run(capture, dict(exit_code=code), 'invalid', 'incomplete K2 run')
        else:
            tracking = detection_tracking(log)
            benchmark_io.write_meta(capture, camera=tracking.get('camera'),
                                    camera_format=tracking.get('camera_format'),
                                    downsample=tracking.get('downsample'),
                                    calibration_center_error_xy_mm=tracking.get('calibration_center_error_xy_mm'))
            result, status = k2_summary(summary)
            benchmark_io.finish_run(capture, result, status, k2_headline(result))
            plot_detection(benchmark_io, log, capture, result)
    if interrupted[0] or code == 130:  # stopped by the operator
        return 130
    if code not in (0, 2):  # benchmark crashed (2 = completed but failed)
        return code
    summary_path = capture / 'summary.json'
    result = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    status = result.get('status')
    # Format the metric lines for this kind's result screen.
    if args.kind == 'k3':
        metrics = move_result(result)
    elif args.kind == 'k5':
        metrics = arrival_result(result)
    elif args.kind == 'k6':
        metrics = trajectory_result(result)
    elif args.kind in ('k1', 'k4'):
        metrics = position_result(result)
    elif args.kind == 'k3-jetson':
        metrics = jetson_decision_result(result)
    else:
        metrics = detection_result(result)
    fields = dict(capture='{}/{}'.format(args.kind, capture.name), metrics=metrics)
    if status in ('pass', 'fail'):  # only gradable runs show pass/fail
        fields['passed'] = status == 'pass'
    emit('benchmark_saved', **fields)
    return 0


def main():
    """Parse the touchscreen's arguments, validate them, and record one benchmark run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=('k1', 'k2-stationary', 'k2-moving', 'k3', 'k3-jetson', 'k4', 'k5', 'k6'),
                        required=True)
    parser.add_argument('--model', type=Path, help='Policy file for K3 Jetson (the touchscreen passes it)')
    parser.add_argument('--launcher', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT,
                        help='Accepted for the touchscreen; timing runs go to --results-root')
    parser.add_argument('--results-root', type=Path, default=Path.home() / 'benchmark-results')
    parser.add_argument('--session', help='Session date YYYY-MM-DD (default BENCH_SESSION or the clock)')
    parser.add_argument('--seconds', type=int, default=60)
    parser.add_argument('--camera-format', choices=('MJPG', 'YUYV'), help='Override the K2 camera format')
    power = parser.add_mutually_exclusive_group()
    power.add_argument('--motor-power-off', action='store_const', dest='power', const='--motor-power-off')
    power.add_argument('--motor-power-on', action='store_const', dest='power', const='--motor-power-on')
    args = parser.parse_args()
    # Timed runs need a positive duration; K5 needs a power mode.
    if args.kind.startswith('k2') and args.seconds <= 0:
        parser.error('K2 requires a positive duration')
    if args.kind == 'k3-jetson' and args.seconds <= 0:
        parser.error('K3 Jetson requires a positive duration')
    if args.kind == 'k5' and not args.power:
        parser.error('Select the K5 motor power mode')
    try:
        return record(args)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError, EOFError, RuntimeError) as error:
        emit('session_failed', reason=str(error))
        return 1


if __name__ == '__main__':  # run as a script
    sys.exit(main())

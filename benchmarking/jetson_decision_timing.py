"""K3 (Jetson side): frame receipt to MOVE written, from a gameplay runner log.

Run gameplay with trajectory tracing so each decision carries a decision_id:

    cd ~/refactor
    MODEL=... bash run_continuous.sh --continuous --trigger-mode continuous \\
        --trace-trajectories --seconds 60 --log ~/k3-jetson-runner.jsonl
    python3 ~/benchmarking/jetson_decision_timing.py ~/k3-jetson-runner.jsonl

Per decision: frame receipt = decision.monotonic_s - frame_age_ms (the camera
reader's host receipt time); MOVE written = trajectory_dispatch.monotonic_s,
taken immediately before the serial write. Target: within one camera frame,
1/120 s = 8.33 ms. Reports median/p95/max, the percent within 8.33 ms, the
strict result (every dispatched decision within 8.33 ms), and the Pico's
rejection rate by reason.
Runs on the Jetson's Python 3.6.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

from benchmark_io import add_run_arguments, finish_run, nearest_rank, open_csv, open_run, pyplot, save_figure

FRAME_MS = 1000 / 120


def read_events(path):
    events = []
    with Path(path).open() as stream:
        for line in stream:
            line = line.strip()
            if line.startswith('{'):
                try:
                    events.append(json.loads(line))
                except ValueError:
                    pass
    return events


def analyze(events):
    decisions = {e['decision_id']: e for e in events if e.get('event') == 'decision' and 'decision_id' in e}
    dispatches = {e['decision_id']: e for e in events if e.get('event') == 'trajectory_dispatch'}
    replies = [e for e in events if e.get('event') == 'trajectory_reply']
    rows = []
    for ident, dispatch in sorted(dispatches.items(), key=lambda item: item[1]['monotonic_s']):
        decision = decisions.get(ident)
        if decision is None or decision.get('frame_age_ms') is None:
            continue
        received = decision['monotonic_s'] - decision['frame_age_ms'] / 1000
        rows.append(dict(decision_id=ident, frame_receipt_s=received, decision_s=decision['monotonic_s'],
                         dispatch_s=dispatch['monotonic_s'],
                         receipt_to_decision_ms=decision['frame_age_ms'],
                         receipt_to_move_ms=(dispatch['monotonic_s'] - received) * 1000,
                         inference_ms=decision.get('inference_ms')))
    latencies = sorted(row['receipt_to_move_ms'] for row in rows)
    statuses = Counter(reply['reply'].get('status') for reply in replies if isinstance(reply.get('reply'), dict))
    reasons = Counter(reply['reply'].get('reason') for reply in replies
                      if isinstance(reply.get('reply'), dict) and reply['reply'].get('status') == 'ERROR')
    answered = sum(statuses.values())
    within = sum(value <= FRAME_MS for value in latencies)
    span = (rows[-1]['dispatch_s'] - rows[0]['dispatch_s']) if len(rows) > 1 else 0.
    summary = dict(
        decisions=len(decisions), dispatched=len(rows), seconds_spanned=span,
        median_ms=nearest_rank(latencies, .5), p95_ms=nearest_rank(latencies, .95),
        p99_ms=nearest_rank(latencies, .99), maximum_ms=latencies[-1] if latencies else None,
        mean_ms=sum(latencies) / len(latencies) if latencies else None,
        limit_ms=FRAME_MS, over_limit=len(latencies) - within,
        within_limit_percent=100 * within / len(latencies) if latencies else None,
        pico_replies=dict(statuses), rejections_by_reason=dict(reasons),
        rejection_rate_percent=100 * sum(reasons.values()) / answered if answered else None,
        not_dispatched=sum(1 for e in decisions.values() if e.get('decision_id') not in dispatches),
        skip_reasons=dict(Counter(e.get('timing_skipped') for e in decisions.values() if e.get('timing_skipped'))))
    return rows, summary


def headline(summary):
    if not summary['dispatched']:
        return 'no traced dispatches in the log'
    return ('{dispatched} MOVEs over {seconds_spanned:.0f} s; receipt->MOVE median {median_ms:.2f} p95 {p95_ms:.2f} '
            'max {maximum_ms:.2f} ms; {within_limit_percent:.1f}% within 8.33 ms; Pico rejections '
            '{rejection_rate_percent:.1f}%').format(**dict(summary, rejection_rate_percent=summary[
                'rejection_rate_percent'] or 0.))


def plot(directory, rows):
    plt = pyplot()
    if plt is None or not rows:
        return
    figure, axis = plt.subplots(figsize=(7, 3.5))
    axis.hist([row['receipt_to_move_ms'] for row in rows], bins=60, color='C0')
    axis.axvline(FRAME_MS, color='k', linestyle='--', linewidth=1, label='one frame (8.33 ms)')
    axis.set_xlabel('Frame receipt to MOVE written (ms)')
    axis.set_ylabel('Decisions')
    axis.set_title('K3 Jetson dispatch latency ({} MOVEs)'.format(len(rows)))
    axis.legend(loc='best', fontsize=8)
    save_figure(figure, Path(directory) / 'k3_jetson_latency_histogram.png')
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('log', type=Path, help='Runner JSONL from --trace-trajectories --log')
    parser.add_argument('--min-seconds', type=float, default=60.)
    add_run_arguments(parser)
    args = parser.parse_args()
    rows, summary = analyze(read_events(args.log))
    directory = open_run(args, 'k3-jetson', source_log=str(args.log.resolve()))
    shutil.copy2(str(args.log), str(directory / 'runner.jsonl'))
    with open_csv('k3_jetson', tuple(rows[0]) if rows else ('decision_id',), directory) as writer:
        for row in rows:
            writer.writerow(tuple(row.values()))
    if not rows:
        status = 'invalid'
    elif summary['seconds_spanned'] < args.min_seconds:
        status = 'inconclusive'
    else:
        status = 'pass' if summary['over_limit'] == 0 else 'fail'
    finish_run(directory, dict(summary, strict_rule='every dispatched decision within 8.33 ms'), status,
               headline(summary))
    plot(directory, rows)
    return 0 if status == 'pass' else 2


if __name__ == '__main__':
    sys.exit(main())

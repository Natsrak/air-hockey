"""K3a (Jetson side): frame receipt to MOVE written, p99 within 50 ms, from a gameplay runner log.

Run gameplay with trajectory tracing so each decision carries a decision_id:

    cd ~/refactor
    MODEL=... bash run_continuous.sh --trigger-mode continuous \\
        --trace-trajectories --seconds 90 --log ~/k3-jetson-runner.jsonl
    python3 ~/benchmarking/jetson_decision_timing.py ~/k3-jetson-runner.jsonl
    python3 ~/benchmarking/jetson_decision_timing.py --rescore RUN   # re-analyze RUN/runner.jsonl

Timestamps, all time.monotonic() in the one gameplay process:
  * frame receipt   = decision.monotonic_s - frame_age_ms (the camera thread's receipt time);
  * detection done  = decision.monotonic_s, stamped in intercept.py right after vision.observe()
                      and puck tracking. Before it: waiting for the main loop to take the newest
                      frame, YUYV->BGR conversion and downsampling, detection and tracking;
  * policy done     = decision.queue_requested_monotonic_s (observation, inference, target);
  * MOVE written    = trajectory_dispatch.monotonic_s, taken just before the serial write.
Camera exposure/transport and USB transit are outside the interval.

Pass (Patrick, Dec 7 evening): p99 of frame receipt -> MOVE written <= 50 ms, over at least
--min-seconds of play. A single slow frame in ~1,400 MOVEs shouldn't fail the spec (the same
call as K2). Reported beside it in `verdicts`:
  * strict: every dispatched MOVE within 50 ms (the pass rule from earlier on Dec 7);
  * legacy_one_frame: every MOVE within one 120 fps frame (8.33 ms), the original target.
Decisions that sent nothing are counted by reason and never pass.
Runs on the Jetson's Python 3.6.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

from benchmark_io import (add_run_arguments, finish_run, nearest_rank, open_csv, open_run, pyplot, read_meta,
                          save_figure)

LIMIT_MS = 50.
FRAME_MS = 1000 / 120
PASS_RULE = 'p99 of frame receipt to MOVE written <= 50 ms'
STRICT_RULE = 'every dispatched MOVE within 50 ms of its frame receipt'
LEGACY_RULE = 'every dispatched MOVE within one 120 fps frame (8.33 ms); superseded Dec 7'
STAGES = (('receipt_to_detection_ms', 'Receipt to detection done'),
          ('detection_to_policy_ms', 'Detection to policy done'),
          ('policy_to_move_ms', 'Policy done to MOVE written'))


def read_events(path):
    """Parse the JSON event lines of a runner log, skipping other output and bad lines."""
    events = []
    with Path(path).open() as stream:
        for line in stream:  # one event per line
            line = line.strip()
            if line.startswith('{'):  # only JSON lines are events
                try:
                    events.append(json.loads(line))
                except ValueError:
                    pass
    return events


def stats(values):
    """Count, median, p95, p99, max and mean (ms) of the non-missing values."""
    values = sorted(value for value in values if value is not None)
    if not values:  # nothing to summarize
        return dict(count=0)
    return dict(count=len(values), median_ms=nearest_rank(values, .5), p95_ms=nearest_rank(values, .95),
                p99_ms=nearest_rank(values, .99), maximum_ms=values[-1], mean_ms=sum(values) / len(values))


def run_info(events):
    """Controller, model and camera settings from the runner's ready event."""
    ready = next((e for e in events if e.get('event') == 'ready'), {})
    camera = (ready.get('vision_settings') or {}).get('camera') or {}
    return dict(controller=ready.get('controller'), model=ready.get('model'), model_sha256=ready.get('sha256'),
                camera_format=camera.get('format'), camera_size=[camera.get('width'), camera.get('height')],
                camera_fps=camera.get('fps'), downsample=ready.get('downsample'),
                trigger_mode=ready.get('trigger_mode'))


def analyze(events):
    """Per-MOVE stage latencies and the run summary from runner log events."""
    decisions = {e['decision_id']: e for e in events if e.get('event') == 'decision' and 'decision_id' in e}
    dispatches = {e['decision_id']: e for e in events if e.get('event') == 'trajectory_dispatch'}
    skips = {e['decision_id']: e.get('reason') for e in events if e.get('event') == 'trajectory_skip'}
    replies = [e for e in events if e.get('event') == 'trajectory_reply']
    rows = []
    # One row per dispatched MOVE, in send order.
    for ident, dispatch in sorted(dispatches.items(), key=lambda item: item[1]['monotonic_s']):
        decision = decisions.get(ident)
        if decision is None or decision.get('frame_age_ms') is None:  # no frame receipt time
            continue
        received = decision['monotonic_s'] - decision['frame_age_ms'] / 1000
        policy = decision.get('queue_requested_monotonic_s')
        rows.append(dict(
            decision_id=ident, frame_receipt_s=received, detection_done_s=decision['monotonic_s'],
            policy_done_s=policy, dispatch_s=dispatch['monotonic_s'],
            receipt_to_detection_ms=decision['frame_age_ms'],
            detection_to_policy_ms=None if policy is None else (policy - decision['monotonic_s']) * 1000,
            policy_to_move_ms=None if policy is None else (dispatch['monotonic_s'] - policy) * 1000,
            inference_ms=decision.get('inference_ms'),
            receipt_to_move_ms=(dispatch['monotonic_s'] - received) * 1000))
    latencies = sorted(row['receipt_to_move_ms'] for row in rows)
    statuses = Counter(reply['reply'].get('status') for reply in replies if isinstance(reply.get('reply'), dict))
    reasons = Counter(reply['reply'].get('reason') for reply in replies
                      if isinstance(reply.get('reply'), dict) and reply['reply'].get('status') == 'ERROR')
    answered = statuses.get('ACCEPTED', 0) + statuses.get('ERROR', 0)
    unsent = Counter()
    # Count decisions that never sent a MOVE, by reason.
    for ident, decision in decisions.items():
        if ident not in dispatches:
            unsent[decision.get('timing_skipped') or skips.get(ident)
                   or ('queued_not_sent' if decision.get('queued') else 'not_queued')] += 1
    within = sum(value <= LIMIT_MS for value in latencies)
    in_frame = sum(value <= FRAME_MS for value in latencies)
    span = (rows[-1]['dispatch_s'] - rows[0]['dispatch_s']) if len(rows) > 1 else 0.
    total = stats(latencies)
    summary = dict(
        pass_rule=PASS_RULE, limit_ms=LIMIT_MS, decisions=len(decisions), dispatched=len(rows),
        not_dispatched=sum(unsent.values()), not_dispatched_by_reason=dict(unsent), seconds_spanned=span,
        median_ms=total.get('median_ms'), p95_ms=total.get('p95_ms'), p99_ms=total.get('p99_ms'),
        maximum_ms=total.get('maximum_ms'), mean_ms=total.get('mean_ms'),
        over_limit=len(latencies) - within, within_limit_percent=100 * within / len(latencies) if latencies else None,
        stages={key: stats(row[key] for row in rows) for key, _ in STAGES + (('inference_ms', ''),)},
        legacy_one_frame=dict(rule=LEGACY_RULE, limit_ms=FRAME_MS, over_limit=len(latencies) - in_frame,
                              within_limit_percent=100 * in_frame / len(latencies) if latencies else None),
        pico_replies=dict(statuses), rejections_by_reason=dict(reasons),
        rejection_rate_percent=100 * sum(reasons.values()) / answered if answered else None,
        run=run_info(events))
    return rows, summary


def headline(summary):
    """One-line K3a result summary for the run record."""
    if not summary['dispatched']:  # nothing to report
        return 'no traced dispatches in the log'
    text = ('{dispatched} MOVEs over {seconds_spanned:.0f} s ({not_dispatched} decisions sent nothing); '
            'receipt->MOVE median {median_ms:.2f} p95 {p95_ms:.2f} p99 {p99_ms:.2f} max {maximum_ms:.2f} ms; '
            '{within_limit_percent:.1f}% within 50 ms; Pico rejections {rejection_rate_percent:.1f}%').format(
                **dict(summary, rejection_rate_percent=summary['rejection_rate_percent'] or 0.))
    verdicts = summary.get('verdicts')
    if verdicts:  # append all three rule outcomes once graded
        text += '; p99 rule {}, every-MOVE rule {}, one-frame rule {}'.format(
            verdicts['p99']['status'], verdicts['strict']['status'], verdicts['legacy_one_frame']['status'])
    return text


def plot(directory, rows):
    """Save a latency histogram and a per-stage box plot for the run."""
    plt = pyplot()
    if plt is None or not rows:  # no matplotlib or no data
        return
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=(3, 2)))
    left.hist([row['receipt_to_move_ms'] for row in rows], bins=60, color='C0')
    left.axvline(LIMIT_MS, color='k', linestyle='--', linewidth=1, label='50 ms limit')
    left.set_xlabel('Frame receipt to MOVE written (ms)')
    left.set_ylabel('MOVEs')
    left.set_title('K3a Jetson latency ({} MOVEs)'.format(len(rows)))
    left.legend(loc='best', fontsize=8)
    short = ('Receipt to\ndetection', 'Detection\nto policy', 'Policy to\nMOVE')
    staged = [(name, [row[key] for row in rows if row[key] is not None])
              for name, (key, _) in zip(short, STAGES)]
    staged.append(('Total', [row['receipt_to_move_ms'] for row in rows]))
    right.boxplot([values for _, values in staged], whis=(1, 99), showfliers=False)
    right.set_xticklabels([label for label, _ in staged], fontsize=8)
    right.axhline(LIMIT_MS, color='k', linestyle='--', linewidth=1)
    right.set_ylabel('ms (whiskers p1-p99)')
    right.set_title('Where the time goes')
    save_figure(figure, Path(directory) / 'k3_jetson_latency_histogram.png')
    plt.close(figure)


def write_rows(directory, rows):
    """Write the per-MOVE rows to k3_jetson.csv."""
    with open_csv('k3_jetson', tuple(rows[0]) if rows else ('decision_id',), directory) as writer:
        for row in rows:  # one CSV row per MOVE
            writer.writerow(tuple(row.values()))


def verdicts(rows, summary, min_seconds):
    """All three K3a rules. p99 is the pass rule; strict and the one-frame rule are reported beside it."""
    def status(ok):
        """Grade one rule: invalid with no MOVEs, inconclusive if play was too short."""
        if not rows:  # no MOVEs measured
            return 'invalid'
        if summary['seconds_spanned'] < min_seconds:  # too little play
            return 'inconclusive'
        return 'pass' if ok else 'fail'

    return dict(
        p99=dict(rule=PASS_RULE, status=status(rows and summary['p99_ms'] <= LIMIT_MS)),
        strict=dict(rule=STRICT_RULE, status=status(summary['over_limit'] == 0)),
        legacy_one_frame=dict(rule=LEGACY_RULE, status=status(summary['legacy_one_frame']['over_limit'] == 0)))


def verdict(rows, summary, min_seconds):
    """The K3a pass/fail status: the p99 rule."""
    return verdicts(rows, summary, min_seconds)['p99']['status']


def main():
    """Analyze a runner log (or re-score a saved run), grade K3a, and save CSV and plots."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('log', type=Path, nargs='?', help='Runner JSONL from --trace-trajectories --log')
    parser.add_argument('--rescore', type=Path, metavar='RUN',
                        help='Re-analyze RUN/runner.jsonl in place (--notes goes to the manifest)')
    parser.add_argument('--min-seconds', type=float, default=60.)
    add_run_arguments(parser)
    args = parser.parse_args()
    # Re-score an existing run in place, or start a new run from a log.
    if args.rescore:
        directory = args.rescore
        if not read_meta(directory):  # not a run folder
            parser.error('{} is not a benchmark run folder'.format(directory))
        rows, summary = analyze(read_events(directory / 'runner.jsonl'))
        if (directory / 'k3_jetson.csv').exists():  # rewritten below
            (directory / 'k3_jetson.csv').unlink()  # derived; runner.jsonl is the raw data
    elif args.log:
        rows, summary = analyze(read_events(args.log))
        directory = open_run(args, 'k3-jetson', source_log=str(args.log.resolve()))
        shutil.copy2(str(args.log), str(directory / 'runner.jsonl'))
    else:
        parser.error('give a runner log, or --rescore RUN')
    write_rows(directory, rows)
    summary['verdicts'] = verdicts(rows, summary, args.min_seconds)
    summary['strict_rule'] = STRICT_RULE
    summary['strict_status'] = summary['verdicts']['strict']['status']
    status = summary['verdicts']['p99']['status']
    finish_run(directory, summary, status, headline(summary), notes=(args.notes or None) if args.rescore else None)
    plot(directory, rows)
    return 0 if status == 'pass' else 2


if __name__ == '__main__':  # run as a script
    sys.exit(main())

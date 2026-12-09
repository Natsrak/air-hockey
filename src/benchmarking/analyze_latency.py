"""Compare planned and step-count-derived arrival on the Pico clock."""
import argparse
import csv
import math
from pathlib import Path
import statistics


def read_timings(path):
    """Read move labels and predicted/observed Pico arrival times (ms) from a CSV."""
    required = {'move', 'predicted_arrival_ms', 'pico_arrival_ms'}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        # Older runs predate the firmware's arrival timing columns.
        if not required <= set(reader.fieldnames or ()):
            raise ValueError(f'{path.name} has no Pico arrival timings. Collect a run with the updated firmware.')
        moves, predicted, observed = [], [], []
        # One row per completed move.
        for row in reader:
            try:
                estimate = float(row['predicted_arrival_ms'])
                done = float(row['pico_arrival_ms'])
                # Reject unlabeled moves and non-positive or non-finite durations.
                if not row['move'] or not all(math.isfinite(t) and t > 0 for t in (estimate, done)):
                    raise ValueError
            except (TypeError, ValueError):
                raise ValueError(f'{path.name}, line {reader.line_num}: invalid move or duration') from None
            moves.append(row['move'])
            predicted.append(estimate)
            observed.append(done)
    if not moves:  # nothing to analyze
        raise ValueError(f'{path.name} contains no completed moves')
    return moves, predicted, observed


def plot_timings(path, moves, predicted, observed, differences):
    """Plot predicted vs observed durations and their difference per move to a PNG."""
    import matplotlib

    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    steps = list(range(1, len(moves) + 1))
    ink, blue, orange = '#18273a', '#176c99', '#a34e16'
    width = max(9, len(moves) * .53 + 1)
    figure, (duration, error) = plt.subplots(
        2, 1, figsize=(width, 6.5), sharex=True, gridspec_kw={'height_ratios': [3, 2]}
    )
    figure.subplots_adjust(left=.11, right=.97, bottom=.19, top=.83, hspace=.35)
    figure.text(.11, .94, 'Paddle move timing', fontsize=20, fontweight='bold', color=ink)
    figure.text(.11, .89, 'Planned and step-count arrival measured from MOVE receipt on the Pico',
                fontsize=10, color='#475970')

    duration.plot(steps, predicted, linestyle='--', marker='o', markersize=4,
                  color=blue, label='Pico prediction')
    duration.plot(steps, observed, marker='s', markersize=4, color=orange,
                  label='Pico step-count arrival')
    duration.set_ylabel('Duration (ms)')
    duration.legend(frameon=False, fontsize=9, ncol=2, loc='upper left')
    duration.margins(y=.22)

    error.bar(steps, differences, width=.58,
              color=[orange if delta >= 0 else blue for delta in differences])
    error.axhline(0, color='#607186', linewidth=1, zorder=3)
    error.set_ylabel('Observed − predicted (ms)')
    error.set_xlabel('Move in benchmark order', labelpad=10)
    error.set_xticks(steps)
    error.set_xticklabels([f'{i:02d}  {move.replace("->", "→")}'
                           for i, move in enumerate(moves, 1)], rotation=45, ha='right')
    error.set_xlim(.45, len(moves) + .55)
    # Shared minimal styling for both panels.
    for axis in (duration, error):
        axis.set_axisbelow(True)
        axis.grid(axis='y', color='#dfe6ee', linewidth=.8)
        axis.tick_params(axis='both', length=0, colors=ink, pad=5)
        for spine in axis.spines.values():  # hide the frame
            spine.set_visible(False)
    try:
        figure.savefig(path, dpi=300, facecolor='white')
    finally:
        plt.close(figure)


def main():
    """Summarize arrival-time error, write the plot and summary CSV, print stats."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv_file', type=Path, help='Movement benchmark CSV to analyze')
    args = parser.parse_args()
    path = args.csv_file
    plot_path = path.with_name(f'{path.stem}_latency.png')
    summary_path = path.with_name(f'{path.stem}_latency_summary.csv')
    try:
        moves, predicted, observed = read_timings(path)
        differences = [done - estimate for estimate, done in zip(predicted, observed)]
        stats = (
            ('Mean predicted duration (ms)', statistics.mean(predicted)),
            ('Mean observed duration (ms)', statistics.mean(observed)),
            ('Mean signed difference (ms)', statistics.mean(differences)),
            ('Median signed difference (ms)', statistics.median(differences)),
            ('Sample standard deviation (ms)', statistics.stdev(differences) if len(moves) > 1 else None),
            ('Minimum signed difference (ms)', min(differences)),
            ('Maximum signed difference (ms)', max(differences)),
            ('Mean absolute difference (ms)', statistics.mean(map(abs, differences))),
            ('Moves observed later than predicted', sum(delta > 0 for delta in differences)),
        )
        plot_timings(plot_path, moves, predicted, observed, differences)
        with summary_path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(('metric', 'value'))
            writer.writerow(('Moves', len(moves)))
            writer.writerows(stats)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f'{error}\n')

    print(f'{len(moves)} moves')
    # Print each statistic as an aligned table row.
    for label, value in stats:
        formatted = '—' if value is None else str(value) if isinstance(value, int) else f'{value:.3f}'
        print(f'{label:<37} {formatted:>8}')
    print(f'Plot: {plot_path}\nSummary: {summary_path}')


if __name__ == '__main__':  # run as a script
    main()

"""Plot signed X and Y offsets from a movement benchmark CSV."""
import argparse
import csv
import math
from pathlib import Path
import statistics

METRICS = (
    'mean_offset_mm', 'median_offset_mm', 'sample_std_dev_mm',
    'mean_absolute_offset_mm', 'rms_offset_mm', 'max_absolute_offset_mm',
)


def read_offsets(path):
    """Read move labels and signed X/Y endpoint offsets (mm) from a CSV."""
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = ('offset_x_mm', 'offset_y_mm')
        fields = set(reader.fieldnames or ())
        if not set(columns) <= fields:  # older CSVs name them error_*_mm
            columns = ('error_x_mm', 'error_y_mm')
        if not {'move', *columns} <= fields:  # neither naming present
            raise ValueError(f'{path.name} needs a move column and signed X and Y offset columns')
        moves, x_offsets, y_offsets = [], [], []
        # One row per completed move.
        for row in reader:
            try:
                x, y = (float(row[column]) for column in columns)
                # Reject unlabeled moves and non-finite offsets.
                if not row['move'] or not all(math.isfinite(value) for value in (x, y)):
                    raise ValueError
            except (TypeError, ValueError):
                raise ValueError(f'{path.name}, line {reader.line_num}: invalid move or offset') from None
            moves.append(row['move'])
            x_offsets.append(x)
            y_offsets.append(y)
    if not moves:  # nothing to analyze
        raise ValueError(f'{path.name} contains no completed moves')
    return moves, x_offsets, y_offsets


def summarize(values):
    """Return the METRICS statistics for one axis's offsets."""
    return (
        statistics.mean(values),
        statistics.median(values),
        statistics.stdev(values) if len(values) > 1 else None,
        statistics.mean(map(abs, values)),
        math.sqrt(statistics.mean(value ** 2 for value in values)),
        max(map(abs, values)),
    )


def plot_offsets(path, moves, x_offsets, y_offsets):
    """Plot per-move X and Y offsets side by side as lollipop charts to a PNG."""
    import matplotlib

    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    steps = range(len(moves))
    limit = max(1, max(map(abs, x_offsets + y_offsets))) * 1.18
    height = max(4.6, len(moves) * .29 + 1.6)
    figure, axes = plt.subplots(1, 2, figsize=(9, height), sharey=True, sharex=True)
    figure.subplots_adjust(left=.22, right=.96, top=1 - .78 / height,
                           bottom=.59 / height, wspace=.25)
    figure.text(.22, 1 - .24 / height, 'Paddle endpoint offsets',
                fontsize=19, fontweight='bold', color='#18273a', va='top')
    # Draw one panel per axis on a shared symmetric scale.
    for axis, label, values, color in zip(
        axes, ('X offset', 'Y offset'), (x_offsets, y_offsets), ('#176c99', '#a34e16')
    ):
        axis.set_title(label, loc='left', color=color, fontweight='bold', pad=9)
        axis.set_axisbelow(True)
        axis.grid(axis='x', color='#dfe6ee', linewidth=.8)
        axis.axvline(0, color='#607186', linewidth=1)
        axis.hlines(steps, 0, values, color=color, alpha=.6, linewidth=2)
        axis.scatter(values, list(steps), color=color, s=26, zorder=3)
        axis.set_xlim(-limit, limit)
        axis.set_xlabel('Signed offset (mm)', color='#344358')
        axis.tick_params(axis='both', length=0, colors='#344358', pad=6)
        for spine in axis.spines.values():  # hide the frame
            spine.set_visible(False)
    axes[0].set_yticks(list(steps))
    axes[0].set_yticklabels([f'{i:02d}  {move.replace("->", " → ")}'
                             for i, move in enumerate(moves, 1)])
    axes[0].set_ylim(len(moves) - .45, -.55)
    try:
        figure.savefig(path, dpi=300, facecolor='white')
    finally:
        plt.close(figure)


def main():
    """Summarize X/Y endpoint offsets, write the plot and summary CSV, print stats."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv_file', type=Path, help='Movement benchmark CSV to analyze')
    args = parser.parse_args()
    path = args.csv_file
    plot_path = path.with_name(f'{path.stem}_offsets.png')
    summary_path = path.with_name(f'{path.stem}_summary.csv')
    try:
        moves, x_offsets, y_offsets = read_offsets(path)
        summary = [(axis, summarize(values))
                   for axis, values in (('X', x_offsets), ('Y', y_offsets))]
        plot_offsets(plot_path, moves, x_offsets, y_offsets)
        with summary_path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(('axis', 'samples', *METRICS))
            for axis, stats in summary:  # one summary row per axis
                writer.writerow((axis, len(moves), *stats))
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f'{error}\n')

    print(f'{len(moves)} moves')
    print(f'{"Statistic (mm)":<28} {"X":>10} {"Y":>10}')
    # Print each metric with its X and Y values side by side.
    for name, values in zip(METRICS, zip(*(stats for _, stats in summary))):
        x, y = ('—' if value is None else f'{value:.3f}' for value in values)
        label = name.rsplit('_', 1)[0].replace('_', ' ')
        print(f'{label:<28} {x:>10} {y:>10}')
    print(f'Plot: {plot_path}\nSummary: {summary_path}')


if __name__ == '__main__':  # run as a script
    main()

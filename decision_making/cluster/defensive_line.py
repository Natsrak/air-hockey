"""Compare two scripted defensive lines on paired incoming feeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

from .defensive_imitation import panel, run, summaries
from .timed_reward_study import write

DEPTHS = (.133445, .0667225)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    feeds = [row for row in panel(905110000, 300) if row['scenario'] != 'slow']
    results = {}
    with ProcessPoolExecutor(8, mp_context=mp.get_context('spawn')) as pool:
        for depth in DEPTHS:
            rows = summaries(run(pool, args.checkpoint, [dict(row, defense_y=depth) for row in feeds], teach=True))
            results[str(depth)] = rows
            for scenario in ('straight', 'bank'):
                group = [row for row in rows if row['scenario'] == scenario]
                print(depth, scenario, len(group), {key: sum(row[key] for row in group)
                      for key in ('clear', 'conceded', 'rejected', 'commands', 'skipped')}, flush=True)
    write(args.output, results)


if __name__ == '__main__':
    main()

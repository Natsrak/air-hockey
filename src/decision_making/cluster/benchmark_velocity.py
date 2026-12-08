# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Measure complete training runs before freezing campaign resources."""
import argparse
import copy
import os
from pathlib import Path
import subprocess
import sys
import time
from .experiments import read, write


def run(config_dir, output, cpus, steps=20480, episodes=10):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    campaign = read(Path(config_dir)/'campaign.json')
    results = []
    for kind in ('interception', 'return', 'match'):
        cfg = copy.deepcopy(campaign[kind]['config'])
        cfg['execution'] = dict(rollout_workers=1 if cpus == 1 else cpus//2,
                                evaluation_workers=cpus)
        cfg['training'].update(total_steps=steps, evaluation_episodes=episodes)
        path = output/(kind+'.json')
        write(path, cfg)
        started = time.perf_counter()
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        subprocess.run([sys.executable, '-m', 'decision_making.rl.train_ppo', '--config', str(path),
                        '--device', 'cpu', '--output-root', str(output/kind)], check=True, env=env)
        elapsed = time.perf_counter()-started
        summary = read(next((output/kind).glob('*/summary.json')))
        metrics = next((output/kind).glob('*/metrics.csv'))
        results.append(dict(stage=kind, wall_seconds=elapsed, cpu_hours=elapsed*cpus/3600,
                            summary=summary, learning_curve=str(metrics.resolve())))
    report = dict(cpus=cpus, steps=steps, episodes=episodes, results=results,
                  wall_seconds=sum(r['wall_seconds'] for r in results))
    write(output/'benchmark.json', report)
    return report


def select(config_dir, reports, output):
    rows = [read(p) for p in reports]
    if len({(r['steps'],r['episodes']) for r in rows}) != 1:
        raise ValueError('Benchmark budgets must match')
    fastest = min(r['wall_seconds'] for r in rows)
    chosen = min((r for r in rows if r['wall_seconds'] <= fastest*1.1), key=lambda r:r['cpus'])
    c = read(Path(config_dir)/'campaign.json')
    cpus = chosen['cpus']
    for kind in ('interception','return','match'):
        c[kind]['config']['execution'] = dict(rollout_workers=max(1,cpus//2), evaluation_workers=cpus)
    c['slurm']['cpus'] = max(2, cpus)
    if c.get('parallel_trials', False):
        c['slurm']['concurrency'] = 0
    if Path(output).exists():
        raise FileExistsError(output)
    write(output, c)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cpus', type=int, choices=[1,2,4,8])
    parser.add_argument('--steps', type=int, default=20480)
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--select', type=Path, nargs='+')
    a = parser.parse_args()
    if a.select:
        print(select(a.config_dir, a.select, a.output))
    elif a.cpus:
        print(run(a.config_dir,a.output,a.cpus,a.steps,a.episodes))
    else:
        parser.error('Specify --cpus or --select')

if __name__ == '__main__':
    main()

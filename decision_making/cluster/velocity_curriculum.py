"""Generate an independent compact XY/arrival-velocity campaign."""
import argparse
import copy
import json
from pathlib import Path
from .experiments import REPO, read, write
from .hardware_curriculum import build_campaign
from .match_campaign import resolve_match
from decision_making.rl.train_ppo import _resolve_config


def generate(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    c = build_campaign([[.059864,.603076],[.060245,.634445]], .002, with_matches=True)
    space = read(REPO/'decision_making/cluster/search_space.json')
    space['ppo.rollout_steps']['choices'] = [2048]
    for kind in ('interception', 'return'):
        cfg = c[kind]['config']
        cfg['interface_version'] = 5
        cfg['environment_kwargs']['action_mode'] = 'xy_velocity'
        cfg['environment_kwargs']['limits'].update(max_speed=1.5, max_acceleration=7., max_acceleration_x=7., max_acceleration_y=7.)
        cfg['execution'] = dict(rollout_workers=1, evaluation_workers=1)
        cfg['training'].update(evaluate_every_updates=10, checkpoint_every_updates=25)
        cfg['ppo']['rollout_steps'] = 2048
        c[kind]['config'] = _resolve_config(cfg)
        c[kind]['space'] = copy.deepcopy(space)
    c['parallel_trials'] = True
    c['slurm']['concurrency'] = 0  # Let Slurm schedule every independent array task.
    resolve_match(c)
    output.mkdir(parents=True)
    write(output/'campaign.json', c)
    for kind in ('interception', 'return', 'match'):
        cfg = c[kind]['config']
        write(output/(kind+'.json'), cfg)
        smoke = copy.deepcopy(cfg)
        smoke['training'].update(total_steps=10000, evaluation_episodes=10)
        write(output/(kind+'_smoke.json'), smoke)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=REPO/'decision_making/runs/xy_velocity_v1_config')
    args = parser.parse_args()
    print(generate(args.output_dir))

if __name__ == '__main__':
    main()

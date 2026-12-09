# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Generate an independent compact XY/arrival-velocity campaign."""
import argparse
import copy
import json
from pathlib import Path
from .experiments import REPO, read, write
from .hardware_curriculum import build_campaign
from .match_campaign import resolve_match
from decision_making.rl.train_ppo import _resolve_config


def generate(output, curriculum=False):
    """Write a campaign whose interception and return stages command XY velocity at the gantry's limits."""
    output = Path(output)
    if output.exists():  # never overwrite
        raise FileExistsError(output)
    c = build_campaign([[.059864,.603076],[.060245,.634445]], .002, with_matches=True)
    space = read(REPO/'decision_making/cluster/search_space.json')
    space['ppo.rollout_steps']['choices'] = [2048]
    # Switch the interception and return stages to velocity actions
    for kind in ('interception', 'return'):
        cfg = c[kind]['config']
        cfg['interface_version'] = 5
        cfg['environment_kwargs']['action_mode'] = 'xy_velocity'
        from dataclasses import asdict
        from decision_making.physics.gantry_motion import MotionLimits
        cfg['environment_kwargs']['limits'].update({k:v for k,v in asdict(MotionLimits()).items() if k.startswith('max_')})
        cfg['execution'] = dict(rollout_workers=4 if curriculum else 1, evaluation_workers=8 if curriculum else 1)
        if curriculum:  # v2 adds the stationary/slow curriculum
            from decision_making.rl.curriculum import preset
            cfg['curriculum'] = preset(cfg['environment'], cfg['training']['total_steps'])
        cfg['training'].update(evaluate_every_updates=10, checkpoint_every_updates=25)
        cfg['ppo']['rollout_steps'] = 2048
        c[kind]['config'] = _resolve_config(cfg)
        c[kind]['space'] = copy.deepcopy(space)
    c['parallel_trials'] = True
    c['slurm']['concurrency'] = 0  # Let Slurm schedule every independent array task.
    # Curriculum runs get more CPUs and a longer pilot
    if curriculum:
        c['slurm']['cpus'] = 8
        c['pilot_steps'] = 20480
    resolve_match(c)
    output.mkdir(parents=True)
    write(output/'campaign.json', c)
    # Write each stage's config plus a short smoke-test variant
    for kind in ('interception', 'return', 'match'):
        cfg = c[kind]['config']
        write(output/(kind+'.json'), cfg)
        smoke = copy.deepcopy(cfg)
        smoke['training'].update(total_steps=20480 if curriculum else 10000, evaluation_episodes=10)
        if 'curriculum' in smoke:  # keep the curriculum schedule matched to the smoke budget
            smoke['curriculum']['reference_steps'] = smoke['training']['total_steps']
        write(output/(kind+'_smoke.json'), smoke)
    return output


def main():
    """Parse arguments and generate the v1 or v2 campaign."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--curriculum', action='store_true', help='Generate the v2 stationary/slow curriculum')
    args = parser.parse_args()
    output = args.output_dir or REPO/('decision_making/runs/xy_velocity_v2_config' if args.curriculum else 'decision_making/runs/xy_velocity_v1_config')
    print(generate(output, curriculum=args.curriculum))

# Run as a script
if __name__ == '__main__':
    main()

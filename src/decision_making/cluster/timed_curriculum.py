# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Generate matched v2 four-output and learned-arrival-time campaigns."""
import argparse
import copy
from pathlib import Path
from .velocity_curriculum import generate as generate_velocity
from .experiments import read, write
from decision_making.rl.train_ppo import _resolve_config


def generate(output, timed=True, arrival_time_range_s=(.02, 1.), *, depth=2, width=64):
    """Build a velocity-curriculum campaign with a fixed network size and, if timed, learned arrival times."""
    # Only the depths and widths the study compares
    if type(depth) is not int or depth not in (2, 3, 4):
        raise ValueError('depth must be 2, 3 or 4')
    if type(width) is not int or width not in (64, 128):
        raise ValueError('width must be 64 or 128')
    output = generate_velocity(output, curriculum=True)
    campaign = read(output/'campaign.json')
    # Fresh final-test seeds: earlier v1/v2 results may inform this experiment.
    campaign['evaluation']['test']['seed_start'] = 50000
    # Apply the shared network and action interface to every stage
    for kind in ('interception', 'return', 'match'):
        stage = campaign[kind]
        cfg = stage['config']
        cfg['network']['hidden_sizes'] = [width] * depth
        stage['space']['network.hidden_sizes'] = dict(type='categorical', choices=[[width] * depth])
        if timed:  # timed arm commands velocity plus arrival time
            cfg['interface_version'] = 6
            cfg['environment_kwargs'].update(action_mode='xy_velocity_time',
                                             arrival_time_range_s=list(arrival_time_range_s))
        stage['config'] = _resolve_config(cfg)
        write(output/(kind+'.json'), stage['config'])
        smoke = copy.deepcopy(stage['config'])
        smoke['training'].update(total_steps=20480, evaluation_episodes=10)
        if 'curriculum' in smoke:  # shrink the curriculum to the smoke budget
            smoke['curriculum']['reference_steps'] = 20480
        write(output/(kind+'_smoke.json'), smoke)
    write(output/'campaign.json', campaign)
    return output


def main():
    """Parse arguments and generate one campaign."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--arrival-time-range-s', nargs=2, type=float, default=[.02, 1.])
    parser.add_argument('--depth', type=int, choices=(2,3,4), default=2)
    parser.add_argument('--width', type=int, choices=(64,128), default=64)
    args = parser.parse_args()
    print(generate(args.output_dir, not args.baseline, args.arrival_time_range_s, depth=args.depth, width=args.width))


# Run as a script
if __name__ == '__main__':
    main()

# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Generate a fixed-architecture, deeper velocity-v2 campaign."""
import argparse
import copy
from pathlib import Path

from .experiments import read, write
from .velocity_curriculum import generate as generate_velocity
from decision_making.rl.train_ppo import _resolve_config


def generate(output, depth, width):
    """Write a velocity-v2 curriculum campaign with every stage's network fixed to depth x width."""
    # Only the studied network shapes are allowed
    if type(depth) is not int or depth not in (3, 4):
        raise ValueError('depth must be 3 or 4')
    if type(width) is not int or width not in (64, 128):
        raise ValueError('width must be 64 or 128')
    output = generate_velocity(Path(output), curriculum=True)
    campaign = read(output / 'campaign.json')
    # Pin the network in each stage's config and search space, and write a smoke config
    for kind in ('interception', 'return', 'match'):
        stage = campaign[kind]
        stage['config']['network']['hidden_sizes'] = [width] * depth
        stage['space']['network.hidden_sizes'] = dict(
            type='categorical', choices=[[width] * depth])
        stage['config'] = _resolve_config(stage['config'])
        write(output / (kind + '.json'), stage['config'])
        smoke = copy.deepcopy(stage['config'])
        smoke['training'].update(total_steps=20480, evaluation_episodes=10)
        # Shrink the curriculum to the smoke run's length
        if 'curriculum' in smoke:
            smoke['curriculum']['reference_steps'] = 20480
        write(output / (kind + '_smoke.json'), smoke)
    write(output / 'campaign.json', campaign)
    return output


def main():
    """Parse the CLI and generate the campaign."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--depth', type=int, choices=(3, 4), required=True)
    parser.add_argument('--width', type=int, choices=(64, 128), required=True)
    args = parser.parse_args()
    print(generate(args.output_dir, args.depth, args.width))


# Run as a script
if __name__ == '__main__':
    main()

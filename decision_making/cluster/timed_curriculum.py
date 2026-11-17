"""Generate matched v2 four-output and learned-arrival-time campaigns."""
import argparse
import copy
from pathlib import Path
from .velocity_curriculum import generate as generate_velocity
from .experiments import read, write
from decision_making.rl.train_ppo import _resolve_config


def generate(output, timed=True, arrival_time_range_s=(.02, 1.)):
    output = generate_velocity(output, curriculum=True)
    campaign = read(output/'campaign.json')
    # Fresh final-test seeds: earlier v1/v2 results may inform this experiment.
    campaign['evaluation']['test']['seed_start'] = 50000
    for kind in ('interception', 'return', 'match'):
        stage = campaign[kind]
        cfg = stage['config']
        cfg['network']['hidden_sizes'] = [64, 64]
        stage['space']['network.hidden_sizes'] = dict(type='categorical', choices=[[64, 64]])
        if timed:
            cfg['interface_version'] = 6
            cfg['environment_kwargs'].update(action_mode='xy_velocity_time',
                                             arrival_time_range_s=list(arrival_time_range_s))
        stage['config'] = _resolve_config(cfg)
        write(output/(kind+'.json'), stage['config'])
        smoke = copy.deepcopy(stage['config'])
        smoke['training'].update(total_steps=20480, evaluation_episodes=10)
        if 'curriculum' in smoke:
            smoke['curriculum']['reference_steps'] = 20480
        write(output/(kind+'_smoke.json'), smoke)
    write(output/'campaign.json', campaign)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--arrival-time-range-s', nargs=2, type=float, default=[.02, 1.])
    args = parser.parse_args()
    print(generate(args.output_dir, not args.baseline, args.arrival_time_range_s))


if __name__ == '__main__':
    main()

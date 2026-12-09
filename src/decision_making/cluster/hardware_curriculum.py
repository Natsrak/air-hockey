# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Materialize hardware curriculum presets only after explicit workspace input."""
import argparse
import copy
import json
from pathlib import Path

from .experiments import REPO, read
from decision_making.rl.train_ppo import _resolve_config, make_env


def build_campaign(bounds, margin, preset='compact', with_matches=False):
    """Build a campaign whose stages train inside the measured gantry workspace."""
    from decision_making.rl.hardware_scenarios import operating_bounds
    workspace = dict(bounds_m=bounds, margin_m=margin)
    operating_bounds(workspace)
    c = read(REPO/'decision_making/cluster/campaign.json')
    # Apply the workspace and hardware scenario mix to each stage, then check it builds
    for kind in ('interception', 'return'):
        item = c[kind]
        config = read(REPO/item['config'])
        config['environment_kwargs'].update(workspace=copy.deepcopy(workspace),
            scenario_mixture=({'ordinary': 4/7, 'fast': 3/7} if kind == 'interception' else
                              {'ordinary': .4, 'fast': .3, 'possession': .2, 'recovery': .1}),
            episode_seconds=3. if kind == 'interception' else 10.)
        config['early_stopping']['enabled'] = False
        item['config'] = _resolve_config(config)
        env = make_env(item['config'])
        env.close()
    # Compact preset shrinks searches and pools to a single winner
    if preset == 'compact':
        c['interception'].update(search_trials=2, top_k=1)
        c['interception']['selection'].update(min_size=1, max_size=1)
        c['return'].update(search_trials=2, scratch_trials=1, top_k=1, scratch_top_k=1)
        c['return']['selection'].update(min_size=1, max_size=2)
    elif preset != 'full':
        raise ValueError('preset must be compact or full')
    # Optionally add the match stages
    if with_matches:
        c['match'] = True
    return c


def main():
    """Parse workspace bounds in mm and write the campaign plus smoke configs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bounds-mm', type=float, nargs=4, required=True,
                        metavar=('XMIN', 'XMAX', 'YMIN', 'YMAX'))
    parser.add_argument('--margin-mm', type=float, required=True)
    parser.add_argument('--preset', choices=['compact', 'full'], default='compact')
    parser.add_argument('--with-matches', action='store_true')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    x0, x1, y0, y1 = [v/1000 for v in args.bounds_mm]
    c = build_campaign([[x0, x1], [y0, y1]], args.margin_mm/1000, args.preset, args.with_matches)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    artifacts = {'campaign.json': c}
    # Each stage gets a full config and a 10k-step smoke config
    for kind in ('interception', 'return'):
        config = copy.deepcopy(c[kind]['config'])
        artifacts[kind+'.json'] = config
        smoke = copy.deepcopy(config)
        smoke['training'].update(total_steps=10000, evaluation_episodes=10, evaluate_every_updates=1)
        artifacts[kind+'_smoke.json'] = smoke
    # Write every generated file
    for name, value in artifacts.items():
        (args.output_dir/name).write_text(json.dumps(value, indent=2)+'\n')
    print(args.output_dir/'campaign.json')


# Run as a script
if __name__ == '__main__':
    main()

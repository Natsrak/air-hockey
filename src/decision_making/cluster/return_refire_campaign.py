# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Matched transfer campaign for standard and scripted-refire return drills."""
import argparse
import copy
from collections import Counter
from pathlib import Path

import numpy as np

from . import return_aim_campaign as paired
from .experiments import checksum, digest, initialization, read, source_config, write
from decision_making.rl.return_2d_env import REFIRE_METRIC_FIELDS


WORKFLOW = 'return-refire'
FINALISTS = paired.BUNDLE.parent / 'return_curriculum_and_near_miss_held_out_top5_20261124'
ARMS = ('control', 'refire')
DRILLS = ('refire', 'standard')


def configuration(bundles, finalists, smoke):
    campaign = paired.configuration(bundles, scoring=True, smoke=smoke)
    campaign['workflow']['type'] = WORKFLOW
    campaign['confirmation_seeds'] = [20261221, 20261222, 20261223]
    campaign['evaluation'].update(
        development=dict(seed_start=94_000_000, episodes=10 if smoke else 100),
        validation=dict(seed_start=94_010_000, episodes=300),
        test=dict(seed_start=94_020_000, episodes=600),
        standard_validation=dict(seed_start=94_030_000, episodes=300),
        standard_test=dict(seed_start=94_040_000, episodes=600))
    for parent in campaign['parents']:
        parent['label'] = 'aim-experiment/' + parent['label']
        parent['cohort'] = 'original'
        parent['initialization']['diagnostic_seed_start'] = 94_050_000
    for model in read(finalists / 'manifest.json')['models']:
        init = initialization(finalists / model['checkpoint'], reset_exploration=True)
        if init['source_sha256'] != model['sha256']:
            raise ValueError(f"Finalist checksum mismatch: {model['label']}")
        init['diagnostic_seed_start'] = 94_050_000
        label = f"{model['campaign']}/{model['policy']}"
        campaign['parents'].append(dict(label=label, cohort='finalist', initialization=init))
    if (Counter(p['cohort'] for p in campaign['parents']) != {'original': 9, 'finalist': 5}
            or len({p['initialization']['source_sha256'] for p in campaign['parents']}) != 14
            or len({p['label'] for p in campaign['parents']}) != 14):
        raise ValueError('Expected nine original parents and five distinct finalists')
    return campaign


def resolve(campaign):
    from contextlib import closing
    from decision_making.rl.train_ppo import _resolve_config, make_env
    from decision_making.rl.transfer import select_adapter
    from .experiments import code_fingerprint

    common = None
    development = campaign['evaluation']['development']
    for parent in campaign['parents']:
        saved = _resolve_config(source_config(parent['initialization']), checkpoint=True)
        config = copy.deepcopy(saved)
        if config['environment'] != 'return_2d' or config['interface_version'] != 4:
            raise ValueError('Refire requires a native XY return actor')
        kw = config['environment_kwargs']
        if kw.get('return_profile') != 'back_wall_v1' or kw['defense_y'] != .1:
            raise ValueError('Refire requires the 100 mm back-wall return drill')
        config.pop('curriculum', None)
        kw.pop('near_miss_bonus', None)
        kw.update(aim_bonus=0., rejection_penalty_per_second=.7, refire=False, episode_seconds=6.)
        config['training'].update(total_steps=16 if campaign['workflow']['smoke_only'] else 1_000_000,
                                  evaluation_seed_start=development['seed_start'],
                                  evaluation_episodes=development['episodes'], diagnostics=True)
        config['early_stopping']['enabled'] = False
        config = _resolve_config(config)
        with closing(make_env(saved)) as source, closing(make_env(config)) as target:
            _, adapter = select_adapter(saved, config)
            adapter(saved, config, source, target)
        if common is None:
            common = copy.deepcopy(config)
        elif kw != common['environment_kwargs']:
            raise ValueError('Refire parents must share standard feed and physics settings')
        parent.update(config=config, hidden_sizes=config['network']['hidden_sizes'])
    campaign.update(config=common, code_fingerprint=code_fingerprint())
    return campaign


def _config_for(config, drill):
    result = copy.deepcopy(config)
    enabled = drill == 'refire'
    result['environment_kwargs'].update(refire=enabled, episode_seconds=12. if enabled else 6.)
    return result


def build_tasks(campaign, root, stage):
    from .campaign import stage_result

    parents, seeds = campaign['parents'], campaign['confirmation_seeds']
    smoke = campaign['workflow']['smoke_only']
    if smoke:
        if stage != 'pilot':
            raise ValueError('Smoke mode only runs the pilot')
        parents, seeds = parents[:1], seeds[:1]
    if stage in ('pilot', 'return-confirm'):
        return [
            dict(kind='train', config=dict(_config_for(parent['config'], arm), seed=seed),
                 evaluation_config=_config_for(campaign['config'], 'refire'),
                 initialization=parent['initialization'], condition=arm,
                 pair_id=parent['label'], recipe_id=f"{parent['label']}/{arm}",
                 verify_refire=smoke and arm == 'refire')
            for parent in parents for seed in seeds for arm in ARMS]
    if stage == 'validation':
        candidates = stage_result(root, 'return-confirm')['candidates']
    elif stage == 'test':
        candidates = list(stage_result(root, 'validation')['candidates'])
        candidates.extend(dict(id=parent['label'] + '/frozen', condition='original',
                               pair_id=parent['label'], checkpoint=parent['initialization']['source'],
                               checkpoint_sha256=parent['initialization']['source_sha256']) for parent in parents)
    else:
        raise ValueError(f'Unsupported refire stage: {stage}')
    return [
        dict(kind='evaluate', config=_config_for(campaign['config'], drill), probes=False,
             suite=campaign['evaluation'][stage if drill == 'refire' else 'standard_' + stage],
             candidates=[dict(candidate, drill=drill)])
        for drill in DRILLS for candidate in candidates]


def verify_refire(config):
    """Check an actual wall impact and refire in the treatment pilot allocation."""
    from contextlib import closing
    from decision_making.rl.train_ppo import make_env

    with closing(make_env(config)) as env:
        env.reset(seed=config['seed'])
        env.contacted = env.rally_contacted = True
        env._spawn_puck((.16, env.refire_y - .001), (0., 1.))
        hold = 2 * (env._center() - env.bounds[:, 0]) / np.diff(env.bounds)[:, 0] - 1
        for _ in range(20):
            obs, reward, terminated, truncated, info = env.step(hold)
            if terminated or truncated:
                raise ValueError('Refire pilot ended before relaunch')
            if info['refire_count']:
                s = info['state']
                velocity = np.array([s['puck_vx'], s['puck_vy']])
                direction = env.robot_goal - [s['puck_x'], s['puck_y']]
                if (not np.isclose(s['puck_x'], .16) or not np.isclose(s['puck_y'], 1.258)
                        or not np.allclose(velocity, direction / np.linalg.norm(direction))
                        or not np.allclose(obs[2:4], 0.) or reward != 0. or s['time'] <= 0.):
                    raise ValueError('Refire pilot produced an invalid launch')
                return
        raise ValueError('Refire pilot did not detect the opponent wall')


def _summarize(rows):
    from statistics import mean

    keys = paired.METRICS + REFIRE_METRIC_FIELDS

    def average(values):
        return {key: mean(value[key] for value in values) for key in keys}

    return dict(metrics=average(rows), by_shot={
        shot: average([row['by_shot'][shot] for row in rows]) for shot in rows[0]['by_shot']})


def _compare(campaign, candidates, *, stage):
    recipes, pairs = [], []
    seeds = campaign['confirmation_seeds']
    keys = paired.METRICS + REFIRE_METRIC_FIELDS

    def difference(a, b):
        return {key: a[key] - b[key] for key in keys}

    originals = [item for item in candidates if item['condition'] == 'original']
    if stage == 'test' and Counter(c['pair_id'] for c in originals) != {p['label']: 1 for p in campaign['parents']}:
        raise ValueError('Expected all 14 frozen parent evaluations')
    for parent in campaign['parents']:
        label = parent['label']
        arms = {}
        for arm in ARMS:
            group = [c for c in candidates if c['pair_id'] == label and c['condition'] == arm]
            if sorted(c['seed'] for c in group) != seeds:
                raise ValueError(f'Expected the three matched seeds for {label}/{arm}')
            arms[arm] = {c['seed']: c['validation'] for c in group}
            recipes.append(dict(pair_id=label, condition=arm, cohort=parent['cohort'],
                                recipe_id=group[0]['recipe_id'], **_summarize(list(arms[arm].values()))))
        by_seed = {}
        for seed in seeds:
            a, b = arms['refire'][seed], arms['control'][seed]
            by_seed[str(seed)] = dict(difference(a, b), by_shot={
                shot: difference(row, b['by_shot'][shot]) for shot, row in a['by_shot'].items()})
        pairs.append(dict(pair_id=label, cohort=parent['cohort'], by_seed=by_seed,
                          **_summarize(list(by_seed.values()))))

    def pair_rows(group):
        return [dict(row['metrics'], by_shot=row['by_shot']) for row in group]

    return dict(recipes=sorted(recipes, key=paired._rank), pairs=pairs,
                average_refire_minus_control=_summarize(pair_rows(pairs)),
                by_cohort={cohort: _summarize(pair_rows([p for p in pairs if p['cohort'] == cohort]))
                           for cohort in ('original', 'finalist')},
                original_parents={item['pair_id']: item['validation'] for item in originals})


def collect(campaign, root, stage, outputs):
    from .campaign import stage_result, training_collection
    from decision_making.rl.evaluate import evaluation_context

    if stage in ('pilot', 'return-confirm'):
        candidates = [item for output in outputs for item in output['candidates']]
        by_key = {(c['pair_id'], c['seed'], c['condition']): c for c in candidates}
        for c in candidates:
            if checksum(c['checkpoint']) != c['checkpoint_sha256']:
                raise ValueError('Final checkpoint changed')
            if c['condition'] == 'refire':
                paired._check_pair(by_key[c['pair_id'], c['seed'], 'control'], c, refire=True)
        return training_collection(stage, candidates)

    evaluations = [output['evaluation'] for output in outputs]
    outcome = dict(format_version=1, stage=stage, drill_reports={})
    for drill in DRILLS:
        expected = _config_for(campaign['config'], drill)
        settings = campaign['evaluation'][stage if drill == 'refire' else 'standard_' + stage]
        expected['training'].update(evaluation_seed_start=settings['seed_start'],
                                    evaluation_episodes=settings['episodes'])
        context = evaluation_context(expected)
        candidates = []
        for evaluation in evaluations:
            for candidate in evaluation['candidates']:
                if candidate['drill'] != drill:
                    continue
                if evaluation['suite'] != context['schedule'] or candidate['evaluation_suite_id'] != digest(context):
                    raise ValueError(f'Evaluation suite mismatch for {drill}')
                candidates.append(candidate)
        outcome['drill_reports'][drill] = _compare(campaign, candidates, stage=stage)
        if drill == 'refire':
            outcome.update(candidates=candidates, suite=context['schedule'],
                           recipes=outcome['drill_reports'][drill]['recipes'])
    if stage == 'validation':
        outcome['winners'] = [next(r for r in outcome['recipes'] if r['condition'] == arm) for arm in ARMS]
    else:
        outcome['winners'] = stage_result(root, 'validation')['winners']
        outcome['validation_sha256'] = checksum(root / 'validation/collected.json')
        leading = {r['recipe_id'] for r in outcome['winners']}
        for report in outcome['drill_reports'].values():
            report['selected_held_out_recipes'] = [r for r in report['recipes'] if r['recipe_id'] in leading]
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, action='append')
    parser.add_argument('--finalists', type=Path, default=FINALISTS)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    write(args.output, configuration(args.bundle or paired.SCORING_BUNDLES, args.finalists, args.smoke))


if __name__ == '__main__':
    main()

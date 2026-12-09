# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Train a near-miss reward arm and compare it with verified matched controls."""
import argparse
import copy
from pathlib import Path

from . import return_aim_campaign as paired
from .experiments import checksum, digest, read, write


WORKFLOW = 'return-near-miss'


def configuration(bundles, upstream=None, *, smoke=False):
    campaign = paired.configuration(bundles, smoke, scoring=True)
    campaign['workflow']['type'] = WORKFLOW
    if not smoke:
        upstream = Path(upstream).resolve()
        campaign['workflow']['stages'].append('comparison')
        campaign['workflow']['stage_dependencies'] = dict(comparison=dict(
            root=str(upstream), campaign_sha256=checksum(upstream / 'campaign.json'),
            stages=['validation', 'test']))
    return campaign


def _upstream(campaign):
    dependency = campaign['workflow']['stage_dependencies']['comparison']
    root = Path(dependency['root'])
    if checksum(root / 'campaign.json') != dependency['campaign_sha256']:
        raise ValueError('Curriculum campaign contract changed')
    return root


def resolve(campaign):
    from decision_making.rl.train_ppo import _resolve_config

    workflow = campaign['workflow']
    campaign['workflow'] = dict(workflow, type=paired.SCORING_WORKFLOW)
    campaign = paired.resolve(campaign)
    campaign['workflow'] = workflow
    for parent in campaign['parents']:
        original = _resolve_config(paired.source_config(parent['initialization']), checkpoint=True)
        aim = 5. if parent['source_condition'] == 'aim' else 0.
        if (original['environment_kwargs'].get('aim_bonus', 0.) != aim
                or original['environment_kwargs'].get('rejection_penalty_per_second') != .7):
            raise ValueError(f"Unexpected original reward for {parent['label']}")
        parent['config']['environment_kwargs']['aim_bonus'] = aim
    if not workflow['smoke_only']:
        upstream = read(_upstream(campaign) / 'campaign.json')
        if (upstream['workflow']['type'] != paired.SCORING_WORKFLOW
                or upstream['evaluation'] != campaign['evaluation']
                or upstream['confirmation_seeds'] != campaign['confirmation_seeds']
                or upstream['config'] != campaign['config']):
            raise ValueError('Curriculum campaign must use the same evaluation and training seeds')
        parents = {p['label']: p for p in upstream['parents']}
        for parent in campaign['parents']:
            label = parent['label']
            shared = parents[label]
            config = copy.deepcopy(parent['config'])
            config['environment_kwargs']['aim_bonus'] = 0.
            if (shared['initialization']['source_sha256'] != parent['initialization']['source_sha256']
                    or shared['source_condition'] != parent['source_condition']
                    or shared['config'] != config):
                raise ValueError(f'Curriculum parent or recipe differs for {label}')
    return campaign


def _train_config(parent, seed, arm):
    config = copy.deepcopy(parent['config'])
    config['seed'] = seed
    config['curriculum'] = paired._feed_curriculum(config['training']['total_steps'], 'control')
    if arm == 'near_miss':
        config['environment_kwargs']['near_miss_bonus'] = 1.
    return config


def build_tasks(campaign, root, stage):
    from .campaign import stage_result

    parents = campaign['parents']
    seeds = campaign['confirmation_seeds']
    if campaign['workflow']['smoke_only']:
        if stage != 'pilot':
            raise ValueError('Smoke runs only the pilot stage')
        parents, seeds = parents[:1], seeds[:1]
    if stage in ('pilot', 'return-confirm'):
        return [
            dict(kind='train', config=_train_config(parent, seed, arm),
                 evaluation_config=campaign['config'], initialization=parent['initialization'],
                 condition=arm, pair_id=parent['label'], recipe_id=f"{parent['label']}/{arm}")
            for parent in parents for seed in seeds
            for arm in (('control', 'near_miss') if parent['source_condition'] == 'aim' else ('near_miss',))]
    if stage == 'comparison':
        return [dict(kind='near-miss-comparison')]
    if stage in ('validation', 'test'):
        previous = 'return-confirm' if stage == 'validation' else 'validation'
        candidates = stage_result(root, previous)['candidates']
        return [dict(kind='evaluate', candidates=[candidate], config=campaign['config'],
                     suite=campaign['evaluation'][stage], probes=False) for candidate in candidates]
    raise ValueError(f'Unsupported near-miss stage: {stage}')


def _check_suites(campaign, stage, candidates, suite):
    from decision_making.rl.evaluate import evaluation_context

    config = copy.deepcopy(campaign['config'])
    settings = campaign['evaluation'][stage]
    config['training'].update(evaluation_seed_start=settings['seed_start'],
                              evaluation_episodes=settings['episodes'])
    context = evaluation_context(config)
    if suite != context['schedule'] or {row['evaluation_suite_id'] for row in candidates} != {digest(context)}:
        raise ValueError(f'Evaluation must use the common reward and shot suite for {stage}')


def _recipes(candidates, seeds):
    grouped = {}
    for item in candidates:
        grouped.setdefault(item['recipe_id'], []).append(item)
    recipes = []
    for identifier, rows in grouped.items():
        if sorted(item['seed'] for item in rows) != sorted(seeds):
            raise ValueError(f'Unexpected training seeds for {identifier}')
        recipes.append(dict(recipe_id=identifier, pair_id=rows[0]['pair_id'],
                            condition=rows[0]['condition'],
                            **paired._summarize([item['validation'] for item in rows])))
    return sorted(recipes, key=paired._rank)


def collect(campaign, root, stage, outputs):
    from .campaign import stage_result, training_collection

    if stage == 'comparison':
        return outputs[0]['comparison']
    if stage in ('pilot', 'return-confirm'):
        candidates = [item for output in outputs for item in output['candidates']]
        by_key = {(item['pair_id'], item['seed'], item['condition']): item for item in candidates}
        for item in candidates:
            if checksum(item['checkpoint']) != item['checkpoint_sha256']:
                raise ValueError(f"Final checkpoint changed: {item['id']}")
            control = by_key.get((item['pair_id'], item['seed'], 'control'))
            if control and item['condition'] == 'near_miss':
                paired._check_pair(control, item, near_miss=True)
        return training_collection(stage, candidates)

    evaluations = [output['evaluation'] for output in outputs]
    candidates = [item for evaluation in evaluations for item in evaluation['candidates']]
    suite = evaluations[0]['suite']
    _check_suites(campaign, stage, candidates, suite)
    recipes = _recipes(candidates, campaign['confirmation_seeds'])
    result = dict(format_version=1, stage=stage, candidates=candidates, suite=suite, recipes=recipes)
    if stage == 'validation':
        result['winners'] = [next(r for r in recipes if r['condition'] == arm)
                             for arm in ('near_miss', 'control')]
    else:
        result['winners'] = stage_result(root, 'validation')['winners']
        result['validation_sha256'] = checksum(root / 'validation/collected.json')
        result['selected_held_out_recipes'] = [
            r for r in recipes if r['recipe_id'] in {winner['recipe_id'] for winner in result['winners']}]
    return result


def _compare_stage(campaign, stage, report, upstream):
    from decision_making.rl.evaluate import evaluation_context

    parents = {p['label']: p for p in campaign['parents']}
    seeds = campaign['confirmation_seeds']
    _check_suites(campaign, stage, report['candidates'], report['suite'])
    _check_suites(campaign, stage, upstream['candidates'], upstream['suite'])
    reused = [dict(item, baseline_origin='scoring-curriculum') for item in upstream['candidates']
              if item['condition'] == 'control' and parents[item['pair_id']]['source_condition'] == 'control']
    current = [dict(item, baseline_origin='near-miss-campaign') if item['condition'] == 'control' else item
               for item in report['candidates']]
    candidates = current + reused
    by_key = {(item['pair_id'], item['seed'], item['condition']): item for item in candidates}
    if len(candidates) != 2 * len(parents) * len(seeds) or len(by_key) != len(candidates):
        raise ValueError('Expected all 27 matched pairs, including 18 reused controls')
    dev = digest(evaluation_context(campaign['config']))
    comparisons = []
    for label, parent in parents.items():
        rows = []
        for seed in seeds:
            control = by_key[label, seed, 'control']
            near = by_key[label, seed, 'near_miss']
            for item in (control, near):
                init = item['initialization']
                source = parent['initialization']
                if (item['config'] != _train_config(parent, seed, item['condition'])
                        or any(init[k] != source[k] for k in ('source_sha256', 'mode', 'reset_exploration', 'diagnostic_seed_start'))
                        or item['final_steps'] != 1_000_000
                        or digest(item['evaluation_context']) != dev):
                    raise ValueError(f"Training or development suite mismatch for {label}/{seed}/{item['condition']}")
            if stage == 'validation' and control['baseline_origin'] == 'scoring-curriculum':
                paired._check_pair(control, near, near_miss=True)
            a, b = near['validation'], control['validation']
            rows.append(dict(paired._difference(a, b), by_shot={
                shot: paired._difference(metrics, b['by_shot'][shot]) for shot, metrics in a['by_shot'].items()}))
        comparisons.append(dict(pair_id=label, **paired._summarize(rows),
                                by_seed={str(seed): row for seed, row in zip(seeds, rows)}))
    return dict(recipes=_recipes(candidates, seeds), paired_near_miss_minus_control=comparisons,
                average_near_miss_minus_control=paired._summarize([
                    dict(row['metrics'], by_shot=row['by_shot']) for row in comparisons]),
                baseline_checkpoints=[dict(pair_id=item['pair_id'], seed=item['seed'],
                                           origin=item['baseline_origin'],
                                           checkpoint_sha256=item['checkpoint_sha256'])
                                      for item in candidates if item['condition'] == 'control'])


def compare(campaign, root):
    from .campaign import stage_result

    source = _upstream(campaign)
    result = dict(format_version=1, stage='comparison')
    for stage in ('validation', 'test'):
        result[stage] = _compare_stage(campaign, stage, stage_result(root, stage), stage_result(source, stage))
    metrics = result['test']['average_near_miss_minus_control']['metrics']
    result['scoring_improved'] = metrics['goal_scored_rate'] > 0 and metrics['goal_difference_per_100'] > 0
    result['source_report_sha256'] = {
        stage: checksum(source / stage / 'collected.json') for stage in ('validation', 'test')}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, action='append')
    parser.add_argument('--upstream', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if not args.smoke and args.upstream is None:
        parser.error('Production requires --upstream')
    write(args.output, configuration(args.bundle or paired.SCORING_BUNDLES, args.upstream, smoke=args.smoke))


if __name__ == '__main__':
    main()

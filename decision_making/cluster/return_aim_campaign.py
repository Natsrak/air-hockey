"""Matched fine-tuning of return actors with a goal-mouth aim bonus."""
import argparse
from contextlib import closing
import copy
from pathlib import Path
from statistics import mean

from .experiments import REPO, checksum, code_fingerprint, initialization, read, source_config, write
from .return_campaign import REPORT_METRICS
from decision_making.rl.return_2d_env import AIM_METRIC_FIELDS


WORKFLOW = 'return-goal-aim'
PARENTS = ('return-confirm:38', 'return-confirm:30', 'return-confirm:25', 'return-confirm:37')
ARMS = {'control': 0., 'aim': 5.}
BUNDLE = REPO / 'decision_making/hardware/testable_models/return_back_wall_top5_20261123'
METRICS = REPORT_METRICS + AIM_METRIC_FIELDS


def configuration(bundle, smoke=False):
    by_id = {item['policy']: item for item in read(bundle / 'manifest.json')['models']}
    parents = []
    for label in PARENTS:
        entry = by_id[label]
        init = initialization(bundle / entry['checkpoint'], reset_exploration=True)
        if init['source_sha256'] != entry['sha256'] or entry['condition'] != 'transfer':
            raise ValueError(f'Unexpected parent artifact for {label}')
        init['diagnostic_seed_start'] = 93_560_000
        parents.append(dict(label=label, initialization=init))
    return dict(
        workflow=dict(type=WORKFLOW, stages=['pilot'] if smoke else
                      ['return-confirm', 'validation', 'test'], smoke_only=smoke),
        parents=parents, confirmation_seeds=[20261201, 20261202, 20261203],
        evaluation=dict(development=dict(seed_start=93_530_000, episodes=10 if smoke else 100),
                        validation=dict(seed_start=93_540_000, episodes=300),
                        test=dict(seed_start=93_550_000, episodes=600),
                        probe_limit=1, bootstrap_samples=1000),
        slurm=dict(partition='compsci', cpus=8, mem_gb=8, time='1-00:00:00', concurrency=0),
        device='cpu')


def resolve(campaign):
    from decision_making.rl.train_ppo import _resolve_config, make_env
    from decision_making.rl.transfer import select_adapter

    if tuple(parent['label'] for parent in campaign['parents']) != PARENTS:
        raise ValueError('Unexpected return parent list')
    common = None
    dev = campaign['evaluation']['development']
    for parent in campaign['parents']:
        original = _resolve_config(source_config(parent['initialization']), checkpoint=True)
        if original['environment'] != 'return_2d' or original['interface_version'] != 4:
            raise ValueError('Expected a native XY return checkpoint')
        config = copy.deepcopy(original)
        kw = config['environment_kwargs']
        if kw.get('return_profile') != 'back_wall_v1' or kw['defense_y'] != .1:
            raise ValueError('Parent must use the 100 mm back-wall return drill')
        kw.update(aim_bonus=0., rejection_penalty_per_second=.7)
        config['training'].update(total_steps=16 if campaign['workflow']['smoke_only'] else 1_000_000,
                                  evaluation_seed_start=dev['seed_start'], evaluation_episodes=dev['episodes'],
                                  diagnostics=True)
        config['early_stopping']['enabled'] = False
        config = _resolve_config(config)
        with closing(make_env(original)) as source, closing(make_env(config)) as target:
            _, adapter = select_adapter(original, config)
            adapter(original, config, source, target)
        if common is None:
            common = copy.deepcopy(config)
        elif config['environment_kwargs'] != common['environment_kwargs']:
            raise ValueError('Transfer parents require common physical and reset settings')
        parent.update(config=config, hidden_sizes=config['network']['hidden_sizes'])
    campaign.update(config=common, code_fingerprint=code_fingerprint())
    return campaign


def build_tasks(campaign, root, stage):
    from .campaign import stage_result

    parents = campaign['parents']
    common = campaign['config']
    seeds = campaign['confirmation_seeds']
    if campaign['workflow']['smoke_only']:
        if stage != 'pilot':
            raise ValueError('The smoke workflow only runs the pilot stage')
        parents, seeds = parents[:1], seeds[:1]
    if stage in ('pilot', 'return-confirm'):
        tasks = []
        for parent in parents:
            for seed in seeds:
                for arm, bonus in ARMS.items():
                    config = copy.deepcopy(parent['config'])
                    config['seed'] = seed
                    config['environment_kwargs']['aim_bonus'] = bonus
                    tasks.append(dict(kind='train', config=config, evaluation_config=common,
                                      initialization=parent['initialization'], condition=arm,
                                      pair_id=parent['label'], recipe_id=parent['label'] + '/' + arm))
        return tasks
    if stage == 'validation':
        candidates = stage_result(root, 'return-confirm')['candidates']
    elif stage == 'test':
        candidates = list(stage_result(root, 'validation')['candidates'])
        candidates.extend(dict(id=parent['label'] + '/original', pair_id=parent['label'],
                               condition='original', recipe_id=parent['label'] + '/original',
                               checkpoint=parent['initialization']['source'],
                               checkpoint_sha256=parent['initialization']['source_sha256'])
                          for parent in parents)
    else:
        raise ValueError(f'Unsupported aim campaign stage: {stage}')
    return [dict(kind='evaluate', candidates=[item], config=common,
                 suite=campaign['evaluation'][stage], probes=False) for item in candidates]


def _check_pair(control, aim):
    from .experiments import checkpoint_state, digest
    from .pool import policy_hash
    from decision_making.rl.evaluate import load_agent

    def initial(candidate):
        path = Path(candidate['run_directory']).parents[1] / 'initialization/initialized.pt'
        state = checkpoint_state(path)
        if state['environment_steps'] or state['update_count'] or state['agent']['optimizer']['state']:
            raise ValueError('Expected fresh transfer training state')
        return path, state

    a, a_state = initial(control)
    b, b_state = initial(aim)
    if any(state['transfer_provenance']['source_sha256'] != control['initialization']['source_sha256']
           for state in (a_state, b_state)):
        raise ValueError('Matched pair must use the same source actor')
    a_config, b_config = copy.deepcopy(a_state['config']), copy.deepcopy(b_state['config'])
    if [config['environment_kwargs'].pop('aim_bonus') for config in (a_config, b_config)] != [0., 5.]:
        raise ValueError('Unexpected aim rewards in matched pair')
    if digest(a_config) != digest(b_config) or policy_hash(load_agent(a)[0]) != policy_hash(load_agent(b)[0]):
        raise ValueError('Paired runs must differ only in training aim payout')


def _average(rows):
    return {key: mean(row[key] for row in rows) for key in METRICS}


def _summarize(rows):
    return dict(metrics=_average(rows), by_shot={
        shot: _average([row['by_shot'][shot] for row in rows]) for shot in rows[0]['by_shot']})


def _difference(aim, control):
    return {key: aim[key] - control[key] for key in METRICS}


def _rank(recipe):
    m = recipe['metrics']
    return -m['goal_difference_per_100'], -m['goal_scored_rate'], m['command_rejection_rate'], recipe['recipe_id']


def collect(campaign, root, stage, outputs):
    from .campaign import stage_result, training_collection

    if stage in ('pilot', 'return-confirm'):
        candidates = [item for output in outputs for item in output['candidates']]
        pairs = {(item['pair_id'], item['seed'], item['condition']): item for item in candidates}
        for item in candidates:
            if checksum(item['checkpoint']) != item['checkpoint_sha256']:
                raise ValueError(f"Final checkpoint changed: {item['id']}")
            if item['condition'] == 'aim':
                _check_pair(pairs[item['pair_id'], item['seed'], 'control'], item)
        return training_collection(stage, candidates)

    evaluations = [output['evaluation'] for output in outputs]
    candidates = [item for evaluation in evaluations for item in evaluation['candidates']]
    if len({item['evaluation_suite_id'] for item in candidates}) != 1:
        raise ValueError('Evaluation requires one common suite')
    recipes, comparisons = [], []
    for parent in PARENTS:
        arms = {}
        by_seed = {}
        for arm in ARMS:
            group = [item for item in candidates if item['pair_id'] == parent and item['condition'] == arm]
            if sorted(item['seed'] for item in group) != sorted(campaign['confirmation_seeds']):
                raise ValueError(f'Missing matched seed for {parent}/{arm}')
            by_seed[arm] = {item['seed']: item['validation'] for item in group}
            arms[arm] = _summarize([item['validation'] for item in group])
            recipes.append(dict(pair_id=parent, condition=arm, recipe_id=group[0]['recipe_id'], **arms[arm]))
        aim, control = arms['aim'], arms['control']
        comparison = dict(pair_id=parent, metrics=_difference(aim['metrics'], control['metrics']),
                          by_shot={shot: _difference(outcome, control['by_shot'][shot])
                                   for shot, outcome in aim['by_shot'].items()},
                          by_seed={str(seed): _difference(by_seed['aim'][seed], by_seed['control'][seed])
                                   for seed in campaign['confirmation_seeds']})
        comparisons.append(comparison)
    average = _summarize([dict(item['metrics'], by_shot=item['by_shot']) for item in comparisons])
    result = dict(format_version=1, stage=stage, suite=evaluations[0]['suite'], candidates=candidates,
                  recipes=sorted(recipes, key=_rank), paired_aim_minus_control=comparisons,
                  average_aim_minus_control=average)
    if stage == 'validation':
        result['winners'] = [min((item for item in recipes if item['condition'] == arm), key=_rank)
                             for arm in ARMS]
    else:
        validation = stage_result(root, 'validation')
        result['winners'] = validation['winners']
        result['validation_sha256'] = checksum(root / 'validation/collected.json')
        result['selected_held_out_recipes'] = [
            item for item in recipes if item['recipe_id'] in {winner['recipe_id'] for winner in validation['winners']}]
        originals = [item for item in candidates if item['condition'] == 'original']
        if sorted(item['pair_id'] for item in originals) != sorted(PARENTS):
            raise ValueError('Held-out report requires all original parents')
        result['original_parents'] = {item['pair_id']: item['validation'] for item in originals}
        metrics = average['metrics']
        result['scoring_improved'] = metrics['goal_difference_per_100'] > 0 and metrics['goal_scored_rate'] > 0
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, default=BUNDLE)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    write(args.output, configuration(args.bundle, args.smoke))


if __name__ == '__main__':
    main()

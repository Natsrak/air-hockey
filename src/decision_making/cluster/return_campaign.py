# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Frozen scratch search and paired interception-to-return transfer."""
import argparse
from contextlib import ExitStack, closing
import copy
from itertools import groupby
from pathlib import Path
from statistics import mean

from .experiments import REPO, checksum, code_fingerprint, initialization, read, source_config, write


ARCHITECTURES = ([32, 32], [64, 64], [128, 128], [128, 128, 128, 128])
STAGES = ('return-search', 'return-confirm', 'validation', 'test')
REPORT_METRICS = ('mean_return', 'goal_scored_rate', 'goal_conceded_rate', 'contact_rate',
                  'opponent_back_wall_rate', 'timeout_rate', 'command_rejection_rate')
BUNDLE = REPO / 'decision_making/hardware/testable_models/interception_top5_xy_vs_velocity_20261118'
PARENTS = ('xy_i25_seed203', 'xy_i47_seed201', 'xy_i14_seed202',
           'xy_i05_seed202', 'xy_i02_seed201')


def configuration(bundle, smoke=False):
    """Build the return campaign JSON: ranked interception parents, return config, search space, suites."""
    parents = []
    hashes = {item['label']: item['sha256'] for item in read(bundle / 'index.json')['models']}
    # Load each ranked interception parent as a transfer initialization
    for label in PARENTS:
        init = initialization(bundle / 'checkpoints' / f'{label}.pt', reset_exploration=True)
        # Refuse a checkpoint that differs from the bundle index
        if init['source_sha256'] != hashes[label]:
            raise ValueError(f'Checkpoint checksum disagrees with ranked bundle: {label}')
        init['diagnostic_seed_start'] = 92_030_000
        parents.append(dict(label=label, initialization=init))

    config = read(REPO / 'decision_making/rl/configs/return_2d.json')
    config['environment_kwargs']['workspace'] = dict(
        bounds_m=[[.059864, .603076], [.060245, .634445]], margin_m=.002)
    config['training'].update(total_steps=16 if smoke else 1_000_000,
                              evaluate_every_updates=25,
                              evaluation_seed_start=92_000_000,
                              evaluation_episodes=10 if smoke else 100)
    config['early_stopping']['enabled'] = False
    space = read(REPO / 'decision_making/cluster/search_space.json')
    del space['network.hidden_sizes']
    return dict(
        workflow=dict(type='return-back-wall', stages=['pilot'] if smoke else list(STAGES),
                      smoke_only=smoke, search=not smoke),
        config=config, space=space, parents=parents, search_seed=20261122,
        confirmation_seeds=[20261123, 20261124, 20261125],
        evaluation=dict(validation=dict(seed_start=92_010_000, episodes=300),
                        test=dict(seed_start=92_020_000, episodes=600),
                        probe_limit=1, bootstrap_samples=1000),
        slurm=dict(partition='compsci', cpus=2, mem_gb=8, time='1-00:00:00',
                   concurrency=0),
        device='cpu')


def resolve(campaign):
    """Pin the resolved config, check each parent transfers into return_2d, and record its architecture."""
    from decision_making.rl.train_ppo import _resolve_config, make_env
    from decision_making.rl.transfer import planned_xy_adapter

    campaign['config'] = _resolve_config(campaign['config'])
    with ExitStack() as stack:
        target = stack.enter_context(closing(make_env(campaign['config'])))
        # Each parent must adapt to the return env's inputs and actions
        for parent in campaign['parents']:
            config = _resolve_config(source_config(parent['initialization']), checkpoint=True)
            source = stack.enter_context(closing(make_env(config)))
            planned_xy_adapter(config, campaign['config'], source, target)
            hidden = config['network']['hidden_sizes']
            # Only XY interception parents with a searched architecture qualify
            if config['environment'] != 'interception_2d' or config['interface_version'] != 3 or hidden not in ARCHITECTURES:
                raise ValueError(f"Incompatible interception parent: {parent['label']}")
            parent['hidden_sizes'] = hidden
    campaign['code_fingerprint'] = code_fingerprint()
    return campaign


def _train(config, evaluation_config, init=None, **labels):
    """Training task dict; scratch initialization unless a parent is given."""
    return dict(kind='train', config=config, evaluation_config=evaluation_config,
                initialization=initialization() if init is None else init, **labels)


def _rank(metrics, identifier):
    """Sort key: highest return, then fewest goals conceded, then fewest rejections."""
    return (-metrics['mean_return'], metrics['goal_conceded_rate'],
            metrics.get('command_rejection_rate', 0.), identifier)


def build_tasks(campaign, root, stage):
    """Return the task list for a stage, using earlier stages' results."""
    from .campaign import expand_trials, stage_result

    base = campaign['config']
    evaluation = campaign['evaluation']
    smoke = campaign['workflow']['smoke_only']
    # Smoke: one scratch and one transfer pilot run
    if smoke:
        if stage != 'pilot':  # smoke has no other stages
            raise ValueError('Smoke runs only the pilot stage')
        parent = next(p for p in campaign['parents'] if p['label'] == 'xy_i05_seed202')
        config = copy.deepcopy(base)
        config['network']['hidden_sizes'] = parent['hidden_sizes']
        return [_train(config, base, init) for init in (None, parent['initialization'])]
    # Search: 32 scratch trials per architecture
    if stage == 'return-search':
        branches = []
        for hidden in ARCHITECTURES:  # one sweep branch per architecture
            config = copy.deepcopy(base)
            config['network']['hidden_sizes'] = hidden
            config['seed'] = campaign['search_seed']
            branches.append(dict(kind='sweep', config=config, space=campaign['space'],
                                 trials=32, initialization=initialization()))
        tasks = expand_trials(branches, campaign['search_seed'])
        for task in tasks:  # evaluate every trial on the base config
            task['evaluation_config'] = base
        return tasks
    # Confirm: top 3 scratch recipes, plus scratch/transfer pairs per parent, on three seeds
    if stage == 'return-confirm':
        search = stage_result(root, 'return-search')['candidates']
        ranked = sorted(search, key=lambda item: _rank(item['metrics'], item['id']))
        # Every search trial must have finished its full budget
        if len(ranked) != 128 or any(item['final_steps'] != 1_000_000 for item in ranked):
            raise ValueError('Confirmation requires all 128 full-budget search results')
        recipes = [(item, 'scratch', None) for item in ranked[:3]]
        # Pair each parent with the best recipe of its architecture
        for parent in campaign['parents']:
            best = next(item for item in ranked if item['config']['network']['hidden_sizes'] == parent['hidden_sizes'])
            recipes.extend((best, condition, parent) for condition in ('paired-scratch', 'transfer'))
        return [
            _train(dict(item['config'], seed=seed), base,
                   parent['initialization'] if condition == 'transfer' else None,
                   condition=condition, recipe_id=item['id'],
                   pair_id=parent['label'] if parent else None)
            for item, condition, parent in recipes for seed in campaign['confirmation_seeds']
        ]
    # Validation evaluates every confirmed run; test only the validation winners' recipes
    if stage == 'validation':
        candidates = stage_result(root, 'return-confirm')['candidates']
    elif stage == 'test':
        validation = stage_result(root, 'validation')
        finalists = {(winner['condition'], winner['recipe_id'], winner['pair_id'])
                     for winner in validation['winners']}
        candidates = [item for item in validation['candidates'] if _recipe(item) in finalists]
    else:
        raise ValueError(f'Unknown return campaign stage: {stage}')
    return [dict(kind='evaluate', config=base, candidates=[item], suite=evaluation[stage],
                 probes=False) for item in candidates]


def _recipe(item):
    """Key identifying a recipe across its confirmation seeds."""
    return item['condition'], item['recipe_id'], item['pair_id']


def _rollup(candidates):
    """Average each recipe's three seeds, overall and per shot type."""
    by_recipe = []
    recipe_order = lambda item: tuple(part or '' for part in _recipe(item))
    # One rollup per recipe
    for _, group in groupby(sorted(candidates, key=recipe_order), key=_recipe):
        members = list(group)
        # A recipe needs exactly three distinct seeds
        if len(members) != 3 or len({item['seed'] for item in members}) != 3:
            raise ValueError('Each recipe requires three distinct confirmation seeds')
        condition, recipe_id, pair_id = _recipe(members[0])
        metrics = [item['validation'] for item in members]
        by_recipe.append(dict(condition=condition, recipe_id=recipe_id, pair_id=pair_id,
                              metrics=_average(metrics), by_shot={
                                  shot: _average([item['by_shot'][shot] for item in metrics])
                                  for shot in metrics[0]['by_shot']
                              }))
    return by_recipe


def _average(metrics):
    """Mean of each report metric across metric dicts."""
    return {key: mean(item[key] for item in metrics) for key in REPORT_METRICS}


def _difference(transfer, scratch):
    """Transfer minus scratch for each report metric."""
    return {key: transfer[key] - scratch[key] for key in REPORT_METRICS}


def _paired(candidates):
    """Transfer-minus-paired-scratch differences per seed, then averaged per parent."""
    scratch = {(item['pair_id'], item['seed']): item for item in candidates
               if item['condition'] == 'paired-scratch'}
    results = []
    # Match each transfer run with its same-parent, same-seed scratch control
    for transfer in candidates:
        if transfer['condition'] != 'transfer':  # controls are looked up, not iterated
            continue
        baseline = scratch[transfer['pair_id'], transfer['seed']]
        trained = transfer['validation']
        control = baseline['validation']
        results.append(dict(pair_id=transfer['pair_id'], seed=transfer['seed'],
                            difference=_difference(trained, control),
                            by_shot={shot: _difference(metrics, control['by_shot'][shot])
                                     for shot, metrics in trained['by_shot'].items()}))
    pairs = []
    pair_key = lambda row: row['pair_id']
    # Average the per-seed differences for each parent
    for pair_id, group in groupby(sorted(results, key=pair_key), key=pair_key):
        rows = list(group)
        pairs.append(dict(pair_id=pair_id, seeds=rows,
                          mean_difference=_average([row['difference'] for row in rows]),
                          by_shot={shot: _average([row['by_shot'][shot] for row in rows])
                                   for shot in rows[0]['by_shot']}))
    return pairs


def collect(campaign, stage, outputs):
    """Summarize a stage: training report, or per-recipe evaluation with pairs and winners."""
    from .campaign import training_collection

    # Training stages
    if stage in ('pilot', 'return-search', 'return-confirm'):
        candidates = [item for output in outputs for item in output['candidates']]
        # Final checkpoints must match the hashes the workers recorded
        for item in candidates:
            if checksum(item['checkpoint']) != item['checkpoint_sha256']:
                raise ValueError(f"Final checkpoint changed: {item['id']}")
        return training_collection(stage, candidates)
    evaluations = [output['evaluation'] for output in outputs]
    candidates = [item for evaluation in evaluations for item in evaluation['candidates']]
    # Every candidate must have been scored on the same suite
    if len({item['evaluation_suite_id'] for item in candidates}) != 1:
        raise ValueError('Evaluation requires a single common suite')
    recipes = _rollup(candidates)
    result = dict(format_version=1, stage=stage, suite=evaluations[0]['suite'],
                  candidates=candidates, recipes=recipes)
    # Validation picks the best scratch recipe and the best transfer recipe
    if stage == 'validation':
        result['paired_transfer_minus_scratch'] = _paired(candidates)
        result['winners'] = [
            min((item for item in recipes if item['condition'] in conditions),
                key=lambda item: _rank(item['metrics'], (item['recipe_id'], item['pair_id'] or '')))
            for conditions in (('scratch', 'paired-scratch'), ('transfer',))
        ]
    return result


def main():
    """Write the campaign configuration JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, default=BUNDLE)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    write(args.output, configuration(args.bundle, args.smoke))


# Run as a script
if __name__ == '__main__':
    main()

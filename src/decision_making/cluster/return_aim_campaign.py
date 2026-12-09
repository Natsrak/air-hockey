# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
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
SCORING_WORKFLOW = 'return-scoring-curriculum'
SCORING_PARENTS = tuple(f'return-confirm:{i}' for i in (23, 3, 5, 0, 2, 10, 12, 14, 20))
SCORING_BUNDLES = tuple(BUNDLE.parent / name for name in (
    'return_goal_aim_top5_20261123', 'return_goal_aim_held_out_top5_goal_scoring_20261123'))
SCORING_PHASES = ((.20, .70), (.50, .35), (.75, .15), (1., 0.))
METRICS = REPORT_METRICS + AIM_METRIC_FIELDS


def configuration(bundle, smoke=False, *, scoring=False):
    """Build the aim-bonus or scoring-curriculum campaign JSON from the downloaded parent bundles."""
    bundles = bundle if scoring else (bundle,)
    by_id = {}
    # Index every bundled checkpoint by policy ID
    for directory in bundles:
        for entry in read(directory / 'manifest.json')['models']:  # each bundled model
            label = entry['policy']
            # The same policy in two bundles must be the same file
            if label in by_id and entry['sha256'] != by_id[label][1]['sha256']:
                raise ValueError(f'Conflicting downloaded checkpoints for {label}')
            by_id[label] = (directory, entry)
    parents = []
    # Load each chosen parent as a transfer initialization
    for label in SCORING_PARENTS if scoring else PARENTS:
        directory, entry = by_id[label]
        init = initialization(directory / entry['checkpoint'], reset_exploration=True)
        expected_arms = ('aim', 'control') if scoring else ('transfer',)
        # Hash must match and the parent must come from the expected arm
        if init['source_sha256'] != entry['sha256'] or entry['condition'] not in expected_arms:
            raise ValueError(f'Unexpected parent artifact for {label}')
        init['diagnostic_seed_start'] = 93_600_000 if scoring else 93_560_000
        parent = dict(label=label, initialization=init)
        # Scoring parents remember which aim arm they came from
        if scoring:
            parent['source_condition'] = entry['condition']
        parents.append(parent)
    # No parent may appear twice
    if len({parent['initialization']['source_sha256'] for parent in parents}) != len(parents):
        raise ValueError('Expected unique parent checkpoints')
    dev, validation, test = (93_570_000, 93_580_000, 93_590_000) if scoring else (93_530_000, 93_540_000, 93_550_000)
    return dict(
        workflow=dict(type=SCORING_WORKFLOW if scoring else WORKFLOW, stages=['pilot'] if smoke else
                      ['return-confirm', 'validation', 'test'], smoke_only=smoke),
        parents=parents, confirmation_seeds=[20261211, 20261212, 20261213] if scoring else [20261201, 20261202, 20261203],
        evaluation=dict(development=dict(seed_start=dev, episodes=10 if smoke else 100),
                        validation=dict(seed_start=validation, episodes=300),
                        test=dict(seed_start=test, episodes=600),
                        probe_limit=1, bootstrap_samples=1000),
        slurm=dict(partition='compsci', cpus=8, mem_gb=8, time='1-00:00:00', concurrency=0),
        device='cpu')


def resolve(campaign):
    """Derive each parent's fine-tune config from its own, and require one shared env setup."""
    from decision_making.rl.train_ppo import _resolve_config, make_env
    from decision_making.rl.transfer import select_adapter

    scoring = campaign['workflow']['type'] == SCORING_WORKFLOW
    # Parents must be exactly the planned list, in order
    if tuple(parent['label'] for parent in campaign['parents']) != (SCORING_PARENTS if scoring else PARENTS):
        raise ValueError('Unexpected return parent list')
    common = None
    dev = campaign['evaluation']['development']
    # Build and check a fine-tune config for each parent
    for parent in campaign['parents']:
        original = _resolve_config(source_config(parent['initialization']), checkpoint=True)
        # Parents must be XY return policies
        if original['environment'] != 'return_2d' or original['interface_version'] != 4:
            raise ValueError('Expected a native XY return checkpoint')
        config = copy.deepcopy(original)
        kw = config['environment_kwargs']
        # Parents must come from the back-wall drill with defense at 100 mm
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
        # The first parent sets the shared env settings; the rest must match it
        if common is None:
            common = copy.deepcopy(config)
        elif config['environment_kwargs'] != common['environment_kwargs']:
            raise ValueError('Transfer parents require common physical and reset settings')
        parent.update(config=config, hidden_sizes=config['network']['hidden_sizes'])
    campaign.update(config=common, code_fingerprint=code_fingerprint())
    return campaign


def build_tasks(campaign, root, stage):
    """Return the task list for a stage: matched fine-tunes, or evaluations."""
    from .campaign import stage_result

    parents = campaign['parents']
    common = campaign['config']
    seeds = campaign['confirmation_seeds']
    scoring = campaign['workflow']['type'] == SCORING_WORKFLOW
    # Smoke: pilot only, with one parent and one seed
    if campaign['workflow']['smoke_only']:
        if stage != 'pilot':  # smoke has no other stages
            raise ValueError('The smoke workflow only runs the pilot stage')
        parents, seeds = parents[:1], seeds[:1]
    # Training: fine-tune each parent on each seed in both arms
    if stage in ('pilot', 'return-confirm'):
        tasks = []
        for parent in parents:  # each transfer parent
            for seed in seeds:  # matched seeds across arms
                for arm in ('control', 'curriculum') if scoring else ARMS:
                    config = copy.deepcopy(parent['config'])
                    config['seed'] = seed
                    # Treatment is the easy-feed curriculum or the aim bonus
                    if scoring:
                        config['curriculum'] = _feed_curriculum(config['training']['total_steps'], arm)
                    else:
                        config['environment_kwargs']['aim_bonus'] = ARMS[arm]
                    tasks.append(dict(kind='train', config=config, evaluation_config=common,
                                      initialization=parent['initialization'], condition=arm,
                                      pair_id=parent['label'], recipe_id=parent['label'] + '/' + arm))
        return tasks
    # Validation scores fine-tunes; the test also scores the original parents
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


def _feed_curriculum(total_steps, arm):
    """Easy-feed phases for the curriculum arm; zero easy feeds for control."""
    return dict(reference_steps=total_steps, phases=[
        dict(end_fraction=end, easy_feed_probability=probability if arm == 'curriculum' else 0.)
        for end, probability in SCORING_PHASES])


def _check_pair(control, treatment, *, scoring=False, near_miss=False, refire=False):
    """Verify a control/treatment pair started from the same weights and differs only by the treatment."""
    from .experiments import checkpoint_state, digest
    from .pool import policy_hash
    from decision_making.rl.evaluate import load_agent

    def initial(candidate):
        """Load a run's initial checkpoint, which must be untrained."""
        path = Path(candidate['run_directory']).parents[1] / 'initialization/initialized.pt'
        state = checkpoint_state(path)
        # No steps, updates or optimizer state before training
        if state['environment_steps'] or state['update_count'] or state['agent']['optimizer']['state']:
            raise ValueError('Expected fresh transfer training state')
        return path, state

    a, a_state = initial(control)
    b, b_state = initial(treatment)
    # Both arms must transfer from the same parent
    if any(state['transfer_provenance']['source_sha256'] != control['initialization']['source_sha256']
           for state in (a_state, b_state)):
        raise ValueError('Matched pair must use the same source actor')
    a_config, b_config = copy.deepcopy(a_state['config']), copy.deepcopy(b_state['config'])
    # Check and strip the one planned treatment setting for this study
    if refire:
        for config, expected in ((a_config, (False, 6.)), (b_config, (True, 12.))):  # control, treatment
            env = config['environment_kwargs']
            if (env.pop('refire'), env.pop('episode_seconds')) != expected:  # wrong refire setup
                raise ValueError('Unexpected refire settings in matched pair')
    elif near_miss:
        if [config['environment_kwargs'].pop('near_miss_bonus', 0.) for config in (a_config, b_config)] != [0., 1.]:  # bonus off, on
            raise ValueError('Unexpected near-miss payouts in matched pair')
    elif scoring:
        for config, arm in ((a_config, 'control'), (b_config, 'curriculum')):  # each arm's schedule
            if config.pop('curriculum') != _feed_curriculum(config['training']['total_steps'], arm):  # wrong schedule
                raise ValueError('Unexpected easy-feed schedule in matched pair')
    elif [config['environment_kwargs'].pop('aim_bonus') for config in (a_config, b_config)] != [0., 5.]:
        raise ValueError('Unexpected aim rewards in matched pair')
    # With the treatment removed, configs and starting actors must be identical
    if digest(a_config) != digest(b_config) or policy_hash(load_agent(a)[0]) != policy_hash(load_agent(b)[0]):
        raise ValueError('Paired runs must start identically and differ only in the planned treatment')


def _average(rows):
    """Mean of each campaign metric across rows."""
    return {key: mean(row[key] for row in rows) for key in METRICS}


def _summarize(rows):
    """Average rows overall and per shot type."""
    return dict(metrics=_average(rows), by_shot={
        shot: _average([row['by_shot'][shot] for row in rows]) for shot in rows[0]['by_shot']})


def _difference(aim, control):
    """Treatment minus control for each campaign metric."""
    return {key: aim[key] - control[key] for key in METRICS}


def _rank(recipe):
    """Sort key: best goal difference, then most goals, then fewest rejections."""
    m = recipe['metrics']
    return -m['goal_difference_per_100'], -m['goal_scored_rate'], m['command_rejection_rate'], recipe['recipe_id']


def collect(campaign, root, stage, outputs):
    """Summarize a stage: verified training pairs, or paired treatment-minus-control evaluation."""
    from .campaign import stage_result, training_collection

    scoring = campaign['workflow']['type'] == SCORING_WORKFLOW
    treatment = 'curriculum' if scoring else 'aim'
    parents = SCORING_PARENTS if scoring else PARENTS
    # Training stages: verify checkpoints and matched pairs
    if stage in ('pilot', 'return-confirm'):
        candidates = [item for output in outputs for item in output['candidates']]
        pairs = {(item['pair_id'], item['seed'], item['condition']): item for item in candidates}
        for item in candidates:  # each trained run
            if checksum(item['checkpoint']) != item['checkpoint_sha256']:  # changed after training
                raise ValueError(f"Final checkpoint changed: {item['id']}")
            if item['condition'] == treatment:  # check each treatment against its control
                _check_pair(pairs[item['pair_id'], item['seed'], 'control'], item, scoring=scoring)
        return training_collection(stage, candidates)

    evaluations = [output['evaluation'] for output in outputs]
    candidates = [item for evaluation in evaluations for item in evaluation['candidates']]
    # Every candidate must have been scored on the same suite
    if len({item['evaluation_suite_id'] for item in candidates}) != 1:
        raise ValueError('Evaluation requires one common suite')
    recipes, comparisons = [], []
    # Compare treatment and control for each parent
    for parent in parents:
        arms = {}
        by_seed = {}
        for arm in ('control', treatment):  # summarize each arm over its seeds
            group = [item for item in candidates if item['pair_id'] == parent and item['condition'] == arm]
            # Each arm needs every confirmation seed
            if sorted(item['seed'] for item in group) != sorted(campaign['confirmation_seeds']):
                raise ValueError(f'Missing matched seed for {parent}/{arm}')
            by_seed[arm] = {item['seed']: item['validation'] for item in group}
            arms[arm] = _summarize([item['validation'] for item in group])
            recipes.append(dict(pair_id=parent, condition=arm, recipe_id=group[0]['recipe_id'], **arms[arm]))
        aim, control = arms[treatment], arms['control']
        comparison = dict(pair_id=parent, metrics=_difference(aim['metrics'], control['metrics']),
                          by_shot={shot: _difference(outcome, control['by_shot'][shot])
                                   for shot, outcome in aim['by_shot'].items()},
                          by_seed={str(seed): _difference(by_seed[treatment][seed], by_seed['control'][seed])
                                   for seed in campaign['confirmation_seeds']})
        comparisons.append(comparison)
    average = _summarize([dict(item['metrics'], by_shot=item['by_shot']) for item in comparisons])
    result = dict(format_version=1, stage=stage, suite=evaluations[0]['suite'], candidates=candidates,
                  recipes=sorted(recipes, key=_rank))
    result[f'paired_{treatment}_minus_control'] = comparisons
    result[f'average_{treatment}_minus_control'] = average
    # Validation picks each arm's best recipe; the test reports on those and the originals
    if stage == 'validation':
        result['winners'] = [min((item for item in recipes if item['condition'] == arm), key=_rank)
                             for arm in ('control', treatment)]
    else:
        validation = stage_result(root, 'validation')
        result['winners'] = validation['winners']
        result['validation_sha256'] = checksum(root / 'validation/collected.json')
        result['selected_held_out_recipes'] = [
            item for item in recipes if item['recipe_id'] in {winner['recipe_id'] for winner in validation['winners']}]
        originals = [item for item in candidates if item['condition'] == 'original']
        # Every original parent must have been evaluated
        if sorted(item['pair_id'] for item in originals) != sorted(parents):
            raise ValueError('Held-out report requires all original parents')
        result['original_parents'] = {item['pair_id']: item['validation'] for item in originals}
        metrics = average['metrics']
        result['scoring_improved'] = metrics['goal_difference_per_100'] > 0 and metrics['goal_scored_rate'] > 0
    return result


def main():
    """Write the aim or scoring-curriculum campaign configuration JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, action='append')
    parser.add_argument('--scoring-curriculum', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    # Scoring reads several bundles; the aim study reads exactly one
    if args.scoring_curriculum:
        bundle = args.bundle or SCORING_BUNDLES
    else:
        if args.bundle and len(args.bundle) != 1:  # more than one bundle given
            parser.error('Aim comparison uses one bundle')
        bundle = args.bundle[0] if args.bundle else BUNDLE
    write(args.output, configuration(bundle, args.smoke, scoring=args.scoring_curriculum))


# Run as a script
if __name__ == '__main__':
    main()

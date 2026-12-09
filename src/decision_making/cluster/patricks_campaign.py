# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Paired scratch/transfer and defense-mode campaign for patricks_env."""
import argparse
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from statistics import mean

from .experiments import REPO, checksum, code_fingerprint, digest, initialization, read, source_config, write
from .return_campaign import ARCHITECTURES, BUNDLE, PARENTS

STAGES = ('pilot', 'return-search', 'return-confirm', 'validation', 'test')
MODES = ('learned', 'enforced')
PILOT_STEPS = 16_384
SEARCH_STEPS = 262_144
CONFIRM_STEPS = 1_048_576
DEVELOPMENT_START = 104_000_000
VALIDATION_START = 104_010_000
TEST_START = 104_020_000
DIAGNOSTIC_START = 104_030_000


def configuration(bundle, *, smoke=False):
    """Build the campaign JSON: env config, ranked parents, search space, evaluation suites."""
    config = read(REPO / 'decision_making/rl/configs/patricks_env.json')
    index = {item['label']: item['sha256'] for item in read(bundle / 'index.json')['models']}
    parents = []
    # Load each ranked parent checkpoint as a transfer initialization
    for label in PARENTS:
        init = initialization(bundle / 'checkpoints' / f'{label}.pt', reset_exploration=True)
        # Refuse a checkpoint that differs from the bundle index
        if init['source_sha256'] != index[label]:
            raise ValueError(f'Ranked checkpoint checksum mismatch: {label}')
        init['diagnostic_seed_start'] = DIAGNOSTIC_START
        parents.append(dict(label=label, initialization=init))
    space = read(REPO / 'decision_making/cluster/search_space.json')
    del space['network.hidden_sizes']
    space['ppo.gamma']['choices'] = [.99, .995, .999]
    return dict(
        workflow=dict(type='patricks-env', stages=['pilot'] if smoke else list(STAGES), smoke_only=smoke),
        config=config, parents=parents, space=space, device='cpu',
        search_seed=20261130, confirmation_seeds=[601, 701, 801],
        evaluation=dict(validation=dict(seed_start=VALIDATION_START, episodes=300),
                        test=dict(seed_start=TEST_START, episodes=600),
                        probe_limit=1, bootstrap_samples=1000),
        slurm=dict(partition='compsci', cpus=8, controller_cpus=8, mem_gb=16, time=None, concurrency=0))


def resolve(campaign):
    """Validate the env, CPU layout and parents, then pin the resolved config and code fingerprint."""
    from contextlib import closing
    from decision_making.rl.train_ppo import _resolve_config, make_env
    from decision_making.rl.transfer import planned_xy_adapter

    config = _resolve_config(campaign['config'])
    # Reject campaigns whose env, CPU layout or parent order is wrong
    if config['environment'] != 'patricks_env' or config['interface_version'] != 3:
        raise ValueError('patricks-env campaign requires the patricks_env XY interface')
    if (campaign['slurm']['cpus'] != 8 or campaign['slurm'].get('controller_cpus') != 8
            or config['execution'] != dict(rollout_workers=7, evaluation_workers=7)):
        raise ValueError('patricks-env campaign requires eight CPUs and seven rollout workers')
    if tuple(parent['label'] for parent in campaign['parents']) != PARENTS:
        raise ValueError('Expected all five ranked XY parents in bundle order')
    with closing(make_env(config)) as target:
        # Check every parent still matches and can transfer into patricks_env
        for parent in campaign['parents']:
            init = parent['initialization']
            # Parent checkpoint must be unchanged since configuration
            if checksum(init['source']) != init['source_sha256']:
                raise ValueError(f"Parent changed: {parent['label']}")
            source = _resolve_config(source_config(init), checkpoint=True)
            with closing(make_env(source)) as env:
                planned_xy_adapter(source, config, env, target)
            hidden = source['network']['hidden_sizes']
            # Only XY interception parents with a searched architecture qualify
            if source['environment'] != 'interception_2d' or source['interface_version'] != 3 or hidden not in ARCHITECTURES:
                raise ValueError(f"Incompatible interception parent: {parent['label']}")
            parent['hidden_sizes'] = hidden
    campaign['config'] = config
    campaign['code_fingerprint'] = code_fingerprint()
    return campaign


def _train(campaign, config, *, mode, steps, seed, recipe, parent=None, **labels):
    """Build one training task for a defense mode, from scratch or a parent checkpoint."""
    from decision_making.rl.curriculum import preset

    config = deepcopy(config)
    config['seed'] = seed
    config['environment_kwargs']['defense_mode'] = mode
    config['training'].update(total_steps=steps, evaluation_seed_start=DEVELOPMENT_START)
    smoke = campaign['workflow']['smoke_only']
    # Smoke runs evaluate on only a few episodes
    if smoke:
        config['training']['evaluation_episodes'] = 8
    evaluation_config = deepcopy(config)
    evaluation_config.pop('curriculum', None)
    config['curriculum'] = preset('patricks_env', steps)
    label = parent['label'] if parent else 'scratch'
    labels = dict(labels, condition=f'{mode} / {label}', role=mode,
                  recipe_id=recipe, pair_id=label, seed=seed)
    return dict(kind='train', config=config, evaluation_config=evaluation_config,
                initialization=parent['initialization'] if parent else initialization(), **labels)


def _pilot(campaign):
    """Short timing runs: each defense mode, from scratch and from the first parent."""
    parent = campaign['parents'][0]
    base = deepcopy(campaign['config'])
    base['network']['hidden_sizes'] = parent['hidden_sizes']
    steps = 16 if campaign['workflow']['smoke_only'] else PILOT_STEPS
    return [_train(campaign, base, mode=mode, steps=steps, seed=501, recipe='pilot', parent=source)
            for mode in MODES for source in (None, parent)]


def _search(campaign):
    """Sample three hyperparameter trials per architecture, paired by source and defense mode."""
    from .campaign import expand_trials

    tasks = []
    # One search branch per network architecture
    for architecture, hidden in enumerate(ARCHITECTURES):
        config = deepcopy(campaign['config'])
        config['network']['hidden_sizes'] = hidden
        sampled = expand_trials([dict(kind='sweep', config=config, space=campaign['space'],
                                      trials=3, initialization=initialization())],
                                campaign['search_seed']+architecture)
        sources = [None] + [p for p in campaign['parents'] if p['hidden_sizes'] == hidden]
        # Each trial trains from scratch and from every matching parent, in both defense modes
        for trial_index, trial in enumerate(sampled):
            recipe = f'architecture-{architecture}-trial-{trial_index}'
            for source_index, source in enumerate(sources):  # scratch, then each parent
                for mode_index, mode in enumerate(MODES):  # learned and enforced defense
                    tasks.append(_train(campaign, trial['config'], mode=mode, steps=SEARCH_STEPS,
                                        seed=501, recipe=recipe, parent=source, trial_index=trial_index,
                                        search_branch=architecture*16 + source_index*2 + mode_index))
    return tasks


def _confirmation(campaign, candidates):
    """Rerun the best scratch recipe and two best transfer recipes on three seeds each."""
    # Every search run must have finished its full budget
    if len(candidates) != 54 or any(c['final_steps'] != SEARCH_STEPS for c in candidates):
        raise ValueError('Confirmation requires all 54 full-budget searches')
    groups = {}
    # Group search runs by (source, recipe) so both defense modes score together
    for candidate in candidates:
        group = groups.setdefault((candidate['pair_id'], candidate['recipe_id']), [])
        group.append(candidate)
    # Each group needs exactly one learned and one enforced run
    if any(sorted(item['role'] for item in pair) != sorted(MODES) for pair in groups.values()):
        raise ValueError('Search results lack paired defense runs')
    ordered = sorted(groups, key=lambda key: (-mean(item['score'] for item in groups[key]), key))
    recipes = [key for key in ordered if key[0] == 'scratch'][:1]
    recipes += [key for key in ordered if key[0] != 'scratch'][:2]
    parents = {parent['label']: parent for parent in campaign['parents']}
    return [_train(campaign, item['config'], mode=item['role'], steps=CONFIRM_STEPS, seed=seed,
                   recipe=recipe, parent=parents.get(parent), selected_from=item['id'])
            for parent, recipe in recipes for item in groups[parent, recipe]
            for seed in campaign['confirmation_seeds']]


def _evaluation_tasks(campaign, candidates, stage):
    """Evaluate each confirmed policy in its own defense mode, plus a goal-cover baseline."""
    from .pool import schedule

    common = deepcopy(campaign['config'])
    common.pop('curriculum', None)
    common['execution'].update(rollout_workers=1, evaluation_workers=8)
    suite = campaign['evaluation'][stage]
    # Confirmation must have produced all 18 policies
    if len(candidates) != 18:
        raise ValueError('Evaluation requires 18 confirmed policies')
    tasks = []
    # One evaluation task per confirmed policy
    for candidate in candidates:
        config = deepcopy(common)
        config['environment_kwargs']['defense_mode'] = candidate['role']
        tasks.append(dict(kind='evaluate', candidates=[candidate], config=config, suite=suite, probes=False))
    baseline = deepcopy(common)
    baseline['environment_kwargs']['defense_mode'] = 'goal_cover'
    fast = [row for row in schedule(suite, common) if row['feed'] == 'fast']
    tasks.append(dict(kind='patricks-goal-cover', candidate=candidates[0], config=baseline, episodes=fast))
    return tasks


def build_tasks(campaign, root, stage):
    """Return the task list for a stage, using the previous stage's results."""
    from .campaign import stage_result

    stages = campaign['workflow']['stages']
    # Smoke campaigns only offer the pilot stage
    if stage not in stages:
        raise ValueError(f'Stage unavailable: {stage}')
    # The pilot needs no earlier results
    if stage == 'pilot':
        return _pilot(campaign)
    previous = stage_result(root, stages[stages.index(stage)-1])
    # Dispatch the training stages; validation and test fall through to evaluation
    if stage == 'return-search':
        return _search(campaign)
    if stage == 'return-confirm':  # reruns the best search recipes
        return _confirmation(campaign, previous['candidates'])
    # Before the test, make sure the frozen validation winner was not touched
    if stage == 'test' and previous.get('winner'):
        winner = next(item for item in previous['candidates'] if item['id'] == previous['winner'])
        if checksum(winner['checkpoint']) != winner['checkpoint_sha256']:  # checkpoint edited since validation
            raise ValueError('Frozen winner checkpoint changed before test')
    return _evaluation_tasks(campaign, previous['candidates'], stage)


def evaluate_goal_cover(task, attempt, device):
    """Run the scripted goal-cover baseline on fast shots and return the seeds it saved."""
    from decision_making.rl.evaluate import evaluate, load_agent
    from decision_making.rl.train_ppo import make_env

    candidate = task['candidate']
    # The borrowed policy checkpoint must be unchanged
    if checksum(candidate['checkpoint']) != candidate['checkpoint_sha256']:
        raise ValueError('Baseline configuration checkpoint changed')
    agent, _ = load_agent(Path(candidate['checkpoint']), device=device)
    # Actions from this network are always overridden in goal-cover mode.
    env = make_env(task['config'])
    records = []
    episodes = task['episodes']
    try:
        evaluate(agent, env, [row['seed'] for row in episodes],
                 options_schedule=[{'feed': row['feed']} for row in episodes], episode_records=records)
    finally:
        env.close()
    write(attempt / 'goal_cover_episodes.json', records)
    return dict(goal_cover=[row['seed'] for row in records
                           if row['contacted'] and not row['goals_conceded']])


def _pair_differences(left, right, left_records, right_records):
    """Subtract two policies' summaries, overall and per shot feed, on identical episodes."""
    from decision_making.rl.patricks_env import by_feed, summarize

    # A paired difference is only valid on the same starts
    if [(row['seed'], row['shot_type'], row.get('crawl_band'), row['initially_feasible'])
        for row in left_records] != [
        (row['seed'], row['shot_type'], row.get('crawl_band'), row['initially_feasible']) for row in right_records]:
        raise ValueError('Paired policies must use the same fixed starts and feasibility labels')

    def subtract(a, b):
        """Difference of every metric both summaries define."""
        return {key: a[key] - b[key] for key in a if key != 'episodes'
                and a[key] is not None and b[key] is not None}

    a, b = by_feed(left_records), by_feed(right_records)
    return dict(left=left['id'], right=right['id'],
                difference=subtract(summarize(left_records), summarize(right_records)),
                by_shot={feed: subtract(a[feed], b[feed]) for feed in a})


def _training_pairs(candidates):
    """Pair each transfer run with its scratch control and report the return difference."""
    controls = {(row['recipe_id'], row['role'], row['seed']): row for row in candidates if row['pair_id'] == 'scratch'}
    pairs = []
    # Match transfer runs to the scratch run with the same recipe, mode and seed
    for row in candidates:
        if row['pair_id'] != 'scratch':  # transfer runs only
            baseline = controls[row['recipe_id'], row['role'], row['seed']]
            pairs.append(dict(transfer=row['id'], scratch=baseline['id'],
                              parent=row['pair_id'], defense_mode=row['role'],
                              mean_return_difference=row['score']-baseline['score']))
    return pairs


def collect(campaign, root, stage, outputs):
    """Summarize a stage: training reports, or qualification, paired differences and the winner."""
    from .campaign import stage_result, training_collection
    from .pool import export_pool

    # Training stages: pilot, search and confirmation
    if stage in STAGES[:3]:
        candidates = [item for output in outputs for item in output['candidates']]
        # Final checkpoints must match the hashes the workers recorded
        for candidate in candidates:
            if checksum(candidate['checkpoint']) != candidate['checkpoint_sha256']:
                raise ValueError('Final checkpoint changed')
        report = training_collection(stage, candidates)
        # The pilot records per-transition timing for budgeting later stages
        if stage == 'pilot':
            summaries = [read(Path(x['run_directory']) / 'summary.json') for x in candidates]
            report['timing'] = dict(
                seconds_per_transition=max((s['phase_seconds']['rollout'] + s['phase_seconds']['optimization'])
                                           / s['environment_steps'] for s in summaries),
                evaluation_seconds=max(s['phase_seconds']['evaluation'] / 2 for s in summaries),
                pilot_elapsed_seconds=max(item['elapsed_seconds'] for item in candidates))
        # The search also reports transfer-minus-scratch returns
        if stage == 'return-search':
            report['paired_transfer_minus_scratch'] = _training_pairs(candidates)
        return report

    evaluations = [output['evaluation'] for output in outputs if 'evaluation' in output]
    goal_cover, = [set(output['goal_cover']) for output in outputs if 'goal_cover' in output]
    suite = evaluations[0]['suite']
    # All policies must share one evaluation schedule for paired comparison
    if any(evaluation['suite'] != suite for evaluation in evaluations):
        raise ValueError('Policies must use the same paired evaluation schedule')
    candidates = [item for evaluation in evaluations for item in evaluation['candidates']]
    records = {item['id']: read(item['episode_records']) for item in candidates}
    # Score defense on the shots goal-cover saved, then check qualification thresholds
    for item in candidates:
        eligible = [row for row in records[item['id']] if row['seed'] in goal_cover]
        score = item['validation']
        score['defensive_baseline_save_episodes'] = len(eligible)
        score['defensive_concession_rate'] = (
            sum(row['goals_conceded'] for row in eligible) / len(eligible) if eligible else None)
        infeasible = [row for row in eligible if not row['initially_feasible']]
        score['defensive_infeasible_save_episodes'] = len(infeasible)
        score['defensive_infeasible_concession_rate'] = (
            sum(row['goals_conceded'] for row in infeasible) / len(infeasible) if infeasible else None)
        failures = [name for name, rate, target in (
            ('overall feasible return', score['feasible_return_rate'], .80),
            *((name, group['feasible_return_rate'], .70) for name, group in score['by_shot'].items()
              if not name.startswith('crawl_') or name == 'crawl_direct'
              if group['initially_feasible_episodes']),
        ) if rate is None or rate < target]
        # Crawl-speed shots must be covered at all
        if not score['by_shot'].get('crawl_direct', {}).get('initially_feasible_episodes'):
            failures.append('crawl-speed feasible coverage')
        # Concede at most 5% of the shots goal-cover saved
        if score['defensive_concession_rate'] is None or score['defensive_concession_rate'] > .05:
            failures.append('defensive concessions')
        item['qualified'] = not failures
        item['qualification_failures'] = failures

    defense_pairs, transfer_pairs = [], []
    # Pair policies trained on the same seed
    for a, b in combinations(candidates, 2):
        if a['seed'] != b['seed']:  # only same-seed pairs compare
            continue
        # Same recipe and source, other mode: enforced minus learned; else transfer minus scratch
        if a['recipe_id'] == b['recipe_id'] and a['pair_id'] == b['pair_id'] and a['role'] != b['role']:
            left, right = (a, b) if a['role'] == 'enforced' else (b, a)
            defense_pairs.append(_pair_differences(left, right, records[left['id']], records[right['id']]))
        elif a['role'] == b['role'] and ((a['pair_id'] == 'scratch') != (b['pair_id'] == 'scratch')):
            left, right = (a, b) if b['pair_id'] == 'scratch' else (b, a)
            transfer_pairs.append(dict(_pair_differences(left, right, records[left['id']], records[right['id']]),
                                       same_recipe=left['recipe_id'] == right['recipe_id']))

    report = dict(format_version=1, stage=stage, candidates=candidates, suite=suite,
                  paired_suite_id=digest(suite), baseline_saved_seeds=sorted(goal_cover),
                  paired_enforced_minus_learned=defense_pairs, paired_transfer_minus_scratch=transfer_pairs)
    # The test reports on the winner validation already froze
    if stage == 'test':
        report['winner'] = stage_result(root, 'validation')['winner']
        return report

    winner = min((item for item in candidates if item['qualified']),
                 key=lambda item: (item['validation']['goal_conceded_rate'],
                                  -item['validation']['feasible_return_rate'], item['id']), default=None)
    report['winner'] = winner['id'] if winner else None
    # Export the validation winner as a one-policy pool
    if winner:
        destination = Path(root) / stage / 'export'
        # A rerun must agree with the pool already exported
        if destination.exists():
            selected, = read(destination / 'pool.json')['selected']
            if selected['id'] != winner['id'] or checksum(selected['checkpoint']) != winner['checkpoint_sha256']:  # stale export
                raise ValueError('Existing pool disagrees with the frozen winner')
        else:
            export_pool(dict(config=campaign['config'], candidates=[winner], distances=[[0.]]),
                        dict(min_success_rate=0., min_size=1, max_size=1, tolerance=0.), destination)
        report['pool'] = str(destination / 'pool.json')
    return report


def main():
    """Write the campaign configuration JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, default=BUNDLE)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    write(args.output, configuration(args.bundle, smoke=args.smoke))


# Run as a script
if __name__ == '__main__':
    main()

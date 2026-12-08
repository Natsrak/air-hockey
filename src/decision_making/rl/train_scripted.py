# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Run the two-parent scripted-opponent campaign, one CLI stage task at a time."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from decision_making import portable_lock as fcntl
from itertools import product
import os
from pathlib import Path

import numpy as np
import torch

from decision_making.cluster.experiments import REPO, MODELS, checksum, code_fingerprint, digest, read, write
from .evaluate import load_agent
from .ppo_agent import PPOAgent
from .scripted_curriculum import MIXTURES, SHOTS, ScriptedRallyEnv, campaign_environment
from .scripted_shot_calibration import SPLITS, calibrate, controlled_attempt, physical_catalog
from .train_ppo import _restore_rng_state, collect_rollout, save_checkpoint
from .train_self_play import RECIPES


PARENT_IDS = (133, 185)
PARENT_PATHS = {133: MODELS / 'other_runs/campaign_3.2/xy_selfplay185_task133_step000262144.pt',
                185: MODELS / 'campaign_3/xy_selfplay185_task185_step000262144.pt'}
CELLS = tuple((phase, shot) for phase, mixture in enumerate(MIXTURES)
              for shot, probability in zip(SHOTS, mixture) if probability)
DRILL_CELLS = tuple(product(('development', 'held_out'), (False, True), SHOTS[1:]))
SEEDS = dict(calibration=461_000, train_catalog=462_000, development_catalog=463_000,
             held_out_catalog=464_000, development_feeds=465_000, held_out_feeds=466_000,
             screen=467_000, confirmation=468_000, development_live=469_000,
             held_out_live=470_000)
SCREEN = tuple(product(PARENT_IDS, range(len(RECIPES)), range(3)))
STAGES = ('prepare', 'pilot', 'feeds', 'freeze', 'baseline', 'screen', 'select',
          'confirm', 'final', 'report')


def parent_path(parent):
    return PARENT_PATHS[parent]


def report_path(root, stage, task):
    return root / stage / f'{task:03d}.json'


def prepare(root, smoke):
    root.mkdir(parents=True, exist_ok=True)
    spec = dict(version=1, smoke=smoke, seeds=SEEDS, mixtures=MIXTURES, recipes=RECIPES,
                parents={str(p): checksum(parent_path(p)) for p in PARENT_IDS},
                screen_steps=32 if smoke else 262_144,
                confirmation_steps=32 if smoke else 1_048_576,
                live_per_phase=dict(development=4 if smoke else 75, held_out=4 if smoke else 150),
                banks_per_cell=dict(development=2 if smoke else 50, held_out=2 if smoke else 100),
                pilot_cells=CELLS, drill_cells=DRILL_CELLS, code=code_fingerprint(),
                reward=dict(corner_stall_rate=0., terminal_corner_stall=0., corner_position_rate=.50),
                bank_launch_range_m_s=(3., 4.), phase_fractions=(.25, .25, .25, .25))
    spec_path = root / 'spec.json'
    if spec_path.exists():
        if digest(read(spec_path)) != digest(spec):
            raise ValueError('Run root already has a different spec or code fingerprint')
    else:
        write(spec_path, spec)


def checked_parent(spec, parent):
    paths = spec.get('parent_paths')
    path = Path(paths[str(parent)]) if paths else parent_path(parent)
    if checksum(path) != spec['parents'][str(parent)]:
        raise ValueError(f'Parent task {parent} does not match the frozen hash')
    return path


def prepare_shots(root, spec, stage, task):
    agent, config = load_agent(checked_parent(spec, PARENT_IDS[0]))
    env = ScriptedRallyEnv(agent, config)
    try:
        if stage == 'pilot':
            phase, shot = CELLS[task]
            profile, reliability = calibrate(env, phase, shot, rng_for('calibration', task), smoke=spec['smoke'])
            catalogs = {split: physical_catalog(env, phase, shot, profile,
                                                rng_for(f'{split}_catalog', task), smoke=spec['smoke'])
                        for split in SPLITS}
            results = dict(phase=phase, shot=shot, profile=profile.as_dict(),
                           reliability=reliability, catalogs=catalogs)
        else:
            split, far, shot = DRILL_CELLS[task]
            rng = rng_for(f'{split}_feeds', task)
            results = dict(split=split, rows=[controlled_attempt(env, rng, far, shot, i % 3)
                                            for i in range(spec['banks_per_cell'][split])])
        write(report_path(root, stage, task), results)
    finally:
        env.close()


def rng_for(block, task, seeds=SEEDS):
    return np.random.default_rng(np.random.SeedSequence([seeds[block], task]))


def freeze(root, spec):
    pilot = [read(report_path(root, 'pilot', t)) for t in range(len(CELLS))]
    drills = [read(report_path(root, 'feeds', t)) for t in range(len(DRILL_CELLS))]
    medians = {(row['phase'], row['shot']): np.median([
        shot['launch_speed'] for rows in row['catalogs']['train'].values() for shot in rows
    ]) for row in pilot}
    for stage in range(1, 4):
        for shot in SHOTS:
            current, earlier = (stage, shot), (stage - 1, shot)
            if current in medians and earlier in medians and medians[current] <= medians[earlier]:
                raise ValueError(f'Phase {stage} {shot} was no faster than its previous phase')
    catalogs = {split: [{row['shot']: row['catalogs'][split] for row in pilot if row['phase'] == phase}
                        for phase in range(4)] for split in SPLITS}
    feeds = {split: [feed for entry in drills if entry['split'] == split for feed in entry['rows']]
             for split in ('development', 'held_out')}
    write(root / 'manifest.json', dict(spec=spec, catalogs=catalogs, feeds=feeds,
                                      pilot=[{k: v for k, v in row.items() if k != 'catalogs'} for row in pilot]))


def run_episode(env, agent, seed, options):
    observation, meta = env.reset(seed=seed, options=options)
    if getattr(env, 'forecast', None) is not None:
        initial_forecast_calls = env.forecast.calls
        initial_forecast_seconds = env.forecast.seconds
    reward = 0.
    while True:
        observation, increment, ended, truncated, info = env.step(agent.predict(observation))
        reward += increment
        if ended or truncated:
            row = dict(learner_far=meta['learner_far'], phase=meta['curriculum_phase'],
                        planned_shot=meta['shot'], outcome=info['outcome'], reward=reward,
                        launch_speed=env.first_shot_speed,
                        observed_arrival_speed=env.flight.arrival_speed,
                        first_shot_rails=env.flight.hits, learner_outgoing_speeds=env.outgoing,
                        learner_forward_release_speeds=env.outgoing_forward,
                        learner_commands=env.controller.commands, learner_rejections=env.controller.rejections)
            if hasattr(env, 'followup_shots'):
                row['opponent_followups'] = env.followup_shots
            if getattr(env, 'forecast', None) is not None:
                row.update(seed=seed, goal_bound_releases=env.offense.releases,
                           forecast_calls=env.forecast.calls - initial_forecast_calls,
                           forecast_seconds=env.forecast.seconds - initial_forecast_seconds)
            return row


def evaluation_schedule(spec, feeds, split):
    rng = rng_for(f'{split}_live', 0, spec['seeds'])
    rallies = []
    for phase in range(4):
        count = spec['live_per_phase'][split]
        # Largest-remainder apportionment preserves the configured mixtures.
        raw = np.asarray(spec.get('mixtures', MIXTURES)[phase]) * count
        slots = raw.astype(int)
        for index in np.argsort(-(raw - slots), kind='stable')[:count - sum(slots)]:
            slots[index] += 1
        for index, (shot, total) in enumerate(zip(SHOTS, slots)):
            for i in range(total):
                far = bool((i + index + phase) % 2)
                rallies.append((phase, int(rng.integers(2**32)), dict(learner_far=far, shot=shot), None))
    for feed in feeds:
        options = {k: feed[k] for k in ('learner_far', 'shot', 'feed')}
        rallies.append((feed.get('phase', 3), int(rng.integers(2**32)), options, feed))
    return rallies


def evaluate_rallies(task):
    checkpoint, catalog, spec, schedule = task
    torch.set_num_threads(1)
    agent, config = load_agent(checkpoint)
    env = campaign_environment(agent, config, spec, catalog)
    try:
        rows = []
        for phase, seed, options, feed in schedule:
            env.set_phase(phase)
            row = run_episode(env, agent, seed, options)
            if feed is not None:
                row.update(reference_arrival_speed=feed['arrival_speed'],
                           reference_bounce_y=feed['first_bounce_y'],
                           protocol=feed.get('protocol', 'previous_launch'))
                if 'segment' in feed:
                    row.update(segment=feed['segment'], opening_method=feed['method'],
                               reference_bounce_speed=feed['first_bounce_speed'])
            elif 'opening_index' in options:
                pool = catalog[phase][options['shot']][str(int(options['learner_far']))]
                opening = pool[options['opening_index']]
                row.update(segment=opening['segment'], opening_method=opening['method'],
                           reference_arrival_speed=opening['arrival_speed'],
                           reference_bounce_y=opening['first_bounce_y'],
                           reference_bounce_speed=opening['first_bounce_speed'],
                           reference_last_bounce_y=opening['last_bounce_y'],
                           reference_rail_target=opening['rail_target'],
                           reference_rails=opening['rails'])
            rows.append(row)
        return rows
    finally:
        env.close()


def evaluate(checkpoint, manifest, split):
    spec = manifest['spec']
    schedule = (manifest['evaluation_schedules'][split] if 'evaluation_schedules' in manifest
                else evaluation_schedule(spec, manifest['feeds'][split], split))
    opponent = spec.get('opponent', 'gantry')
    workers = min(8, int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))) if opponent == 'aggressive_human' else 1
    batches = [(checkpoint, manifest['catalogs'][split], spec, schedule[i::workers])
               for i in range(workers)]
    if workers == 1:
        outputs = [evaluate_rallies(batches[0])]
    else:
        from multiprocessing import get_context
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as executor:
            outputs = list(executor.map(evaluate_rallies, batches))
    # Restore schedule order so serial and parallel outputs are comparable.
    rows = [outputs[i % workers][i // workers] for i in range(len(schedule))]
    return summarize([r for r in rows if 'protocol' not in r], [r for r in rows if 'protocol' in r])


def summarize(live, drills):
    counts = Counter(row['outcome'] for row in live)
    drill_counts = Counter(row['outcome'] for row in drills)
    by_rail_speed = {}
    for row in drills:
        speed = row['reference_arrival_speed']
        band = f'{int(speed)}–{int(speed) + 1} m/s'
        group = by_rail_speed.setdefault(row['planned_shot'], {}).setdefault(band, [0, 0])
        group[0] += int(row['outcome'] == 'conceded')
        group[1] += 1
    protocols = {}
    for row in drills:
        rails = protocols.setdefault(row.get('protocol', 'previous_launch'), {})
        counts_by_rail = rails.setdefault(row['planned_shot'], dict(count=0, conceded=0))
        counts_by_rail['count'] += 1
        counts_by_rail['conceded'] += row['outcome'] == 'conceded'
    commands = sum(row['learner_commands'] for row in live)
    rejections = sum(row['learner_rejections'] for row in live)
    live_shots = {shot: dict(Counter(row['outcome'] for row in live if row['planned_shot'] == shot))
                  for shot in SHOTS}
    return dict(live_goal_difference=(counts['scored'] - counts['conceded']) / len(live),
                learner_commands=commands, learner_rejections=rejections,
                rejection_rate=rejections / commands if commands else None,
                outgoing_speed=speed_summary([v for row in live for v in row['learner_outgoing_speeds']]),
                live_outcomes_by_shot=live_shots, drills_by_protocol=protocols,
                fast_bank_concession_rate=drill_counts['conceded'] / len(drills),
                live_outcomes=dict(counts), drill_outcomes=dict(drill_counts),
                live_outcomes_by_phase={str(phase): dict(Counter(row['outcome'] for row in live
                                                                if row['phase'] == phase))
                                        for phase in range(4)},
                fast_bank_by_rail_arrival={rail: {band: dict(conceded=pair[0], count=pair[1], rate=pair[0] / pair[1])
                                                for band, pair in groups.items()}
                                           for rail, groups in by_rail_speed.items()},
                outgoing_speed_by_live_outcome={
                    outcome: speed_summary([speed for row in live if row['outcome'] == outcome
                                            for speed in row['learner_outgoing_speeds']])
                    for outcome in sorted(counts)
                },
                live=live, fast_banks=drills)


def speed_summary(speeds):
    return dict(count=len(speeds), median=float(np.median(speeds)) if speeds else None,
                p90=float(np.quantile(speeds, .90)) if speeds else None)


def train(root, stage, task, manifest, parent, recipe_id, replicate, *, offense_arm=None,
          forward_speed_cap=None):
    spec = manifest['spec']
    if offense_arm is not None:
        spec = dict(spec, offense_arm=offense_arm)
    if forward_speed_cap is not None:
        spec = dict(spec, forward_speed_cap=forward_speed_cap)
    confirmation = stage == 'confirm'
    budget = spec['confirmation_steps' if confirmation else 'screen_steps']
    seed = spec['seeds']['confirmation' if confirmation else 'screen'] + replicate
    folder = root / stage / f'task-{task:03d}'
    checkpoint = folder / 'policy.pt'
    parent_checkpoint = checked_parent(spec, parent)
    source, config = load_agent(parent_checkpoint)
    config = deepcopy(config)
    config['seed'] = seed
    recipe = dict(RECIPES[recipe_id])
    config['network']['initial_std'] = recipe.pop('exploration_std')
    config['ppo'].update(recipe)
    if spec['smoke']:
        config['ppo'].update(rollout_steps=8, batch_size=4, update_epochs=1)
    identity = dict(parent=parent, recipe=recipe_id, replicate=replicate, seed=seed, stage=stage,
                    manifest_sha256=checksum(root / 'manifest.json'))
    if offense_arm is not None:
        identity['offense_arm'] = offense_arm
    if forward_speed_cap is not None:
        identity['forward_speed_cap'] = forward_speed_cap
    torch.manual_seed(seed)
    learner = PPOAgent(8, 2, config)
    learner.network.actor.load_state_dict(source.network.actor.state_dict())
    del source
    env = campaign_environment(learner, config, spec, manifest['catalogs']['train'], training_steps=budget)
    steps = updates = 0
    episode_counts = Counter()
    forecast_calls, forecast_seconds = 0, 0.
    try:
        if checkpoint.exists():
            payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
            resume = payload['self_play_state']
            if resume['identity'] != identity:
                raise ValueError('Checkpoint identity does not match this run')
            learner.load_state_dict(payload['agent'])
            _restore_rng_state(payload['rng'])
            steps, updates = payload['environment_steps'], payload['update_count']
            env.transitions = steps
            env.episode_index = resume['episode_index']
            episode_counts.update(resume['outcomes'])
            forecast_calls = resume.get('forecast_calls', 0)
            forecast_seconds = resume.get('forecast_seconds', 0.)
        observation, _ = env.reset(seed=int(np.random.SeedSequence([seed, steps]).generate_state(1)[0]))
        episode_reward, episode_length = 0., 0
        while steps < budget:
            stride = min(learner.buffer.capacity, budget - steps)
            observation, episode_reward, episode_length, completed = collect_rollout(
                learner, env, observation, episode_reward, episode_length, stride)
            learner.update()
            steps += stride
            updates += 1
            episode_counts.update(row['outcome'] for row in completed)
            if steps == budget or updates % 8 == 0:
                state = dict(identity=identity, episode_index=env.episode_index, outcomes=dict(episode_counts))
                if getattr(env, 'forecast', None) is not None:
                    state.update(forecast_calls=forecast_calls + env.forecast.calls,
                                 forecast_seconds=forecast_seconds + env.forecast.seconds)
                save_checkpoint(checkpoint, learner, config, environment_steps=steps, update_count=updates,
                                best_success_rate=-float('inf'), self_play_state=state)
                print(f'{stage} task {task}: {steps}/{budget} transitions', flush=True)
    finally:
        env.close()

    result = dict(identity, checkpoint=str(checkpoint), sha256=checksum(checkpoint),
                  steps=steps, outcomes=dict(episode_counts))
    if getattr(env, 'forecast', None) is not None:
        result.update(forecast_calls=forecast_calls + env.forecast.calls,
                      forecast_seconds=forecast_seconds + env.forecast.seconds)
    if not confirmation:
        result['metrics'] = evaluate(checkpoint, manifest, 'development')
    write(report_path(root, stage, task), result)


def select(root):
    baselines = {parent: read(report_path(root, 'baseline', i)) for i, parent in enumerate(PARENT_IDS)}
    screen = [read(report_path(root, 'screen', task)) for task in range(len(SCREEN))]
    selections = {}
    for parent, baseline in baselines.items():
        candidates = []
        baseline_goal_difference = baseline['metrics']['live_goal_difference']
        for recipe in range(len(RECIPES)):
            runs = [row['metrics'] for row in screen if row['parent'] == parent and row['recipe'] == recipe]
            if len(runs) != 3:
                raise ValueError(f'Incomplete recipe {recipe} for parent {parent}')
            defense = sum(row['fast_bank_concession_rate'] for row in runs) / len(runs)
            goal_difference = sum(row['live_goal_difference'] for row in runs) / len(runs)
            # Account for floating-point mean of exact integer counts on the shared schedule.
            eligible = goal_difference >= baseline_goal_difference - 1e-12
            candidates.append(dict(recipe=recipe, eligible=eligible,
                                   fast_bank_concession_rate=defense, live_goal_difference=goal_difference))
        ranked = sorted(candidates, key=lambda row: (not row['eligible'], row['fast_bank_concession_rate'],
                                                     -row['live_goal_difference'], row['recipe']))
        selections[str(parent)] = dict(selected=ranked[0]['recipe'] if ranked[0]['eligible'] else None,
                                       baseline_goal_difference=baseline_goal_difference, recipes=ranked)
    write(root / 'selection.json', selections)


def evaluation_task(root, spec, manifest, stage, task):
    if task < len(PARENT_IDS):
        parent = PARENT_IDS[task]
        result = dict(parent=parent, label='frozen', checkpoint=str(checked_parent(spec, parent)))
    else:
        source = read(report_path(root, 'confirm', task - len(PARENT_IDS)))
        if source.get('skipped'):
            write(report_path(root, stage, task), source)
            return
        result = dict(source, label='confirmation')
        if checksum(result['checkpoint']) != result['sha256']:
            raise ValueError('Confirmation checkpoint changed before held-out evaluation')
    split = 'development' if stage == 'baseline' else 'held_out'
    result['metrics'] = evaluate(result['checkpoint'], manifest, split)
    write(report_path(root, stage, task), result)


def final_report(root):
    rows = [read(report_path(root, 'final', task)) for task in range(8)]
    selections = read(root / 'selection.json')
    report = {}
    for parent in PARENT_IDS:
        frozen = next(row for row in rows if row['parent'] == parent and row.get('label') == 'frozen')
        confirmation = [row for row in rows if row['parent'] == parent and row.get('label') == 'confirmation']
        deltas = None
        if confirmation:
            deltas = {key: float(np.mean([row['metrics'][key] for row in confirmation]) - frozen['metrics'][key])
                      for key in ('fast_bank_concession_rate', 'live_goal_difference')}
        report[str(parent)] = dict(development_selection=selections[str(parent)], held_out_deltas=deltas,
                                   frozen=frozen, confirmation=confirmation)
    write(root / 'report.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--task', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    root, stage, task = args.output.resolve(), args.stage, args.task
    root.mkdir(parents=True, exist_ok=True)
    lock = root / 'locks' / f'{stage}-{task:03d}.lock'
    lock.parent.mkdir(exist_ok=True)
    with lock.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if stage == 'prepare':
            prepare(root, args.smoke)
            return
        spec = read(root / 'spec.json')
        if stage == 'freeze':
            freeze(root, spec)
        elif stage == 'select':
            select(root)
        elif stage == 'report':
            final_report(root)
        else:
            torch.set_num_threads(1)
            if stage in ('pilot', 'feeds'):
                prepare_shots(root, spec, stage, task)
                return
            manifest = read(root / 'manifest.json')
            if stage in ('baseline', 'final'):
                evaluation_task(root, spec, manifest, stage, task)
            elif stage == 'screen':
                train(root, stage, task, manifest, *SCREEN[task])
            elif stage == 'confirm':
                parent, replicate = tuple(product(PARENT_IDS, range(3)))[task]
                recipe = read(root / 'selection.json')[str(parent)]['selected']
                if recipe is None:
                    write(report_path(root, stage, task), dict(parent=parent, skipped=True))
                else:
                    train(root, stage, task, manifest, parent, recipe, replicate)


if __name__ == '__main__':
    main()

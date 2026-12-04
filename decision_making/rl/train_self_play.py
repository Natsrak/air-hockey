"""Train and rank full-rally PPO sweeps without submitting jobs."""
import argparse
from copy import deepcopy
from dataclasses import dataclass
import fcntl
from itertools import product
import math
import os
from pathlib import Path

import numpy as np
import torch

from decision_making.cluster.experiments import REPO, checksum, read, write
from decision_making.cluster.first_contact_speed_campaign import SUITES
from decision_making.cluster.pool import schedule
from .corner_starts import START_TYPES, START_WEIGHTS
from .evaluate import load_agent
from .ppo_agent import PPOAgent
from .self_play_env import CornerSelfPlayEnv, SelfPlayEnv
from .train_ppo import (_restore_rng_state, collect_rollout, make_env, save_checkpoint,
                        validate_device)


PARENTS = {
    401: 'f7c0618fdfddc075ff839d6bdd2cf68768efb59542c162bf2f4f023b655161cb',
    402: '6ec49d7df31579b2ac44e4f7bb140dd8ceb1ec3792fba9e3d370aef2473fd237',
}
RECIPES = tuple(dict(learning_rate=lr, gamma=gamma, exploration_std=std)
                for lr, gamma, std in product((5e-5, 2e-4), (.995, .999), (.12, .25)))
TRAIN_SEEDS = tuple(range(450_001, 450_013))
TASKS = tuple(dict(task=i, opponent=opponent, recipe=recipe, seed=seed)
              for i, (opponent, recipe, seed) in enumerate(
                  product(PARENTS, range(len(RECIPES)), TRAIN_SEEDS)))
SCREEN_STEPS = 262_144
EVAL_INTERVAL = 65_536
PATIENCE = 5
MIN_GAIN = .03
SLOW_BANDS = ('very_slow', 'slow')
GUARDRAIL = .95


GOOD_PT = REPO / 'decision_making/hardware/models/good/good_pt'
TASK185_SHA256 = '905c7d1ed9ba7507e558d20c2726aa54e676ef965ca16d7d45c597ab63d53e0c'
TASK185_PATH = GOOD_PT / 'CAMPAIGN_3/xy_selfplay_seed402_task185_step000262144.pt'
TASK185_TASKS = tuple(dict(task=i, opponent=185, recipe=recipe, seed=seed)
                      for i, (recipe, seed) in enumerate(product(range(len(RECIPES)), range(460_001, 460_025))))


@dataclass(frozen=True)
class Sweep:
    name: str
    learner: int
    parents: dict
    tasks: tuple
    env_class: type
    finalists_per_opponent: int


LEGACY = Sweep('seed402', 402, PARENTS, TASKS, SelfPlayEnv, 4)
FOLLOWUP = Sweep('task185', 185, {185: TASK185_SHA256}, TASK185_TASKS, CornerSelfPlayEnv, 8)


def parent_path(seed):
    path = (TASK185_PATH if seed == 185 else
            GOOD_PT / f'CAMPAIGN_2/xy_campaign2_ppo00_original_reward_seed{seed}.pt')
    expected = TASK185_SHA256 if seed == 185 else PARENTS[seed]
    if checksum(path) != expected:
        raise ValueError(f'Parent {seed} checkpoint checksum changed')
    return path


def load_parents(device, sweep=LEGACY):
    parents = {seed: load_agent(parent_path(seed), device=device) for seed in sweep.parents}
    for agent, _ in parents.values():
        agent.network.requires_grad_(False)
    return parents


def rally_schedule(start, repeats, sweep):
    if sweep == LEGACY:
        for far, serve_far, index in product((False, True), (False, True), range(repeats)):
            yield start + index, dict(learner_far=far, serve_far=serve_far)
        return
    count = 2 * repeats
    if repeats == 2:  # Smoke tests exercise every start type from both sides.
        kinds = list(START_TYPES)
    else:
        kinds = [kind for kind, weight in zip(START_TYPES, START_WEIGHTS)
                 for _ in range(round(count * weight))]
        assert len(kinds) == count
    rng = np.random.default_rng(start)
    rng.shuffle(kinds)
    for far in (False, True):
        regular = 0
        for index, kind in enumerate(kinds):
            yield start + index, dict(learner_far=far, serve_far=far ^ bool(regular % 2), start=kind)
            regular += kind == 'serve'


def rally_metrics(agent, config, parents, *, start, repeats, sweep=LEGACY):
    reports = {}
    for seed, (opponent, opponent_config) in parents.items():
        env = sweep.env_class(agent, config, opponent, opponent_config)
        try:
            outcomes = dict(scored=0, conceded=0, stall=0, timeout=0)
            if sweep == FOLLOWUP:
                outcomes['opponent_stall'] = 0
            total_reward = 0.
            for episode_seed, options in rally_schedule(start, repeats, sweep):
                obs, _ = env.reset(seed=episode_seed, options=options)
                while True:
                    obs, reward, ended, truncated, info = env.step(agent.predict(obs))
                    total_reward += reward
                    if ended or truncated:
                        outcomes[info['outcome']] += 1
                        break
            reports[str(seed)] = dict(outcomes, rallies=4 * repeats, reward=float(total_reward / (4 * repeats)))
        finally:
            env.close()
    rallies = sum(row['rallies'] for row in reports.values())
    metrics = dict(goal_difference=sum(row['scored'] - row['conceded'] for row in reports.values()) / rallies,
                   mean_reward=sum(row['reward'] for row in reports.values()) / len(reports), opponents=reports)
    if sweep == FOLLOWUP:
        metrics['learner_stall_rate'] = sum(row['stall'] for row in reports.values()) / rallies
    return metrics


def slow_feed_schedule(config, *, final=False, smoke=False):
    if final and not smoke:
        start, episodes = SUITES['test']
        return [row for row in schedule(dict(seed_start=start, episodes=episodes), config)
                if row['scenario'] in SLOW_BANDS]
    # Fixed seeds outside the Campaign 2 test range.
    count = 1 if smoke else 24
    return [dict(seed=93_010_000 + band * 1000 + i, scenario=scenario, shot_type='direct')
            for band, scenario in enumerate(SLOW_BANDS) for i in range(count)]


def slow_contacts(agent, config, *, final=False, smoke=False):
    env = make_env(config)
    try:
        feeds = slow_feed_schedule(config, final=final, smoke=smoke)
        counts = {scenario: dict(contacts=0, feeds=0) for scenario in SLOW_BANDS}
        for feed in feeds:
            obs, _ = env.reset(seed=feed['seed'], options={k: v for k, v in feed.items() if k != 'seed'})
            while True:
                obs, _, ended, truncated, info = env.step(agent.predict(obs))
                if ended or truncated:
                    row = counts[feed['scenario']]
                    row['contacts'] += int(info['is_success'])
                    row['feeds'] += 1
                    break
        for row in counts.values():
            row['rate'] = row['contacts'] / row['feeds']
        return counts
    finally:
        env.close()


def assess(agent, config, parents, *, final=False, smoke=False, sweep=LEGACY, baseline=None):
    if sweep == FOLLOWUP:
        start = 94_090_000 if final else 94_020_000
        repeats = 2 if smoke else 120 if final else 20
    else:
        start = 93_090_000 if final else 93_020_000
        repeats = 1 if smoke else 64 if final else 8
    metrics = rally_metrics(agent, config, parents, start=start, repeats=repeats, sweep=sweep)
    metrics['slow_contacts'] = slow_contacts(agent, config, final=final, smoke=smoke)
    metrics['eligible'] = all(row['rate'] > GUARDRAIL for row in metrics['slow_contacts'].values())
    if baseline is not None:
        reduction = baseline['learner_stall_rate'] - metrics['learner_stall_rate']
        metrics['stall_rate_reduction'] = reduction
        if not smoke:
            metrics['eligible'] &= reduction > 0.
    return metrics


def write_baseline(root, parents, sweep, smoke):
    agent, config = parents[sweep.learner]
    reports = {key: assess(agent, config, parents, final=final, smoke=smoke, sweep=sweep)
               for key, final in (('screen', False), ('final', True))}
    write(root / 'baseline.json', dict(parent=sweep.parents[sweep.learner], smoke=smoke, **reports))
    print(f"Frozen 185 learner stall rates: screen {reports['screen']['learner_stall_rate']:.3f}, "
          f"final {reports['final']['learner_stall_rate']:.3f}", flush=True)


def baseline_metrics(root, sweep, smoke, key):
    if sweep == LEGACY:
        return None
    data = read(root / 'baseline.json')
    if data['parent'] != sweep.parents[sweep.learner] or data['smoke'] != smoke:
        raise ValueError('Frozen task 185 baseline does not match this sweep')
    return data[key]


def train_task(task, root, parents, device, *, stage, smoke=False, selected=None, sweep=LEGACY):
    folder = root / stage / f"task-{task['task']:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    latest = folder / 'latest.pt'
    base, source_config = parents[sweep.learner]
    baseline = baseline_metrics(root, sweep, smoke, 'screen')
    config = deepcopy(source_config)
    recipe = RECIPES[task['recipe']].copy()
    std = recipe.pop('exploration_std')
    config['seed'] = task['seed']
    config['network']['initial_std'] = std
    config['ppo'].update(recipe)
    if smoke:
        config['ppo'].update(rollout_steps=8, batch_size=4, update_epochs=1)

    interval = 8 if smoke else EVAL_INTERVAL
    limit = (8 if stage == 'screen' else 16) if smoke else (SCREEN_STEPS if stage == 'screen' else None)
    identity = dict(version=1, task=task, stage=stage, smoke=smoke,
                    parent_sha256=sweep.parents[sweep.learner], opponent_sha256=sweep.parents[task['opponent']],
                    promoted_from=selected)
    torch.manual_seed(task['seed'])
    agent = PPOAgent(8, 2, config, device=device)
    agent.network.actor.load_state_dict(base.network.actor.state_dict())
    env = sweep.env_class(agent, config, *parents[task['opponent']])
    state = dict(identity=identity, episode_index=0, best=None, last=None,
                 patience_score=None, stale=0, stop_reason=None)
    steps = updates = 0

    def save(path):
        save_checkpoint(path, agent, config, environment_steps=steps, update_count=updates,
                        best_success_rate=-math.inf,
                        best_score_difference=(state['best'] or {}).get('goal_difference', -math.inf),
                        early_stopping_streak=state['stale'], self_play_state=state)

    def evaluate():
        metrics = assess(agent, config, parents, smoke=smoke, sweep=sweep, baseline=baseline)
        score = metrics['goal_difference']
        state['last'] = dict(metrics, steps=steps)
        if metrics['eligible'] and (state['best'] is None or score > state['best']['goal_difference']):
            name = f'candidate-{steps:09d}.pt'
            state['best'] = dict(metrics, steps=steps, checkpoint=name)
            save(folder / name)
        if stage == 'continue':
            reference = state['patience_score']
            if reference is None or (metrics['eligible'] and score >= reference + MIN_GAIN):
                state['patience_score'] = score if metrics['eligible'] else None
                state['stale'] = 0
            else:
                state['stale'] += 1
        print(f'{stage} task {task["task"]} steps {steps}: {metrics}', flush=True)

    try:
        if latest.is_file():
            payload = torch.load(latest, map_location='cpu', weights_only=False)
            state = payload['self_play_state']
            if state['identity'] != identity or payload['config']['ppo'] != config['ppo']:
                raise ValueError('Saved task was created with different sweep settings')
        elif selected is not None:
            candidate = root / 'screen' / f"task-{task['task']:03d}" / selected['checkpoint']
            if checksum(candidate) != selected['sha256']:
                raise ValueError('Promoted screening checkpoint changed')
            payload = torch.load(candidate, map_location='cpu', weights_only=False)
            state['episode_index'] = payload['self_play_state']['episode_index']
            state['patience_score'] = selected['goal_difference']
            state['best'] = dict(selected['metrics'], checkpoint=candidate.name, source='screen')
            state['last'] = selected['metrics']
        else:
            payload = None
        if payload is not None:
            agent.load_state_dict(payload['agent'])
            _restore_rng_state(payload['rng'])
            steps, updates = payload['environment_steps'], payload['update_count']

        # Start a fresh rally after a restart, using a reproducible seed and the
        # saved position in the side/serve schedule. Optimizer state is retained.
        env.episode_index = state['episode_index']
        obs, _ = env.reset(seed=task['seed'] + updates * 10_000)
        episode_reward, episode_length = 0., 0
        while state['stop_reason'] is None:
            stride = min(agent.buffer.capacity, interval - steps % interval)
            if limit is not None:
                stride = min(stride, limit - steps)
            obs, episode_reward, episode_length, _ = collect_rollout(
                agent, env, obs, episode_reward, episode_length, stride)
            agent.update()
            steps += stride
            updates += 1
            state['episode_index'] = env.episode_index
            if steps % interval == 0 or steps == limit:
                evaluate()
            if stage == 'continue' and state['stale'] >= PATIENCE:
                state['stop_reason'] = 'plateau'
            elif steps == limit:
                state['stop_reason'] = 'screen_complete' if stage == 'screen' else 'smoke_complete'
            if steps % interval == 0 or (updates % 4 == 0) or state['stop_reason'] is not None:
                save(latest)
        result = dict(task, **{k: state[k] for k in ('best', 'last', 'stop_reason')})
        write(folder / 'result.json', result)
        return result
    finally:
        env.close()


def select(root, *, smoke=False, sweep=LEGACY):
    tasks = sweep.tasks if not smoke else (sweep.tasks[0], sweep.tasks[len(sweep.tasks) // 2])
    results = [read(root / 'screen' / f"task-{task['task']:03d}" / 'result.json') for task in tasks]
    promoted = []
    for opponent in sweep.parents:
        recipes = []
        for recipe in range(len(RECIPES)):
            runs = [row for row in results if (row['opponent'], row['recipe']) == (opponent, recipe)]
            eligible = [row for row in runs if row['best'] is not None]
            if eligible or (smoke and runs):
                # The recipe score includes every replicate, even those failing
                # contact. Selection of an individual uses eligible models only.
                mean = float(np.mean([(row['best'] or row['last'])['goal_difference'] for row in runs]))
                recipes.append((mean, recipe, eligible or runs))
        for mean, _, runs in sorted(recipes, key=lambda row: (-row[0], row[1]))[:sweep.finalists_per_opponent]:
            winner = max(runs, key=lambda row: ((row['best'] or row['last'])['goal_difference'], -row['task']))
            best = winner['best']
            if best is None and smoke:
                # A tiny local pipeline smoke need not clear the gameplay gate.
                best = dict(winner['last'], checkpoint='latest.pt')
            candidate = root / 'screen' / f"task-{winner['task']:03d}" / best['checkpoint']
            task = sweep.tasks[winner['task']]
            promoted.append(dict(task=task, checkpoint=best['checkpoint'],
                                 sha256=checksum(candidate), metrics=best,
                                 goal_difference=best['goal_difference'], recipe_mean=mean))
    if not promoted:
        raise ValueError('No screening runs cleared the eligibility gates')
    write(root / 'shortlist.json', promoted)
    print(f'Promoted {len(promoted)} of {len(results)} branches', flush=True)


def final_task(index, root, parents, device, *, smoke=False, sweep=LEGACY):
    baseline = baseline_metrics(root, sweep, smoke, 'final')
    selected = read(root / 'shortlist.json')
    if index == 0:
        agent, config = parents[sweep.learner]
        label = f'original-{sweep.learner}'
        checkpoint = parent_path(sweep.learner)
    else:
        task = selected[index - 1]['task']['task']
        result = read(root / 'continue' / f'task-{task:03d}' / 'result.json')
        best = result['best']
        stage = best.get('source', 'continue')
        checkpoint = root / stage / f'task-{task:03d}' / best['checkpoint']
        agent, config = load_agent(checkpoint, device=device)
        label = f'task-{task:03d}'
    metrics = baseline if index == 0 and baseline is not None else assess(
        agent, config, parents, final=True, smoke=smoke, sweep=sweep, baseline=baseline)
    write(root / 'final' / f'task-{index:03d}.json',
          dict(label=label, checkpoint=str(checkpoint), sha256=checksum(checkpoint), **metrics))
    print(label, metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('manifest', 'baseline', 'screen', 'select', 'continue', 'final', 'rank'))
    parser.add_argument('--campaign', choices=(LEGACY.name, FOLLOWUP.name), default=LEGACY.name)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--task', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--smoke', action='store_true', help='use a tiny isolated local smoke sweep')
    args = parser.parse_args()
    sweep = FOLLOWUP if args.campaign == FOLLOWUP.name else LEGACY
    if args.smoke and args.output is None:
        parser.error('--smoke requires an explicit separate --output directory')
    root = (args.output or Path(f'training/self-play-{sweep.learner}')).resolve()
    if args.stage == 'baseline' and sweep == LEGACY:
        parser.error('The baseline stage is for --campaign task185')
    if args.stage == 'manifest':
        for seed in sweep.parents:
            parent_path(seed)
        write(root / 'manifest.json', dict(version=1, learner=sweep.learner, parent_sha256=sweep.parents,
                                         recipes=RECIPES, tasks=sweep.tasks, screen_steps=SCREEN_STEPS,
                                         evaluation_interval=EVAL_INTERVAL, plateau_patience=PATIENCE,
                                         plateau_min_gain=MIN_GAIN, slow_contact_guardrail=GUARDRAIL))
        print(f'{len(sweep.tasks)} screening tasks', flush=True)
    elif args.stage == 'select':
        select(root, smoke=args.smoke, sweep=sweep)
    elif args.stage == 'rank':
        count = len(read(root / 'shortlist.json'))
        reports = [read(root / 'final' / f'task-{i:03d}.json') for i in range(count + 1)]
        candidates = sorted(reports[1:], key=lambda row: (not row['eligible'], -row['goal_difference'], row['label']))
        winner = next((row['label'] for row in candidates
                       if row['eligible'] and row['goal_difference'] > reports[0]['goal_difference']), None)
        write(root / 'ranking.json', dict(baseline=reports[0], candidates=candidates, winner=winner))
        print(f'Winner: {winner or "no eligible improvement over the frozen baseline"}')
    else:
        if args.task < 0:
            parser.error('--task must be nonnegative')
        torch.set_num_threads(1)
        device = str(validate_device(args.device))
        lock = root / 'locks' / f'{args.stage}-{args.task:03d}.lock'
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open('a') as file:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            parents = load_parents(device, sweep)
            if args.stage == 'baseline':
                if args.task != 0:
                    parser.error('The baseline stage has exactly one task')
                write_baseline(root, parents, sweep, args.smoke)
            elif args.stage == 'final':
                final_task(args.task, root, parents, device, smoke=args.smoke, sweep=sweep)
            else:
                selected = read(root / 'shortlist.json')[args.task] if args.stage == 'continue' else None
                task = selected['task'] if selected is not None else sweep.tasks[args.task]
                train_task(task, root, parents, device, stage=args.stage, smoke=args.smoke, selected=selected, sweep=sweep)


if __name__ == '__main__':
    main()

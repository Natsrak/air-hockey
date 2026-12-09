# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Train and rank full-rally PPO sweeps without submitting jobs."""
import argparse
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from decision_making import portable_lock as fcntl
from itertools import product
import math
import os
from pathlib import Path

import numpy as np
import torch

from decision_making.cluster.experiments import REPO, MODELS, checksum, read, write
from decision_making.cluster.first_contact_speed_campaign import MIXTURE, SUITES
from decision_making.cluster.pool import schedule
from .corner_starts import START_TYPES, START_WEIGHTS
from .evaluate import load_agent
from .ppo_agent import PPOAgent
from .self_play_env import (AttackSelfPlayEnv, CornerSelfPlayEnv, FULL_SPEED_BONUS_AT,
                            HARD_RETURN_SPEED, SelfPlayEnv)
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


# Each campaign's best model is in models/campaign_N/; the rest are in models/other_runs/campaign_N/.
CAMPAIGN2_PATHS = {401: MODELS / 'other_runs/campaign_2/xy_campaign2_ppo00_original_reward_seed401.pt',
                   402: MODELS / 'campaign_2/xy_campaign2_ppo00_original_reward_seed402.pt'}
TASK185_SHA256 = '905c7d1ed9ba7507e558d20c2726aa54e676ef965ca16d7d45c597ab63d53e0c'
TASK185_PATH = MODELS / 'other_runs/campaign_3/xy_selfplay_seed402_task185_step000262144.pt'
TASK133_SHA256 = '9b3138029645dba7712eded46ceb76741aa3f83e2b747c9d9bd0addd084f7fc1'
TASK133_PATH = MODELS / 'other_runs/campaign_3.2/xy_selfplay185_task133_step000262144.pt'
TASK185_TASKS = tuple(dict(task=i, opponent=185, recipe=recipe, seed=seed)
                      for i, (recipe, seed) in enumerate(product(range(len(RECIPES)), range(460_001, 460_025))))


@dataclass(frozen=True)
class Sweep:
    name: str
    learner: int
    parents: dict
    tasks: Sequence
    env_class: type
    finalists_per_opponent: int


LEGACY = Sweep('seed402', 402, PARENTS, TASKS, SelfPlayEnv, 4)
FOLLOWUP = Sweep('task185', 185, {185: TASK185_SHA256}, TASK185_TASKS, CornerSelfPlayEnv, 8)
ATTACK_CAMPAIGN = 'campaign4-self-play'
FIXED_CAMPAIGN = 'campaign4-fixed-feed'
CAMPAIGN4_ARMS = (ATTACK_CAMPAIGN, FIXED_CAMPAIGN)


class AttackTasks(Sequence):
    def __init__(self, count):
        """Hold a Campaign 4 task count; tasks are built lazily on lookup."""
        self.indices = range(count)

    def __len__(self):
        """Return the number of tasks."""
        return len(self.indices)

    def __getitem__(self, index):
        """Map a task index to its recipe and seed, round-robin over recipes."""
        if isinstance(index, slice):  # support slicing like a list
            return [self[i] for i in self.indices[index]]
        task = self.indices[index]
        recipe, seed = task % len(RECIPES), 470_001 + task // len(RECIPES)
        return dict(task=task, opponent=133, recipe=recipe, seed=seed)


def attack_sweep(task_count, name=ATTACK_CAMPAIGN):
    """Build a Campaign 4 sweep that fine-tunes task 133 against itself."""
    # Round-robin allocation differs by at most one seed between PPO settings.
    return Sweep(name, 133, {133: TASK133_SHA256}, AttackTasks(task_count), AttackSelfPlayEnv, 8)


def fixed_feed_config(source_config):
    """Keep the source observation/interface and use Campaign 2 feed mechanics."""
    config = deepcopy(source_config)
    config['environment_kwargs'].update(
        scenario_mixture=dict(MIXTURE), shot_mixture=dict(direct=.4, left_bank=.3, right_bank=.3),
        shot_speed_range=[.6, 1.4], launch_y_range=[.75, 1.15], defense_y=.207645,
        randomize_mallet=True, continuous=False, initial_recovery_seconds=[0., 0.],
        episode_seconds=3., slow_feed_seconds=5., honor_feed_timeout=True,
        contact_reward=0., miss_reward=0., rejection_penalty_per_second=0.,
        first_contact_shaping=dict(direction_bonus=0., placement_bonus=.80,
                                   forward_speed_curve=[[0., 0.], [HARD_RETURN_SPEED, 0.], [FULL_SPEED_BONUS_AT, 1.50]],
                                   measure_wall_contacts=True))
    return config


def parent_path(seed):
    """Return a parent checkpoint's path after checking its recorded hash."""
    # Campaign 3 parents are named by task; Campaign 2 parents by seed.
    if seed == 133:
        path, expected = TASK133_PATH, TASK133_SHA256
    elif seed == 185:
        path, expected = TASK185_PATH, TASK185_SHA256
    else:
        path = CAMPAIGN2_PATHS[seed]
        expected = PARENTS[seed]
    if checksum(path) != expected:  # checkpoint file changed
        raise ValueError(f'Parent {seed} checkpoint checksum changed')
    return path


def load_parents(device, sweep=LEGACY):
    """Load the sweep's parent checkpoints as frozen agents."""
    parents = {seed: load_agent(parent_path(seed), device=device) for seed in sweep.parents}
    # Frozen opponents never train.
    for agent, _ in parents.values():
        agent.network.requires_grad_(False)
    return parents


def rally_schedule(start, repeats, sweep):
    """Yield (seed, options) for an evaluation suite covering both ends and serves."""
    # Non-followup sweeps: every end and serve combination, repeated.
    if sweep != FOLLOWUP:
        for far, serve_far, index in product((False, True), (False, True), range(repeats)):  # each end, server and repeat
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
    # Play the same shuffled start types from each end.
    for far in (False, True):
        regular = 0
        for index, kind in enumerate(kinds):  # alternate the server across serve starts
            yield start + index, dict(learner_far=far, serve_far=far ^ bool(regular % 2), start=kind)
            regular += kind == 'serve'


def rally_metrics(agent, config, parents, *, start, repeats, sweep=LEGACY):
    """Play the rally suite against each frozen parent and return goal difference and reward."""
    reports = {}
    # Evaluate against each frozen opponent separately.
    for seed, (opponent, opponent_config) in parents.items():
        env = sweep.env_class(agent, config, opponent, opponent_config)
        try:
            outcomes = dict(scored=0, conceded=0, stall=0, timeout=0)
            if sweep == FOLLOWUP:  # corner sweep also tracks opponent stalls
                outcomes['opponent_stall'] = 0
            total_reward = 0.
            # Play every scheduled rally to its end.
            for episode_seed, options in rally_schedule(start, repeats, sweep):
                obs, _ = env.reset(seed=episode_seed, options=options)
                while True:  # step until the rally ends
                    obs, reward, ended, truncated, info = env.step(agent.predict(obs))
                    total_reward += reward
                    if ended or truncated:  # record the outcome
                        outcomes[info['outcome']] += 1
                        break
            reports[str(seed)] = dict(outcomes, rallies=4 * repeats, reward=float(total_reward / (4 * repeats)))
        finally:
            env.close()
    rallies = sum(row['rallies'] for row in reports.values())
    metrics = dict(goal_difference=sum(row['scored'] - row['conceded'] for row in reports.values()) / rallies,
                   mean_reward=sum(row['reward'] for row in reports.values()) / len(reports), opponents=reports)
    if sweep == FOLLOWUP:  # the corner sweep targets learner stalls
        metrics['learner_stall_rate'] = sum(row['stall'] for row in reports.values()) / rallies
    return metrics


def slow_feed_schedule(config, *, final=False, smoke=False):
    """Return the slow-shot feeds used for the contact guardrail."""
    # Final evaluation uses the Campaign 2 test suite's slow feeds.
    if final and not smoke:
        start, episodes = SUITES['test']
        return [row for row in schedule(dict(seed_start=start, episodes=episodes), config)
                if row['scenario'] in SLOW_BANDS]
    # Fixed seeds outside the Campaign 2 test range.
    count = 1 if smoke else 24
    return [dict(seed=93_010_000 + band * 1000 + i, scenario=scenario, shot_type='direct')
            for band, scenario in enumerate(SLOW_BANDS) for i in range(count)]


def evaluate_feeds(agent, config, feeds):
    """Collect terminal measurements from the existing single-contact environment."""
    env = make_env(config)
    try:
        # Play each feed until the episode ends.
        for feed in feeds:
            obs, _ = env.reset(seed=feed['seed'], options={k: v for k, v in feed.items() if k != 'seed'})
            while True:  # step until the feed resolves
                obs, _, ended, truncated, info = env.step(agent.predict(obs))
                if ended or truncated:  # report the terminal info
                    yield feed, info
                    break
    finally:
        env.close()


def slow_contact_totals(evaluations):
    """Count contact rates on the very-slow and slow feeds."""
    counts = {scenario: dict(contacts=0, feeds=0) for scenario in SLOW_BANDS}
    # Tally contacts for slow-band feeds only.
    for feed, info in evaluations:
        if feed['scenario'] in counts:  # slow-band feed
            row = counts[feed['scenario']]
            row['contacts'] += int(info['is_success'])
            row['feeds'] += 1
    # Convert each band's tally to a rate.
    for row in counts.values():
        row['rate'] = row['contacts'] / row['feeds']
    return counts


def slow_contacts(agent, config, *, final=False, smoke=False):
    """Evaluate the slow-feed contact guardrail."""
    feeds = slow_feed_schedule(config, final=final, smoke=smoke)
    return slow_contact_totals(evaluate_feeds(agent, config, feeds))


def hard_return_totals(evaluations):
    """Count successful returns sent forward faster than the hard-return speed."""
    feeds = hard = 0
    # A hard return is a contact whose first outgoing vy beats the threshold.
    for _, info in evaluations:
        feeds += 1
        shot = next(iter(info.get('shot_results', ())), {})
        vy = shot.get('outgoing_vy')
        hard += bool(info['is_success'] and vy is not None and vy > HARD_RETURN_SPEED)
    return dict(feeds=feeds, hard_returns=hard, rate=hard / feeds, forward_threshold_m_s=HARD_RETURN_SPEED)


def fixed_feed_score(goal_difference, hard_return_rate):
    """Blend normalized goal difference and hard-return rate equally."""
    return .5 * ((goal_difference + 1.) / 2.) + .5 * hard_return_rate


def selection_value(metrics):
    """Return the score used to rank checkpoints (goal difference unless overridden)."""
    return metrics.get('selection_score', metrics['goal_difference'])


def assess(agent, config, parents, *, final=False, smoke=False, sweep=LEGACY, baseline=None):
    """Score a policy on rallies and feeds and apply the sweep's eligibility gates."""
    # Each sweep has its own seed range and suite size.
    if sweep == FOLLOWUP:
        start = 94_090_000 if final else 94_020_000
        repeats = 2 if smoke else 120 if final else 20
    elif sweep.name in CAMPAIGN4_ARMS:
        start = 95_090_000 if final else 95_020_000
        repeats = 2 if smoke else 120 if final else 20
    else:
        start = 93_090_000 if final else 93_020_000
        repeats = 1 if smoke else 64 if final else 8
    metrics = rally_metrics(agent, config, parents, start=start, repeats=repeats, sweep=sweep)
    # Campaign 4 also measures hard returns on fixed feeds.
    if sweep.name in CAMPAIGN4_ARMS:
        seed, count = SUITES['test'] if final and not smoke else (
            95_050_000 if final else 95_010_000, 4 if smoke else 80)
        feeds = schedule(dict(seed_start=seed, episodes=count), config)
        evaluations = list(evaluate_feeds(agent, config, feeds))
        metrics['hard_returns'] = hard_return_totals(evaluations)
        if final and not smoke:  # test suite already includes the slow feeds
            # This is the same 360 slow feeds used by the existing final guardrail.
            metrics['slow_contacts'] = slow_contact_totals(evaluations)
    if 'slow_contacts' not in metrics:  # run the separate slow-feed guardrail
        metrics['slow_contacts'] = slow_contacts(agent, config, final=final, smoke=smoke)
    if sweep.name == FIXED_CAMPAIGN:  # fixed-feed arm ranks on a blended score
        metrics['selection_score'] = fixed_feed_score(metrics['goal_difference'], metrics['hard_returns']['rate'])
    metrics['eligible'] = all(row['rate'] > GUARDRAIL for row in metrics['slow_contacts'].values())
    # The corner sweep must also stall less than the frozen learner.
    if baseline is not None and sweep == FOLLOWUP:
        reduction = baseline['learner_stall_rate'] - metrics['learner_stall_rate']
        metrics['stall_rate_reduction'] = reduction
        if not smoke:  # smoke runs skip this gate
            metrics['eligible'] &= reduction > 0.
    return metrics


def write_baseline(root, parents, sweep, smoke):
    """Score the frozen learner on the screening and final suites and save it as the baseline."""
    agent, config = parents[sweep.learner]
    reports = {key: assess(agent, config, parents, final=final, smoke=smoke, sweep=sweep)
               for key, final in (('screen', False), ('final', True))}
    write(root / 'baseline.json', dict(parent=sweep.parents[sweep.learner], smoke=smoke, **reports))
    # Print the metric this sweep optimizes.
    if sweep == FOLLOWUP:
        print(f"Frozen 185 learner stall rates: screen {reports['screen']['learner_stall_rate']:.3f}, "
              f"final {reports['final']['learner_stall_rate']:.3f}", flush=True)
    else:
        print(f"Frozen {sweep.learner} goal differential: screen {reports['screen']['goal_difference']:+.3f}, "
              f"final {reports['final']['goal_difference']:+.3f}", flush=True)


def baseline_metrics(root, sweep, smoke, key):
    """Load the frozen learner's baseline for this sweep, or None for the legacy sweep."""
    if sweep == LEGACY:  # legacy sweep has no baseline stage
        return None
    data = read(root / 'baseline.json')
    if data['parent'] != sweep.parents[sweep.learner] or data['smoke'] != smoke:  # baseline must match this learner and mode
        raise ValueError(f'Frozen task {sweep.learner} baseline does not match this sweep')
    return data[key]


def train_task(task, root, parents, device, *, stage, smoke=False, selected=None, sweep=LEGACY):
    """Train one screening or continuation task against a frozen opponent, keeping the best eligible checkpoint."""
    folder = root / stage / f"task-{task['task']:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    latest = folder / 'latest.pt'
    base, source_config = parents[sweep.learner]
    baseline = baseline_metrics(root, sweep, smoke, 'screen')
    fixed = sweep.name == FIXED_CAMPAIGN
    config = fixed_feed_config(source_config) if fixed else deepcopy(source_config)
    recipe = RECIPES[task['recipe']].copy()
    std = recipe.pop('exploration_std')
    config['seed'] = task['seed']
    config['network']['initial_std'] = std
    config['ppo'].update(recipe)
    if smoke:  # tiny PPO batches for smoke runs
        config['ppo'].update(rollout_steps=8, batch_size=4, update_epochs=1)

    interval = 8 if smoke else EVAL_INTERVAL
    limit = (8 if stage == 'screen' else 16) if smoke else (SCREEN_STEPS if stage == 'screen' else None)
    identity = dict(version=1, task=task, stage=stage, smoke=smoke,
                    parent_sha256=sweep.parents[sweep.learner], opponent_sha256=sweep.parents[task['opponent']],
                    promoted_from=selected)
    if sweep.name in CAMPAIGN4_ARMS:  # arm name is part of the run identity
        identity['campaign'] = sweep.name
    torch.manual_seed(task['seed'])
    agent = PPOAgent(8, 2, config, device=device)
    agent.network.actor.load_state_dict(base.network.actor.state_dict())
    env = make_env(config) if fixed else sweep.env_class(agent, config, *parents[task['opponent']])
    state = dict(identity=identity, episode_index=0, best=None, last=None,
                 patience_score=None, stale=0, stop_reason=None)
    steps = updates = 0

    def save(path):
        """Save the learner with its sweep state for resuming."""
        save_checkpoint(path, agent, config, environment_steps=steps, update_count=updates,
                        best_success_rate=-math.inf,
                        best_score_difference=(state['best'] or {}).get('goal_difference', -math.inf),
                        early_stopping_streak=state['stale'], self_play_state=state)

    def evaluate():
        """Assess the learner, save a new best eligible candidate and update plateau patience."""
        evaluation_config = source_config if fixed else config
        metrics = assess(agent, evaluation_config, parents, smoke=smoke, sweep=sweep, baseline=baseline)
        score = selection_value(metrics)
        state['last'] = dict(metrics, steps=steps)
        # Keep a checkpoint for each new best eligible score.
        if metrics['eligible'] and (state['best'] is None or score > selection_value(state['best'])):
            name = f'candidate-{steps:09d}.pt'
            state['best'] = dict(metrics, steps=steps, checkpoint=name)
            save(folder / name)
        # Continuation stops after PATIENCE evaluations without a MIN_GAIN improvement.
        if stage == 'continue':
            reference = state['patience_score']
            if reference is None or (metrics['eligible'] and score >= reference + MIN_GAIN):  # meaningful improvement
                state['patience_score'] = score if metrics['eligible'] else None
                state['stale'] = 0
            else:
                state['stale'] += 1
        print(f'{stage} task {task["task"]} steps {steps}: {metrics}', flush=True)

    try:
        # Resume this task, start a continuation from its promoted screen checkpoint, or start fresh.
        if latest.is_file():
            payload = torch.load(latest, map_location='cpu', weights_only=False)
            state = payload['self_play_state']
            if state['identity'] != identity or payload['config']['ppo'] != config['ppo']:  # different run
                raise ValueError('Saved task was created with different sweep settings')
        elif selected is not None:
            candidate = root / 'screen' / f"task-{task['task']:03d}" / selected['checkpoint']
            if checksum(candidate) != selected['sha256']:  # promoted file changed
                raise ValueError('Promoted screening checkpoint changed')
            payload = torch.load(candidate, map_location='cpu', weights_only=False)
            state['episode_index'] = payload['self_play_state']['episode_index']
            state['patience_score'] = selection_value(selected['metrics'])
            state['best'] = dict(selected['metrics'], checkpoint=candidate.name, source='screen')
            state['last'] = selected['metrics']
        else:
            payload = None
        if payload is not None:  # restore weights, optimizer, RNG and counters
            agent.load_state_dict(payload['agent'])
            _restore_rng_state(payload['rng'])
            steps, updates = payload['environment_steps'], payload['update_count']

        # Start a fresh rally after a restart, using a reproducible seed and the
        # saved position in the side/serve schedule. Optimizer state is retained.
        if not fixed:
            env.episode_index = state['episode_index']
        obs, _ = env.reset(seed=task['seed'] + updates * 10_000)
        episode_reward, episode_length = 0., 0
        # Collect, update and evaluate until a stop reason is set.
        while state['stop_reason'] is None:
            stride = min(agent.buffer.capacity, interval - steps % interval)
            if limit is not None:  # never overshoot the step limit
                stride = min(stride, limit - steps)
            obs, episode_reward, episode_length, _ = collect_rollout(
                agent, env, obs, episode_reward, episode_length, stride)
            agent.update()
            steps += stride
            updates += 1
            if not fixed:  # track the side/serve schedule position
                state['episode_index'] = env.episode_index
            if steps % interval == 0 or steps == limit:  # evaluation checkpoint
                evaluate()
            # Stop on a continuation plateau or at the step limit.
            if stage == 'continue' and state['stale'] >= PATIENCE:
                state['stop_reason'] = 'plateau'
            elif steps == limit:
                state['stop_reason'] = 'screen_complete' if stage == 'screen' else 'smoke_complete'
            # Save a resume point periodically and when stopping.
            if steps % interval == 0 or (updates % 4 == 0) or state['stop_reason'] is not None:
                save(latest)
        result = dict(task, **{k: state[k] for k in ('best', 'last', 'stop_reason')})
        write(folder / 'result.json', result)
        return result
    finally:
        env.close()


def select(root, *, smoke=False, sweep=LEGACY):
    """Promote the best replicate of each opponent's top recipes to the continuation shortlist."""
    tasks = sweep.tasks
    # Smoke sweeps screen only two tasks.
    if smoke:
        second = 1 if sweep.name in CAMPAIGN4_ARMS else len(tasks) // 2
        tasks = (tasks[0], tasks[second])
    results = [read(root / 'screen' / f"task-{task['task']:03d}" / 'result.json') for task in tasks]
    promoted = []
    # Rank recipes separately for each opponent.
    for opponent in sweep.parents:
        recipes = []
        # Score each recipe by the mean over its replicates.
        for recipe in range(len(RECIPES)):
            runs = [row for row in results if (row['opponent'], row['recipe']) == (opponent, recipe)]
            eligible = [row for row in runs if row['best'] is not None]
            if eligible or (smoke and runs):  # recipe has at least one eligible replicate
                # The recipe score includes every replicate, even those failing
                # contact. Selection of an individual uses eligible models only.
                mean = float(np.mean([selection_value(row['best'] or row['last']) for row in runs]))
                recipes.append((mean, recipe, eligible or runs))
        # Promote the best replicate from each finalist recipe.
        for mean, _, runs in sorted(recipes, key=lambda row: (-row[0], row[1]))[:sweep.finalists_per_opponent]:
            winner = max(runs, key=lambda row: (selection_value(row['best'] or row['last']), -row['task']))
            best = winner['best']
            if best is None and smoke:  # fall back to the latest checkpoint
                # A tiny local pipeline smoke need not clear the gameplay gate.
                best = dict(winner['last'], checkpoint='latest.pt')
            candidate = root / 'screen' / f"task-{winner['task']:03d}" / best['checkpoint']
            task = sweep.tasks[winner['task']]
            promoted.append(dict(task=task, checkpoint=best['checkpoint'],
                                 sha256=checksum(candidate), metrics=best,
                                 goal_difference=best['goal_difference'], recipe_mean=mean))
    if not promoted:  # nothing passed the guardrails
        raise ValueError('No screening runs cleared the eligibility gates')
    write(root / 'shortlist.json', promoted)
    print(f'Promoted {len(promoted)} of {len(results)} branches', flush=True)


def final_task(index, root, parents, device, *, smoke=False, sweep=LEGACY):
    """Run the final suite on the frozen learner (index 0) or one shortlisted continuation."""
    baseline = baseline_metrics(root, sweep, smoke, 'final')
    selected = read(root / 'shortlist.json')
    # Index 0 is the original learner; others are continuation bests.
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
    evaluation_config = parents[sweep.learner][1] if sweep.name == FIXED_CAMPAIGN else config
    metrics = baseline if index == 0 and baseline is not None else assess(
        agent, evaluation_config, parents, final=True, smoke=smoke, sweep=sweep, baseline=baseline)
    write(root / 'final' / f'task-{index:03d}.json',
          dict(label=label, checkpoint=str(checkpoint), sha256=checksum(checkpoint), **metrics))
    print(label, metrics, flush=True)


def main():
    """Parse the sweep and stage, then run that stage (one array task for training stages)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('manifest', 'baseline', 'screen', 'select', 'continue', 'final', 'rank'))
    parser.add_argument('--campaign', choices=(LEGACY.name, FOLLOWUP.name, *CAMPAIGN4_ARMS), default=LEGACY.name)
    parser.add_argument('--task-count', type=int, help='explicit array size for a Campaign 4 arm')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--task', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--smoke', action='store_true', help='use a tiny isolated local smoke sweep')
    args = parser.parse_args()
    # Campaign 4 arms need an explicit task count; earlier sweeps have fixed tasks.
    if args.campaign in CAMPAIGN4_ARMS:
        if args.task_count is None or args.task_count < len(RECIPES):  # at least one task per recipe
            parser.error(f'Campaign 4 requires --task-count of at least {len(RECIPES)}')
        sweep = attack_sweep(args.task_count, args.campaign)
    else:
        if args.task_count is not None:  # only Campaign 4 takes a task count
            parser.error('--task-count is for Campaign 4')
        sweep = FOLLOWUP if args.campaign == FOLLOWUP.name else LEGACY
    if args.smoke and args.output is None:  # keep smoke output away from real runs
        parser.error('--smoke requires an explicit separate --output directory')
    training = REPO.parent / 'data' / 'training'
    default_output = (training / 'campaign4' / sweep.name.removeprefix('campaign4-')
                      if sweep.name in CAMPAIGN4_ARMS else training / f'self-play-{sweep.learner}')
    root = (args.output or default_output).resolve()
    if args.stage == 'baseline' and sweep == LEGACY:  # legacy sweep has no baseline
        parser.error('The baseline stage is for --campaign task185 or a Campaign 4 arm')
    # Manifest, select and rank run once; other stages run one locked array task.
    if args.stage == 'manifest':
        for seed in sweep.parents:  # verify every parent checksum
            parent_path(seed)
        write(root / 'manifest.json', dict(version=1, learner=sweep.learner, parent_sha256=sweep.parents,
                                         recipes=RECIPES, tasks=list(sweep.tasks), screen_steps=SCREEN_STEPS,
                                         evaluation_interval=EVAL_INTERVAL, plateau_patience=PATIENCE,
                                         plateau_min_gain=MIN_GAIN, slow_contact_guardrail=GUARDRAIL))
        print(f'{len(sweep.tasks)} screening tasks', flush=True)
    elif args.stage == 'select':
        select(root, smoke=args.smoke, sweep=sweep)
    elif args.stage == 'rank':
        count = len(read(root / 'shortlist.json'))
        reports = [read(root / 'final' / f'task-{i:03d}.json') for i in range(count + 1)]
        candidates = sorted(reports[1:], key=lambda row: (not row['eligible'], -selection_value(row), row['label']))
        winner = next((row['label'] for row in candidates
                       if row['eligible'] and selection_value(row) > selection_value(reports[0])), None)
        write(root / 'ranking.json', dict(baseline=reports[0], candidates=candidates, winner=winner))
        print(f'Winner: {winner or "no eligible improvement over the frozen baseline"}')
    else:
        # Validate the array task index.
        if args.task < 0:
            parser.error('--task must be nonnegative')
        if args.stage == 'screen' and args.task >= len(sweep.tasks):  # past the last screening task
            parser.error(f'Screening task must be below {len(sweep.tasks)}')
        torch.set_num_threads(1)
        device = str(validate_device(args.device))
        lock = root / 'locks' / f'{args.stage}-{args.task:03d}.lock'
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open('a') as file:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            parents = load_parents(device, sweep)
            # Dispatch baseline, final evaluation, or screening/continuation training.
            if args.stage == 'baseline':
                if args.task != 0:  # single-task stage
                    parser.error('The baseline stage has exactly one task')
                write_baseline(root, parents, sweep, args.smoke)
            elif args.stage == 'final':
                final_task(args.task, root, parents, device, smoke=args.smoke, sweep=sweep)
            else:
                selected = read(root / 'shortlist.json')[args.task] if args.stage == 'continue' else None
                task = selected['task'] if selected is not None else sweep.tasks[args.task]
                train_task(task, root, parents, device, stage=args.stage, smoke=args.smoke, selected=selected, sweep=sweep)


# Run as a script.
if __name__ == '__main__':
    main()

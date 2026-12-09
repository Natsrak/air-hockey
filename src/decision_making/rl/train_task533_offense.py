# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Run the matched Task 533 offense pilot and evaluate every trained checkpoint."""

import argparse
from collections import defaultdict
from decision_making import portable_lock as fcntl
from itertools import product
import os
from pathlib import Path
from statistics import mean

import torch

from decision_making.cluster.experiments import checksum, code_fingerprint, digest, read, write
from .evaluate import load_agent
from .offense_curriculum import (ARMS, HARD_CAP, SETUP_BONUS, SETUP_INCOMING, SETUP_OUTGOING,
                                 SETUP_SHOT_SPEED, SETUP_WINDOW, SPEED_FULL, SPEED_START)
from .train_scripted import RECIPES, checked_parent, evaluate, report_path, speed_summary, train


PARENT = 'rank01_task533_seed519002'
PARENT_SHA = '7d9a0619bcf95060120fa4a0356ec71ac490178df0b6b3d14442490dc0f1de38'
BANK_MANIFEST_SHA = 'cc5f379faec506a3e1b823775ec074cc63434e264677247e02084a6abb0f3589'
RECIPE = 4
STAGES = ('prepare', 'train', 'final', 'report')


def tasks(spec):
    """List the (offense arm, replicate) training tasks."""
    return tuple(product(ARMS, range(1 if spec['smoke'] else 3)))


def prepare(root, inputs, smoke):
    """Freeze the experiment manifest from the verified Jonah bank run."""
    prior_path = inputs / 'bank_manifest.json'
    # The prior manifest, recipe and held-out suite must be unchanged.
    if checksum(prior_path) != BANK_MANIFEST_SHA:
        raise ValueError('Expected the frozen manifest from the original Jonah bank run')
    prior = read(prior_path)
    if prior['spec']['recipes'][RECIPE] != RECIPES[RECIPE]:  # recipe drifted
        raise ValueError('The selected PPO recipe changed')
    held_out = prior['evaluation_schedules']['held_out']
    if sum(row[3] is None for row in held_out) != 600 or sum(row[3] is not None for row in held_out) != 400:
        raise ValueError('The frozen held-out suite must have 600 live rallies and 400 bank drills')
    spec = dict(version=1, smoke=smoke, rules='campaign4_offense', opponent='aggressive_human',
                parents={PARENT: PARENT_SHA}, parent_paths={PARENT: str(inputs / f'{PARENT}.pt')},
                code=code_fingerprint(), bank_manifest_sha256=BANK_MANIFEST_SHA,
                seeds=dict(confirmation=522000), recipe=RECIPES[RECIPE],
                confirmation_steps=128 if smoke else 262144, phase_fractions=[.25] * 4,
                arms=ARMS, possession_fraction=.25,
                reward=dict(original=prior['spec']['reward'], hard_cap=HARD_CAP, speed_start=SPEED_START,
                            speed_full=SPEED_FULL, forecast_seconds=3., setup_bonus=SETUP_BONUS,
                            setup_window=SETUP_WINDOW, setup_incoming=SETUP_INCOMING,
                            setup_outgoing=SETUP_OUTGOING, setup_speed_reduction=.50,
                            setup_shot_speed=SETUP_SHOT_SPEED))
    agent, config = load_agent(checked_parent(spec, PARENT))
    # Parent must be the 8-input, XY-target interception policy.
    if (config['interface_version'] != 3 or config['environment_kwargs']['action_mode'] != 'xy'
            or agent.network.actor[0].in_features != 8
            or agent.network.actor[-1].out_features != 2):
        raise ValueError('Unexpected parent policy interface')
    # Smoke runs keep one live rally and one drill per phase.
    if smoke:
        held_out = [next(row for row in held_out if row[0] == phase and (row[3] is not None) == drill)
                    for phase, drill in product(range(4), (False, True))]
    manifest = dict(spec=spec, catalogs={split: prior['catalogs'][split] for split in ('train', 'held_out')},
                    evaluation_schedules={'held_out': held_out})
    path = root / 'manifest.json'
    # Reuse an identical manifest; refuse to overwrite a different one.
    if path.exists():
        if digest(read(path)) != digest(manifest):  # different experiment
            raise ValueError('Run directory already contains a different frozen experiment')
    else:
        write(path, manifest)


def evaluate_task(root, manifest, task):
    """Evaluate the frozen parent (task 0) or one trained checkpoint on the held-out suite."""
    spec = manifest['spec']
    # Task 0 is the frozen parent; later tasks are trained runs.
    if task == 0:
        parent, = spec['parents']
        path = checked_parent(spec, parent)
        row = dict(label='frozen', checkpoint=str(path), sha256=spec['parents'][parent])
    else:
        row = read(report_path(root, 'confirm', task - 1))
        path = Path(row['checkpoint'])
        if checksum(path) != row['sha256']:  # checkpoint must match its training report
            raise ValueError('Trained checkpoint changed before evaluation')
        row['label'] = 'trained'
    row['metrics'] = evaluate(path, manifest, 'held_out')
    write(report_path(root, 'final', task), row)


def summarize_model(row):
    """Reduce one model's evaluation to scoring, defense and shot-speed statistics."""
    metrics = row['metrics']
    live = metrics['live']
    events = [event for rally in live for event in rally['goal_bound_releases']]
    examples = []
    shots = defaultdict(list)
    # Group goal-bound shot speeds by kind and keep a few setup examples.
    for rally in live:
        for event in rally['goal_bound_releases']:  # each goal-bound release
            shots[event['kind']].append(event['speed'])
            if event['setup'] is not None and len(examples) < 10:  # keep up to 10 setup replays
                examples.append(dict(seed=rally['seed'], learner_far=rally['learner_far'],
                                     difficulty=rally['phase'] + 1, opening=rally['planned_shot'],
                                     outcome=rally['outcome'], **event))
    banks = metrics['drills_by_protocol']['band_4']
    goals = metrics['live_outcomes'].get('scored', 0)
    conceded = metrics['live_outcomes'].get('conceded', 0)
    return dict(label=row['label'], arm=row.get('offense_arm'), seed=row.get('seed'),
                checkpoint=row['checkpoint'], sha256=row['sha256'], live_rallies=len(live),
                goals=goals, conceded=conceded, goal_differential=goals - conceded,
                hardest_bank_conceded=sum(rail['conceded'] for rail in banks.values()),
                hardest_bank_trials=sum(rail['count'] for rail in banks.values()),
                hardest_by_rail=banks, median_outgoing=metrics['outgoing_speed']['median'],
                goal_bound_speed_by_shot={kind: speed_summary(values) for kind, values in shots.items()},
                hard_goal_bound_releases=sum(event['speed'] >= SETUP_SHOT_SPEED for event in events),
                goal_bound_releases=len(events),
                setup_sequences=sum(event['setup'] is not None for event in events),
                replay_examples=examples, rejection_rate=metrics['rejection_rate'],
                eval_forecast_calls=sum(rally['forecast_calls'] for rally in live),
                eval_forecast_seconds=sum(rally['forecast_seconds'] for rally in live),
                train_forecast_calls=row.get('forecast_calls', 0),
                train_forecast_seconds=row.get('forecast_seconds', 0.))


def report(root, spec):
    """Compare each offense arm with the frozen parent and matched controls."""
    rows = [summarize_model(read(report_path(root, 'final', i)))
            for i in range(1 + len(tasks(spec)))]
    frozen, *trained = rows
    numeric = ('goals', 'conceded', 'goal_differential', 'hardest_bank_conceded',
               'hard_goal_bound_releases', 'setup_sequences')
    means = {arm: {key: mean(row[key] for row in trained if row['arm'] == arm) for key in numeric}
             for arm in ARMS}
    # An arm improves scoring only if it beats both the frozen parent and the control arm.
    for arm, stats in means.items():
        stats['goals_vs_frozen'] = stats['goals'] - frozen['goals']
        stats['goals_vs_control'] = stats['goals'] - means['control']['goals']
        stats['improved_scoring'] = stats['goals_vs_frozen'] > 0 and stats['goals_vs_control'] > 0
    control_by_seed = {row['seed']: row for row in trained if row['arm'] == 'control'}
    # Compare each run with the control run of the same seed.
    for row in trained:
        control = control_by_seed[row['seed']]
        row['goals_vs_matched_control'] = row['goals'] - control['goals']
        row['hardest_bank_conceded_vs_matched_control'] = (
            row['hardest_bank_conceded'] - control['hardest_bank_conceded'])
    ranking = sorted(trained, key=lambda row: (-row['goals'], row['conceded'], row['arm'], row['seed']))
    write(root / 'report.json', dict(frozen=frozen, arm_means=means, ranking=ranking))


def main():
    """Run one cluster stage (prepare, train, final or report) under a per-task lock."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--task', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    root, stage, task = args.output.resolve(), args.stage, args.task
    lock = root / 'locks' / f'{stage}-{task:03d}.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(1)
        # Prepare writes the manifest every other stage reads.
        if stage == 'prepare':
            if args.inputs is None:  # needs the prior run's files
                parser.error('prepare requires --inputs')
            prepare(root, args.inputs.resolve(), args.smoke)
            return
        manifest = read(root / 'manifest.json')
        spec = manifest['spec']
        # Dispatch to reporting, final evaluation or one training task.
        if stage == 'report':
            report(root, spec)
        elif stage == 'final':
            evaluate_task(root, manifest, task)
        else:
            arm, replicate = tasks(spec)[task]
            train(root, 'confirm', task, manifest, PARENT, RECIPE, replicate, offense_arm=arm)


# Run as a script.
if __name__ == '__main__':
    main()

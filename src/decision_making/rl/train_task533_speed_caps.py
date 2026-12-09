# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Sweep the original forward-velocity reward cap from Task 533 seed 522002."""

import argparse
from decision_making import portable_lock as fcntl
from itertools import product
import os
from pathlib import Path
from statistics import mean, median

import torch

from decision_making.cluster.experiments import checksum, code_fingerprint, digest, read, write
from .evaluate import load_agent
from .train_scripted import RECIPES, checked_parent, report_path, train
from .train_task533_offense import RECIPE, STAGES, evaluate_task


PARENT = 'control_task533_seed522002'
PARENT_SHA = 'b4567c0e65fded831a64073087c029e81c1fd7f164bfc4bce92b52fb9ca4fed0'
PRIOR_MANIFEST_SHA = '74cf223c9392499a91501a9ea84cdb7c011e2dec1f255e56cc313077345f798f'
CAPS = (3, 4, 5, 6)
SEEDS = (523000, 523001, 523002)
REFERENCE = dict(goals=57, conceded=70, fastest_bank_conceded=1, fastest_right_conceded=0)


def tasks(spec):
    """List the (speed cap, seed index) training tasks."""
    return tuple(product(spec['speed_caps'], range(len(spec['training_seeds']))))


def prepare(root, inputs, smoke):
    """Freeze the sweep manifest from the verified offense-pilot manifest."""
    source = inputs / 'offense_manifest.json'
    if checksum(source) != PRIOR_MANIFEST_SHA:  # must be the run that produced the parent
        raise ValueError('Expected the frozen manifest that produced control seed 522002')
    prior = read(source)
    original = prior['spec']
    schedule = prior['evaluation_schedules']['held_out']
    live = [row for row in schedule if row[3] is None]
    drills = [row for row in schedule if row[3] is not None]
    hardest = [row for row in drills if row[3]['protocol'] == 'band_4']
    # The held-out suite must match the agreed live-rally and fast-bank counts.
    if (len(live), len(drills), len(hardest),
            sum(row[3]['shot'] == 'right_bank' for row in hardest)) != (600, 400, 100, 50):
        raise ValueError('Unexpected held-out schedule for the agreed fast-bank gate')

    seeds = SEEDS[:1] if smoke else SEEDS
    spec = dict(version=1, rules=original['rules'], opponent=original['opponent'],
                smoke=smoke, speed_caps=CAPS, training_seeds=seeds, seeds=dict(confirmation=seeds[0]),
                parents={PARENT: PARENT_SHA}, parent_paths={PARENT: str(inputs / f'{PARENT}.pt')},
                code=code_fingerprint(), source_manifest_sha256=PRIOR_MANIFEST_SHA,
                confirmation_steps=128 if smoke else original['confirmation_steps'],
                recipe=original['recipe'], phase_fractions=original['phase_fractions'],
                possession_fraction=original['possession_fraction'],
                reward=original['reward']['original'], frozen_reference=REFERENCE,
                defense_gate=dict(max_fastest_conceded=1, max_fastest_right_conceded=0))
    agent, config = load_agent(checked_parent(spec, PARENT))
    # Parent interface and saved PPO settings must match the planned recipe.
    if (agent.network.actor[0].in_features != 8 or agent.network.actor[-1].out_features != 2
            or config['interface_version'] != 3 or config['environment_kwargs']['action_mode'] != 'xy'
            or spec['recipe'] != RECIPES[RECIPE]
            or config['ppo']['learning_rate'] != spec['recipe']['learning_rate']
            or config['ppo']['gamma'] != spec['recipe']['gamma']
            or config['network']['initial_std'] != spec['recipe']['exploration_std']):
        raise ValueError('Parent interface or saved recipe differs from the planned transfer')

    # Smoke runs keep one live rally per phase and one fast bank per rail.
    if smoke:
        schedule = [next(row for row in live if row[0] == phase) for phase in range(4)]
        schedule += [next(row for row in hardest if row[3]['shot'] == shot)
                     for shot in ('left_bank', 'right_bank')]
    manifest = dict(spec=spec, catalogs=prior['catalogs'], evaluation_schedules={'held_out': schedule})
    path = root / 'manifest.json'
    # Reuse an identical manifest; refuse to overwrite a different one.
    if path.exists():
        if digest(read(path)) != digest(manifest):  # different experiment
            raise ValueError('Run directory already contains a different frozen experiment')
    else:
        write(path, manifest)


def summarize_model(row):
    """Reduce one model's evaluation to scoring, fast-bank defense and release speed."""
    metrics = row['metrics']
    fastest = metrics['drills_by_protocol']['band_4']
    outcomes = metrics['live_outcomes']
    speeds = [speed for rally in metrics['live'] for speed in rally['learner_forward_release_speeds']]
    goals, conceded = outcomes.get('scored', 0), outcomes.get('conceded', 0)
    return dict(label=row['label'], cap=row.get('forward_speed_cap'), seed=row.get('seed'),
                checkpoint=row['checkpoint'], sha256=row['sha256'],
                goals=goals, conceded=conceded, goal_differential=goals - conceded,
                live_rallies=len(metrics['live']), bank_drills=len(metrics['fast_banks']),
                fastest_bank_conceded=sum(rail['conceded'] for rail in fastest.values()),
                fastest_bank_trials=sum(rail['count'] for rail in fastest.values()),
                fastest_right_conceded=fastest['right_bank']['conceded'],
                fastest_right_trials=fastest['right_bank']['count'],
                fastest_by_rail=fastest, live_outcomes=outcomes,
                median_forward_release_speed=median(speeds) if speeds else None)


def qualifies(row, gate):
    """Return whether a run concedes few enough of the fastest bank shots."""
    return (row['fastest_bank_conceded'] <= gate['max_fastest_conceded']
            and row['fastest_right_conceded'] <= gate['max_fastest_right_conceded'])


def ranking_key(row):
    """Sort by goals, goal differential, then faster forward releases."""
    speed = row['median_forward_release_speed']
    return (-row['goals'], -row['goal_differential'],
            -speed if speed is not None else float('inf'), row['cap'], row['seed'])


def report(root, spec):
    """Gate each cap's runs on defense, compare with matched controls and rank them."""
    frozen, *trained = [summarize_model(read(report_path(root, 'final', i)))
                         for i in range(1 + len(tasks(spec)))]
    baseline_matches = (not spec['smoke']
                        and all(frozen[key] == value for key, value in spec['frozen_reference'].items()))
    controls = {row['seed']: row for row in trained if row['cap'] == 3}
    metrics = ('goals', 'conceded', 'goal_differential', 'fastest_bank_conceded',
               'fastest_right_conceded', 'median_forward_release_speed')
    # Every full run must have finished the whole held-out suite.
    for row in (frozen, *trained):
        if not spec['smoke'] and (row['live_rallies'], row['bank_drills'],
                                  row['fastest_bank_trials'], row['fastest_right_trials']) != (600, 400, 100, 50):  # suite incomplete
            raise ValueError('Evaluation did not complete the agreed suite')
    # Apply the defense gate and diff each run against its cap-3 control.
    for row in trained:
        control = controls[row['seed']]
        row['passes_defense_gate'] = qualifies(row, spec['defense_gate'])
        row['improves_offense'] = (baseline_matches and row['cap'] > 3 and row['passes_defense_gate']
                                  and row['goals'] > spec['frozen_reference']['goals'])
        row['vs_matched_control'] = {
            key: row[key] - control[key] if row[key] is not None and control[key] is not None else None
            for key in metrics
        }

    ranking = sorted((row for row in trained if row['passes_defense_gate']), key=ranking_key)
    cap_summary = {}
    # Average each speed cap across its seeds.
    for cap in spec['speed_caps']:
        rows = [row for row in trained if row['cap'] == cap]
        cap_summary[str(cap)] = dict(
            mean_goals=mean(row['goals'] for row in rows),
            mean_fastest_banks_conceded=mean(row['fastest_bank_conceded'] for row in rows),
            passes=sum(row['passes_defense_gate'] for row in rows), seeds=len(rows))
    write(root / 'report.json', dict(frozen=frozen, frozen_reference_matches=baseline_matches,
                                    cap_summary=cap_summary, ranking=ranking, all_runs=trained,
                                    stronger_cap_qualifies=any(row['cap'] > 3 for row in ranking),
                                    any_offensive_improvement=any(row['improves_offense'] for row in trained)))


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
            cap, replicate = tasks(spec)[task]
            train(root, 'confirm', task, manifest, PARENT, RECIPE, replicate, forward_speed_cap=cap)


# Run as a script.
if __name__ == '__main__':
    main()

# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Staged human-opponent pilot, transfer sweep, and held-out evaluation."""

import argparse
from contextlib import contextmanager
from decision_making import portable_lock as fcntl
from itertools import product
import os
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

from decision_making.cluster.experiments import checksum, code_fingerprint, digest, read, write
from .evaluate import load_agent
from .human_opponent_pilot import AttackObserver, catalog, opening_options, verify_bank
from .scripted_curriculum import MIXTURES, SHOTS, ScriptedRallyEnv
from .scripted_shot_calibration import SPLITS, controlled_attempt
from .train_scripted import CELLS, RECIPES, checked_parent, evaluate, report_path, rng_for, run_episode, train


PARENTS = {
    'rank01_task133_seed468002': 'c7a1be27d4d0d7536db44f7fce9eb512aab0e1264b9b667214d520ca35f26738',
    'rank02_task133_seed468001': 'a34190cbe52b38fb3db620868a7aa5ed03d74a659a65590b52583d8121e3a04b',
    'rank03_task185_seed468002': 'eae2c836fc6cb8afd8b3321b334196fb8fb0b315b1c49958b0df48b70d8d427d',
}
PROTOCOLS = {'previous_launch': None, 'fast_arrival': (3.5, 4.25)}
FEEDS = tuple(product(('development', 'held_out'), PROTOCOLS, (False, True), SHOTS[1:]))
SEEDS = dict(calibration=481_000, bank_verification=482_000, pace=483_000,
             train_catalog=484_000, development_catalog=485_000, held_out_catalog=486_000,
             development_feeds=487_000, held_out_feeds=488_000,
             screen=489_000, confirmation=490_000, development_live=491_000, held_out_live=492_000)
STAGES = ('prepare', 'catalog', 'pace', 'feeds', 'freeze', 'baseline', 'screen',
          'select', 'confirm', 'final', 'report')


def tasks(spec, *, screening, parents=PARENTS):
    recipes = range(len(RECIPES)) if screening else (None,)
    replicates = range(1 if spec['smoke'] else 3)
    if spec['smoke'] and screening:
        recipes = range(1)
    return tuple(product(parents, recipes, replicates))


def prepare(root, inputs, smoke):
    original = inputs / 'previous_human_manifest.json'
    spec = dict(version=1, smoke=smoke, opponent='aggressive_human', seeds=SEEDS, mixtures=MIXTURES,
                parents=PARENTS, parent_paths={key: str(inputs / f'{key}.pt') for key in PARENTS},
                previous_manifest=str(original), previous_manifest_sha256=checksum(original),
                code=code_fingerprint(), recipes=RECIPES, phase_fractions=(.25,) * 4,
                screen_steps=32 if smoke else 262_144, confirmation_steps=32 if smoke else 1_048_576,
                live_per_phase=dict(development=4 if smoke else 75, held_out=4 if smoke else 150),
                banks_per_cell=dict(development=1 if smoke else 25, held_out=1 if smoke else 50),
                reward=dict(corner_stall_rate=0., terminal_corner_stall=0., corner_position_rate=.50),
                protocols=PROTOCOLS, bank_goal_rate=.70, bank_median_arrival=3.5, pace_gain=.25)
    for parent in PARENTS:
        checked_parent(spec, parent)
    path = root / 'spec.json'
    if path.exists() and digest(read(path)) != digest(spec):
        raise ValueError('Run directory already has different inputs or source code')
    write(path, spec)


@contextmanager
def environment(spec, mode, parent=None, *, meter=False):
    path = checked_parent(spec, parent or next(iter(PARENTS)))
    agent, config = load_agent(path)
    env = ScriptedRallyEnv(agent, config, opponent=mode)
    observer = None
    try:
        if meter:
            observer = AttackObserver(env.tables[0].physics.model_path)
            env.attack_observer = observer
        yield agent, env
    finally:
        if observer is not None:
            observer.close()
        env.close()


def prepare_catalog(root, spec, task):
    phase, shot = CELLS[task]
    size = 2 if spec['smoke'] else 16
    with environment(spec, spec['opponent']) as (_, env):
        gate = None
        if phase == 3 and shot != 'direct':
            rng = rng_for('calibration', task, SEEDS)
            rows = catalog(env, rng, phase, shot, 2 if spec['smoke'] else 12)
            gate = verify_bank(env, rng_for('bank_verification', task, SEEDS), rows, shot,
                               12 if spec['smoke'] else 100)
        catalogs = {split: catalog(env, rng_for(f'{split}_catalog', task, SEEDS), phase, shot, size)
                    for split in SPLITS}
    write(report_path(root, 'catalog', task), dict(phase=phase, shot=shot, catalogs=catalogs, gate=gate))


def pace(root, spec, task):
    previous = Path(spec['previous_manifest'])
    if checksum(previous) != spec['previous_manifest_sha256']:
        raise ValueError('The previous human manifest changed')
    original = read(previous)['human_catalog']
    parent = tuple(PARENTS)[task]
    rng = rng_for('pace', task, SEEDS)
    scenarios = []
    for phase, shot in CELLS:
        for far in (False, True):
            rows = original[phase][shot][str(int(far))]
            for index in rng.choice(len(rows), size=1 if spec['smoke'] else 2, replace=False):
                scenarios.append((phase, shot, far, rows[index], int(rng.integers(2**32))))

    result = {}
    for mode in ('human', spec['opponent']):
        with environment(spec, mode, parent, meter=True) as (agent, env):
            rallies = []
            for phase, shot, far, row, seed in scenarios:
                env.set_phase(phase)
                rally = run_episode(env, agent, seed, opening_options(row, far, shot))
                meter = env.attack_observer
                rallies.append(dict(phase=phase, shot=shot, learner_far=far, seed=seed,
                                    outcome=rally['outcome'], attempts=meter.attempts,
                                    seconds=meter.seconds, opening_on_goal=meter.openings))
        result[mode] = rallies
    write(report_path(root, 'pace', task), dict(parent=parent, modes=result))


def prepare_feeds(root, spec, task):
    split, protocol, far, shot = FEEDS[task]
    rng = rng_for(f'{split}_feeds', task, SEEDS)
    with environment(spec, spec['opponent']) as (_, env):
        rows = [dict(controlled_attempt(env, rng, far, shot, i % 3, arrival_range=PROTOCOLS[protocol]),
                     protocol=protocol) for i in range(spec['banks_per_cell'][split])]
    write(report_path(root, 'feeds', task), dict(split=split, rows=rows))


def freeze(root, spec):
    cells = [read(report_path(root, 'catalog', task)) for task in range(len(CELLS))]
    pace_rows = [read(report_path(root, 'pace', task)) for task in range(len(PARENTS))]
    rates = {}
    for mode in ('human', spec['opponent']):
        rallies = [rally for parent in pace_rows for rally in parent['modes'][mode]]
        attempts = sum(row['attempts'] for row in rallies)
        seconds = sum(row['seconds'] for row in rallies)
        rates[mode] = dict(attempts=attempts, seconds=seconds,
                           attempts_per_minute=60 * attempts / seconds if seconds else None,
                           goal_directed_openings=sum(row['opening_on_goal'] for row in rallies),
                           rallies=len(rallies))
    original, aggressive = (rates[mode]['attempts_per_minute'] for mode in ('human', spec['opponent']))
    pace_passed = (original is not None and aggressive is not None
                   and aggressive > original and aggressive >= original * (1 + spec['pace_gain']))
    banks = {row['shot']: row['gate'] for row in cells if row['gate'] is not None}
    passed = pace_passed and all(gate['passed'] for gate in banks.values())
    gate_report = dict(passed=passed, banks=banks, pace_passed=pace_passed, pace=rates, by_parent=pace_rows)
    write(root / 'pilot_report.json', gate_report)
    if not passed and not spec['smoke']:
        raise ValueError(f'Pilot did not clear the agreed gates. See {root / "pilot_report.json"}')
    feeds = [read(report_path(root, 'feeds', task)) for task in range(len(FEEDS))]
    catalogs = {split: [{row['shot']: row['catalogs'][split] for row in cells if row['phase'] == phase}
                        for phase in range(4)] for split in SPLITS}
    write(root / 'manifest.json', dict(spec=spec, catalogs=catalogs,
                                      feeds={split: [feed for batch in feeds if batch['split'] == split
                                                     for feed in batch['rows']]
                                             for split in ('development', 'held_out')},
                                      pilot=gate_report))


def ranking_metrics(metrics):
    differential = sum(m['live_outcomes'].get('scored', 0) - m['live_outcomes'].get('conceded', 0)
                       for m in metrics)
    speed_samples = [speed for m in metrics for row in m['live'] for speed in row['learner_outgoing_speeds']]
    commands = sum(m['learner_commands'] for m in metrics)
    rejections = sum(m['learner_rejections'] for m in metrics)
    return dict(goal_differential=differential / len(metrics),
                median_outgoing_speed=median(speed_samples) if speed_samples else None,
                rejection_rate=rejections / commands if commands else None)


def ranking_key(row):
    speed = row['median_outgoing_speed']
    rejection = row['rejection_rate']
    return (-row['goal_differential'], -speed if speed is not None else float('inf'),
            rejection if rejection is not None else float('inf'))


def select(root, spec):
    rows = [read(report_path(root, 'screen', i)) for i, _ in enumerate(tasks(spec, screening=True))]
    result = {}
    for parent in PARENTS:
        recipes = {}
        for row in rows:
            if row['parent'] == parent:
                recipes.setdefault(row['recipe'], []).append(row['metrics'])
        ranked = [dict(recipe=recipe, **ranking_metrics(metrics)) for recipe, metrics in recipes.items()]
        ranked.sort(key=lambda row: (*ranking_key(row), row['recipe']))
        result[parent] = dict(selected=ranked[0]['recipe'], ranked=ranked)
    write(root / 'selection.json', result)


def evaluation_task(root, spec, manifest, stage, task):
    parents = tuple(PARENTS)
    if task < len(parents):
        parent = parents[task]
        checkpoint = checked_parent(spec, parent)
        result = dict(parent=parent, label='frozen', checkpoint=str(checkpoint), sha256=checksum(checkpoint))
    else:
        result = dict(read(report_path(root, 'confirm', task - len(parents))), label='fine_tuned')
        checkpoint = Path(result['checkpoint'])
        if checksum(checkpoint) != result['sha256']:
            raise ValueError('Confirmation checkpoint changed before held-out evaluation')
    result['metrics'] = evaluate(checkpoint, manifest, 'development' if stage == 'baseline' else 'held_out')
    write(report_path(root, stage, task), result)


def final_report(root, spec):
    final = [read(report_path(root, 'final', i))
             for i in range(len(PARENTS) + len(tasks(spec, screening=False)))]
    parents = {row['parent']: row for row in final if row['label'] == 'frozen'}
    candidates = [row for row in final if row['label'] == 'fine_tuned']
    rank = [dict(task=i, parent=row['parent'], seed=row['seed'], checkpoint=row['checkpoint'],
                 sha256=row['sha256'], **ranking_metrics([row['metrics']])) for i, row in enumerate(candidates)]
    rank.sort(key=lambda row: (*ranking_key(row), row['task']))
    comparisons = {}
    for parent, frozen in parents.items():
        metrics = [row['metrics'] for row in candidates if row['parent'] == parent]
        comparisons[parent] = dict(frozen=ranking_metrics([frozen['metrics']]),
                                   fine_tuned=ranking_metrics(metrics),
                                   goal_difference_delta_per_rally=
                                   mean(m['live_goal_difference'] for m in metrics)
                                   - frozen['metrics']['live_goal_difference'])
    write(root / 'report.json', dict(ranking=rank, parent_comparisons=comparisons,
                                    selection=read(root / 'selection.json'), held_out=final))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--task', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    root, stage, task = args.output.resolve(), args.stage, args.task
    lock = root / 'locks' / f'{stage}-{task:03d}.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if stage == 'prepare':
            if args.inputs is None:
                parser.error('prepare requires --inputs')
            prepare(root, args.inputs.resolve(), args.smoke)
            return
        spec = read(root / 'spec.json')
        torch.set_num_threads(1)
        if stage in ('catalog', 'pace', 'feeds'):
            {'catalog': prepare_catalog, 'pace': pace, 'feeds': prepare_feeds}[stage](root, spec, task)
        elif stage == 'freeze':
            freeze(root, spec)
        else:
            manifest = read(root / 'manifest.json')
            if not (manifest['pilot']['passed'] or spec['smoke']):
                raise ValueError('Human opponent pilot has not passed')
            if stage in ('baseline', 'final'):
                evaluation_task(root, spec, manifest, stage, task)
            elif stage in ('screen', 'confirm'):
                parent, recipe, replicate = tasks(spec, screening=stage == 'screen')[task]
                if recipe is None:
                    recipe = read(root / 'selection.json')[parent]['selected']
                train(root, stage, task, manifest, parent, recipe, replicate)
            elif stage == 'select':
                select(root, spec)
            elif stage == 'report':
                final_report(root, spec)


if __name__ == '__main__':
    main()

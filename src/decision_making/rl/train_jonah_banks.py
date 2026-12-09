# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Campaign 4 actor transfer against increasingly fast human-style bank shots."""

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
from .human_opponent_pilot import catalog, in_arrival_band, opening_options
from .scripted_curriculum import BANK_MIXTURES, SHOTS, BankCurriculumEnv, Stroke
from .scripted_shot_calibration import SPLITS, controlled_attempt, simulate_opening
from .train_human_scripted import ranking_metrics, tasks as sweep_tasks
from .train_scripted import (RECIPES, checked_parent, evaluate, evaluation_schedule, report_path,
                             rng_for, train)


SOURCE = '5c30f419c8cc2f845dbd522b67ee938c304dfa7e'
PARENTS = {
    'xy_campaign4_selfplay_task533_step000196608': 'd06eb5a4df8e295eed11ae1d733c60099f2be23f4c895072a5f706526c323d35',
    'xy_campaign4_selfplay_task6909_step000262144': 'f7610a126c0ddd2d31663b654a22ad44ff832a6d4bbbc9d19f936804ed4139b1',
    'xy_campaign4_selfplay_task10134_step000262144': 'b2de85e18097402d7d5b3f5b7cec38568f80abeebeac8a0fc8696dd98d1f59f1',
}
BANDS = ((1.5, 2., False), (2., 2.75, False), (2.75, 3.5, False), (3.5, 4.25, True))
BANK_PROFILES = (Stroke(2.15, 19., .18), Stroke(3., 33., .18),
                 Stroke(4., 52., .20), Stroke(5.5, 75., .20))
CELLS = tuple(product(range(4), SHOTS))
FEED_CELLS = tuple(product(('development', 'held_out'), range(4), (False, True), SHOTS[1:]))
SEEDS = dict(calibration=511000, verification=512000, train_catalog=513000,
             development_catalog=514000, held_out_catalog=515000, development_feeds=516000,
             held_out_feeds=517000, screen=518000, confirmation=519000,
             development_live=520000, held_out_live=521000)
STAGES = ('prepare', 'catalog', 'feeds', 'freeze', 'baseline', 'screen',
          'select', 'confirm', 'final', 'report')
HARDEST = 'band_4'


def tasks(spec, *, screening):
    """List (parent, recipe, replicate) tasks for the Campaign 4 parents."""
    return sweep_tasks(spec, screening=screening, parents=PARENTS)


def prepare(root, inputs, smoke):
    """Write the frozen spec after checking each parent's interception interface."""
    spec = dict(version=1, rules='campaign4_banks', opponent='aggressive_human', smoke=smoke,
                parent_source=dict(ref='codex/jonah-next', commit=SOURCE),
                parents=PARENTS, parent_paths={p: str(inputs / f'{p}.pt') for p in PARENTS},
                code=code_fingerprint(), seeds=SEEDS, recipes=RECIPES, mixtures=BANK_MIXTURES,
                phase_fractions=(.25,) * 4, bands=BANDS, defense_y=.207645,
                bank_profiles=[p.as_dict() for p in BANK_PROFILES],
                gate_trials=12 if smoke else 100, gate_rate=.70,
                screen_steps=32 if smoke else 262144, confirmation_steps=32 if smoke else 1048576,
                live_per_phase=dict(development=4 if smoke else 75, held_out=4 if smoke else 150),
                reward=dict(goal=10., aim_cap=2., speed_cap=3., speed_start=1.5,
                            speed_full=4., rally_seconds=15.))
    # Every parent must be an XY interception policy at the same defense line.
    for parent in PARENTS:
        _, config = load_agent(checked_parent(spec, parent))
        kwargs = config['environment_kwargs']
        if (config['environment'] != 'interception_2d' or config['interface_version'] != 3  # wrong interface
                or kwargs['action_mode'] != 'xy' or kwargs['defense_y'] != spec['defense_y']):
            raise ValueError(f'Unexpected transfer interface for {parent}')
    path = root / 'spec.json'
    if path.exists() and digest(read(path)) != digest(spec):  # refuse to mix experiments
        raise ValueError('Run directory has a different frozen spec')
    write(path, spec)


@contextmanager
def calibration_env(spec):
    """Open a bank-curriculum environment on the first parent, then close it."""
    agent, config = load_agent(checked_parent(spec, next(iter(PARENTS))))
    env = BankCurriculumEnv(agent, config)
    try:
        yield env
    finally:
        env.close()


def validate_physical_bank(env, spec, task, phase, shot, openings):
    """Gate a bank cell on how often openings reach goal inside the phase's speed band."""
    rng = rng_for('verification', task, spec['seeds'])
    band = spec['bands'][phase]
    rows = []
    # Alternate learner ends and cycle through the catalog openings.
    for i in range(spec['gate_trials']):
        far = bool(i % 2)
        pool = openings[str(int(far))]
        options = opening_options(pool[(i // 2) % len(pool)], far, shot)
        result = simulate_opening(env, rng, options)
        speed = env.flight.arrival_speed
        rows.append(dict(learner_far=far, early_bank=env.flight.early_bank(shot),
                         goal_path=result is not None, arrival_speed=speed,
                         in_band=in_arrival_band(speed, band)))
    passed = sum(r['goal_path'] and r['in_band'] for r in rows)
    observed = [r['arrival_speed'] for r in rows if r['arrival_speed'] is not None]
    return dict(passed=passed >= spec['gate_rate'] * len(rows), qualified=passed, trials=len(rows),
                early_banks=sum(r['early_bank'] for r in rows),
                bank_goals=sum(r['goal_path'] for r in rows),
                median_arrival=median(observed) if observed else None,
                arrival_range=[min(observed), max(observed)] if observed else None,
                target_band=band, samples=rows)


def prepare_catalog(root, spec, task):
    """Build one (phase, shot) cell's opening catalogs; bank cells must pass the physical gate first."""
    phase, shot = CELLS[task]
    size = 2 if spec['smoke'] else 12
    band = spec['bands'][phase] if shot != 'direct' else None
    profile = Stroke(**spec['bank_profiles'][phase]) if band else None
    result = dict(phase=phase, shot=shot, gate=None)
    try:
        with calibration_env(spec) as env:
            # Bank shots are calibrated to their speed band and gated.
            if band:
                openings = catalog(env, rng_for('calibration', task, spec['seeds']),
                                   phase, shot, size, profile=profile, arrival_band=band)
                result['gate'] = validate_physical_bank(env, spec, task, phase, shot, openings)
                # A failed full-run gate records the result and skips the catalogs.
                if not result['gate']['passed'] and not spec['smoke']:
                    write(report_path(root, 'catalog', task), result)
                    return
            result['catalogs'] = {
                split: catalog(env, rng_for(f'{split}_catalog', task, spec['seeds']),
                               phase, shot, size, profile=profile, arrival_band=band)
                for split in SPLITS
            }
    except ValueError as exc:
        result['catalog_error'] = str(exc)
    write(report_path(root, 'catalog', task), result)


def prepare_feeds(root, spec, task):
    """Generate one cell's controlled bank feeds inside its arrival-speed band."""
    split, phase, far, shot = FEED_CELLS[task]
    band = spec['bands'][phase]
    low, high = band[:2]
    rng = rng_for(f'{split}_feeds', task, spec['seeds'])
    # 50 development feeds per band, alternating the two extra draws across ends
    # and rails. Held-out has exactly 25 per end and rail in every band.
    extra = int(far == (shot == 'left_bank'))
    count = 1 if spec['smoke'] else (25 if split == 'held_out' else 12 + extra)
    with calibration_env(spec) as env:
        rows = []
        # Each feed must land in this phase's arrival-speed band.
        for i in range(count):
            feed = controlled_attempt(env, rng, far, shot, i % 3, arrival_range=(low, high),
                                      launch_range=(low * 1.4, high * 1.95))
            if not in_arrival_band(feed['arrival_speed'], band):  # landed outside the band
                raise ValueError(f'Controlled bank was assigned to the wrong speed band: {feed}')
            rows.append(dict(feed, protocol=f'band_{phase + 1}', phase=phase))
    write(report_path(root, 'feeds', task), dict(split=split, rows=rows))


def freeze(root, spec):
    """Check every cell's calibration gate, then freeze catalogs, feeds and schedules."""
    cells = [read(report_path(root, 'catalog', i)) for i in range(len(CELLS))]
    gates = [dict(phase=r['phase'], shot=r['shot'], gate=r['gate'],
                  catalog_error=r.get('catalog_error')) for r in cells]
    passed = all(not row['catalog_error'] and
                 (row['shot'] == 'direct' or (row['gate'] and row['gate']['passed']))
                 for row in gates)
    pilot = dict(passed=passed, cells=gates)
    write(root / 'pilot_report.json', pilot)
    if not passed:  # stop before freezing a failed calibration
        raise ValueError(f'Physical calibration gate failed. See {root / "pilot_report.json"}')
    batches = [read(report_path(root, 'feeds', i)) for i in range(len(FEED_CELLS))]
    catalogs = {split: [{row['shot']: row['catalogs'][split] for row in cells if row['phase'] == phase}
                        for phase in range(4)] for split in SPLITS}
    feeds = {split: [feed for batch in batches if batch['split'] == split for feed in batch['rows']]
             for split in ('development', 'held_out')}
    schedules = {split: evaluation_schedule(spec, feeds[split], split) for split in feeds}
    write(root / 'manifest.json', dict(spec=spec, pilot=pilot, catalogs=catalogs,
                                      feeds=feeds, evaluation_schedules=schedules))


def bank_metrics(metrics):
    """Return the concession rate on the fastest bank band across both rails."""
    rails = metrics['drills_by_protocol'][HARDEST]
    return sum(r['conceded'] for r in rails.values()) / sum(r['count'] for r in rails.values())


def summarize_models(metrics):
    """Combine the ranking metrics with the mean hardest-bank concession rate."""
    return dict(**ranking_metrics(metrics),
                hardest_bank_concession_rate=mean(bank_metrics(m) for m in metrics))


def select(root, spec):
    """Per parent, pick the recipe that concedes fewest fast banks without losing goal differential."""
    screen = [read(report_path(root, 'screen', i)) for i, _ in enumerate(tasks(spec, screening=True))]
    results = {}
    # Compare each parent's screened recipes with its frozen baseline.
    for i, parent in enumerate(PARENTS):
        baseline = read(report_path(root, 'baseline', i))['metrics']
        frozen = summarize_models([baseline])
        recipes = {}
        # Group this parent's screening results by recipe.
        for row in screen:
            if row['parent'] == parent:
                recipes.setdefault(row['recipe'], []).append(row['metrics'])
        ranked = []
        # A recipe is eligible only if it keeps the frozen goal differential.
        for recipe, metrics in recipes.items():
            stats = summarize_models(metrics)
            ranked.append(dict(recipe=recipe, **stats,
                               eligible=stats['goal_differential'] >= frozen['goal_differential']))
        ranked.sort(key=lambda r: (not r['eligible'], r['hardest_bank_concession_rate'],
                                   -r['goal_differential'], r['recipe']))
        results[parent] = dict(selected=ranked[0]['recipe'] if ranked[0]['eligible'] else None,
                               frozen=frozen, ranked=ranked)
    write(root / 'selection.json', results)


def evaluation_task(root, spec, manifest, stage, task):
    """Evaluate a frozen parent or a fine-tuned checkpoint on the development or held-out suite."""
    # The first tasks are the frozen parents; the rest are confirmation runs.
    if task < len(PARENTS):
        parent = tuple(PARENTS)[task]
        checkpoint = checked_parent(spec, parent)
        result = dict(parent=parent, label='frozen', checkpoint=str(checkpoint), sha256=checksum(checkpoint))
    else:
        result = read(report_path(root, 'confirm', task - len(PARENTS)))
        # Pass through runs skipped for lack of an eligible recipe.
        if result.get('skipped'):
            write(report_path(root, stage, task), result)
            return
        result['label'] = 'fine_tuned'
        checkpoint = Path(result['checkpoint'])
        if checksum(checkpoint) != result['sha256']:  # checkpoint must match its training report
            raise ValueError('Confirmation checkpoint changed')
    result['metrics'] = evaluate(checkpoint, manifest, 'development' if stage == 'baseline' else 'held_out')
    write(report_path(root, stage, task), result)


def report(root, spec):
    """Judge each parent's fine-tunes against it and rank every fine-tuned checkpoint."""
    rows = [read(report_path(root, 'final', i)) for i in range(len(PARENTS) + len(tasks(spec, screening=False)))]
    results, ranking = {}, []
    # Success means fewer fast-bank goals conceded without losing goal differential.
    for baseline in rows[:len(PARENTS)]:
        parent = baseline['parent']
        frozen = summarize_models([baseline['metrics']])
        candidates = [r for r in rows if r['parent'] == parent and r['label'] == 'fine_tuned']
        if not candidates:  # no eligible recipe was trained
            results[parent] = dict(frozen=frozen, fine_tuned=None, success=False, status='no_eligible_recipe')
            continue
        fine_tuned = summarize_models([r['metrics'] for r in candidates])
        success = (fine_tuned['hardest_bank_concession_rate'] < frozen['hardest_bank_concession_rate']
                   and fine_tuned['goal_differential'] >= frozen['goal_differential'])
        results[parent] = dict(frozen=frozen, fine_tuned=fine_tuned, success=success)
        # Add each fine-tuned checkpoint to the overall ranking.
        for candidate in candidates:
            ranking.append(dict(parent=parent, seed=candidate['seed'], checkpoint=candidate['checkpoint'],
                                sha256=candidate['sha256'], **summarize_models([candidate['metrics']])))
    ranking.sort(key=lambda r: (r['hardest_bank_concession_rate'], -r['goal_differential'], r['checkpoint']))
    write(root / 'report.json', dict(ranking=ranking, parent_comparisons=results, held_out=rows,
                                    selection=read(root / 'selection.json')))


def main():
    """Run one staged cluster step under a per-task lock."""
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
        torch.set_num_threads(1)
        # Prepare writes the spec every other stage reads.
        if stage == 'prepare':
            if args.inputs is None:  # needs the parent checkpoints
                parser.error('prepare requires --inputs')
            prepare(root, args.inputs.resolve(), args.smoke)
            return
        spec = read(root / 'spec.json')
        # Calibration stages build data; later stages need the frozen manifest.
        if stage in ('catalog', 'feeds'):
            (prepare_catalog if stage == 'catalog' else prepare_feeds)(root, spec, task)
        elif stage == 'freeze':
            freeze(root, spec)
        else:
            manifest = read(root / 'manifest.json')
            if not manifest['pilot']['passed']:  # calibration gate must have passed
                raise ValueError('Run needs a passing frozen pilot and evaluation schedules')
            # Dispatch evaluation, training, recipe selection or the final report.
            if stage in ('baseline', 'final'):
                evaluation_task(root, spec, manifest, stage, task)
            elif stage in ('screen', 'confirm'):
                parent, recipe, replicate = tasks(spec, screening=stage == 'screen')[task]
                # Confirmation trains the selected recipe, or records a skip if none qualified.
                if stage == 'confirm':
                    recipe = read(root / 'selection.json')[parent]['selected']
                    if recipe is None:  # no eligible recipe for this parent
                        write(report_path(root, stage, task), dict(parent=parent, label='skipped', skipped=True))
                        return
                train(root, stage, task, manifest, parent, recipe, replicate)
            elif stage == 'select':
                select(root, spec)
            else:
                report(root, spec)


# Run as a script.
if __name__ == '__main__':
    main()

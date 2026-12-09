# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Calibrate, train and compare four Task 533 descendants on full-rail banks."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from decision_making import portable_lock as fcntl
from itertools import product
import os
from pathlib import Path

import numpy as np
import torch

from decision_making.cluster.experiments import checksum, code_fingerprint, digest, read, write
from .evaluate import load_agent
from .full_rail_curriculum import physical_bank, qualifies, rail_edges, verified_feed
from .human_opponent_pilot import opening_options, tune_opening
from .scripted_curriculum import BANK_MIXTURES, SHOTS, BankCurriculumEnv
from .scripted_shot_calibration import SPLITS, simulate_opening, target_window
from .train_jonah_banks import BANDS, BANK_PROFILES
from .train_scripted import RECIPES, checked_parent, evaluate, report_path, speed_summary, train
from .train_task533_offense import RECIPE
from .train_task533_speed_caps import PARENT, PARENT_SHA, PRIOR_MANIFEST_SHA


PARENTS = {
    PARENT: (3, PARENT_SHA),
    'task533_speed_cap3_seed523002': (3, 'c4445662eba460c6e2f23241a64ccf02fdaeba59852b4a0e7ff5ca2345d626b3'),
    'task533_speed_cap4_seed523001': (4, '4ce3f3e4e64b842fa1d269f3db08bdfa851b3ec48036322057eeec24116592a2'),
    'task533_speed_cap6_seed523000': (6, '13f0c7ba00ab965808e21ef0b5b3cb0809b03b55a0639c2597dfbaa1e5392a69'),
}
CELLS = tuple((phase, shot, far, segment)
              for phase, shot, far in product(range(4), SHOTS, (False, True))
              for segment in ((None,) if shot == 'direct' else range(4)))
DIRECT_SPEEDS = ((.46, .49, True), (.93, .97, True),
                 (1.81, 1.89, True), (3.16, 3.29, True))
CORNER_DOUBLE_SPEEDS = ((1.15, 1.65, False), (1.65, 2.10, False),
                        (2.10, 2.55, False), (2.55, 3.10, True))
STAGES = ('prepare', 'catalog', 'freeze', 'smoke', 'train', 'final', 'report')


def tasks(spec):
    """List the (parent, replicate) training tasks."""
    return tuple(product(PARENTS, range(1 if spec['smoke'] else 3)))


def prepare(root, inputs, smoke, require_early_bank):
    """Write the frozen spec after checking the legacy manifest and each parent's interface."""
    legacy = inputs / 'offense_manifest.json'
    if checksum(legacy) != PRIOR_MANIFEST_SHA:  # legacy schedule must be unchanged
        raise ValueError('The speed-cap sweep manifest has changed')
    spec = dict(version=1, rules='campaign4_full_rail', opponent='aggressive_human',
                parents={p: sha for p, (_, sha) in PARENTS.items()},
                parent_paths={p: str(inputs / f'{p}.pt') for p in PARENTS},
                reward_caps={p: cap for p, (cap, _) in PARENTS.items()},
                code=code_fingerprint(), legacy_path=str(legacy), legacy_sha256=PRIOR_MANIFEST_SHA,
                smoke=smoke, require_early_bank=require_early_bank,
                recipe=RECIPES[RECIPE], bands=BANDS, direct_bands=DIRECT_SPEEDS,
                double_bands=CORNER_DOUBLE_SPEEDS,
                mixtures=BANK_MIXTURES, seeds=dict(confirmation=524000),
                phase_fractions=(.25,) * 4, confirmation_steps=128 if smoke else 262144)
    # Every parent must be the 8-input XY interception policy at the same defense line.
    for parent in PARENTS:
        agent, config = load_agent(checked_parent(spec, parent))
        kwargs = config['environment_kwargs']
        if (config['environment'] != 'interception_2d' or config['interface_version'] != 3  # wrong interface
                or kwargs['action_mode'] != 'xy' or kwargs['defense_y'] != .207645
                or agent.network.actor[0].in_features != 8 or agent.network.actor[-1].out_features != 2):
            raise ValueError(f'Unexpected checkpoint interface for {parent}')
    path = root / 'spec.json'
    if path.exists() and digest(read(path)) != digest(spec):  # refuse to mix experiments
        raise ValueError('The run already has a different spec or code fingerprint')
    write(path, spec)


def check_replay(env, rng, row, far, shot, band, bounds):
    """Replay a stored opening with a fresh RNG and check it still qualifies."""
    # Physical strokes replay the mallet strike; feeds replay the launch directly.
    if row['method'] == 'physical':
        options = opening_options(row, far, row.get('strike_shot', shot))
        options['rail_contacts'] = row.get('rail_contacts', 1)
        options['rail_target'] = row.get('rail_target', False)
    else:
        options = dict(learner_far=far, shot=shot)
    result = simulate_opening(env, rng, options, feed=row.get('feed'))
    return qualifies(result, target_window(env, far, row['region']), band, bounds)


def prepare_cell(root, spec, task):
    """Build verified opening catalogs and bank drills for one (phase, shot, end, rail segment) cell."""
    phase, shot, far, segment = CELLS[task]
    prior = read(spec['legacy_path'])
    agent, config = load_agent(checked_parent(spec, PARENT))
    band = spec['bands'][phase] if segment is not None else spec['direct_bands'][phase]
    with closing(BankCurriculumEnv(agent, config)) as env:
        env.require_early_bank = spec['require_early_bank']
        env.set_phase(phase)
        bounds = None if segment is None else rail_edges(env.tables[far].physics)[segment:segment + 2]
        catalogs = {}
        # Fill each split's catalog with separate selection and replay RNGs.
        for split_index, split in enumerate(SPLITS):
            selection, replay = [np.random.default_rng(np.random.SeedSequence([524100, task, split_index, i]))
                                 for i in range(2)]
            stored = []
            # Direct shots: reuse legacy strokes that land in this phase's speed band.
            if segment is None:
                # Keep the frozen direct stroke profiles and positions by split.
                # The legacy sweep has no development catalog. Calibrate that split
                # independently with the same stroke profiles.
                rows = prior['catalogs'].get(split)
                if rows is not None:  # this split exists in the legacy sweep
                    # Re-simulate each legacy stroke and keep those in band.
                    for source in rows[phase][shot][str(int(far))]:
                        result = simulate_opening(env, selection, opening_options(source, far, shot))
                        if result and band[0] <= result['arrival_speed'] <= band[1]:  # arrives in band
                            stored.append({**source, **result, 'method': 'physical', 'segment': None})
                if rows is not None and not stored:  # legacy split gave nothing usable
                    raise ValueError(f'No usable frozen direct strokes in {split} phase {phase}, far={far}')
            count = 1 if spec['smoke'] else (4 if split == 'development' else 8)
            # Legacy direct strokes suffice; skip fresh calibration.
            if segment is None and stored:
                catalogs[split] = stored[:count]
                continue
            # Calibrate each opening, cycling through three target regions.
            for i in range(count):
                region = i % 3
                row = None
                # Bank segments: search for a physical stroke that hits this rail segment and replays.
                if segment is not None:
                    contacts = 2 if segment == 3 else 1
                    stroke_band = spec['double_bands'][phase] if contacts == 2 else band
                    # Up to 10 stroke attempts.
                    for _ in range(10):
                        row = physical_bank(env, selection, far, shot, BANK_PROFILES[phase], stroke_band,
                                            bounds, region, rail_contacts=contacts,
                                            rail_target=contacts == 2)
                        if row is not None and check_replay(  # found and replays
                                env, replay, dict(row, region=region), far, shot, stroke_band, bounds):
                            break
                        row = None
                # Direct shots: tune a fresh opening into the target region and band.
                if segment is None:
                    # Up to 12 tuning attempts.
                    for _ in range(12):
                        source = tune_opening(env, selection, phase, shot, far, region, arrival_band=band)
                        if source is not None:  # tuner found a candidate
                            result = simulate_opening(env, selection, opening_options(source, far, shot))
                            if qualifies(result, target_window(env, far, region), band, bounds):  # lands on target
                                row = {**source, **result, 'method': 'physical'}
                                break
                # A tuned direct opening must also replay.
                if row is not None and segment is None:
                    row.update(region=region)
                    if not check_replay(env, replay, row, far, shot, band, bounds):  # did not replay
                        row = None
                # No verified stroke for this slot: fail the cell.
                if row is None:
                    expected = spec['double_bands'][phase] if segment == 3 else band
                    raise ValueError(f'No verified human stroke for cell {CELLS[task]}, {split}, '
                                     f'arrival {expected}, rail bounds {bounds}')
                stored.append(dict(row, segment=segment))
            catalogs[split] = stored
        drills = {}
        # Generate verified drill feeds for the evaluation splits.
        for split_index, split in enumerate(('development', 'held_out')):
            rng = np.random.default_rng(np.random.SeedSequence([524200, task, split_index]))
            count = 1 if spec['smoke'] else ((5 if segment is None else 2) if split == 'development'
                                             else (20 if segment is None else 10))
            drills[split] = [
                dict(verified_feed(env, rng, far, shot, band, bounds),
                     phase=phase, learner_far=far, shot=shot, segment=segment,
                     protocol='direct' if segment is None else f'band_{phase + 1}')
                for _ in range(count)
            ]
    write(report_path(root, 'catalog', task), dict(cell=CELLS[task], catalogs=catalogs, drills=drills))


def start_identity(row):
    """Hash what makes an opening unique, to detect overlap between splits."""
    if row['method'] == 'feed':  # feeds are identified by their launch
        return digest(row['feed'])
    return digest([row['opening'], row['goal_x'], row['stroke']])


def freeze(root, spec):
    """Merge cell catalogs into the manifest with shuffled schedules and no split overlap."""
    cells = [read(report_path(root, 'catalog', task)) for task in range(len(CELLS))]
    catalogs = {split: [{shot: {'0': [], '1': []} for shot in SHOTS} for _ in BANDS]
                for split in SPLITS}
    schedules = {split: [] for split in ('development', 'held_out')}
    observed = {split: set() for split in SPLITS}
    coverage = []
    # Merge each cell's catalogs and schedule its live rallies and drills.
    for task, row in enumerate(cells):
        phase, shot, far, segment = CELLS[task]
        if row['cell'] != [phase, shot, far, segment]:  # report must match its task's cell
            raise ValueError(f'Mismatched catalog cell at task {task}')
        # Add each split's openings to the pooled catalog.
        for split, entries in row['catalogs'].items():
            if not entries:  # every split needs openings
                raise ValueError(f'Empty {split} catalog at task {task}')
            observed[split].update(start_identity(entry) for entry in entries)
            coverage.append(dict(phase=phase, shot=shot, learner_far=far, segment=segment,
                                 split=split, methods=dict(Counter(e['method'] for e in entries)),
                                 bounce_positions=[e['last_bounce_y'] for e in entries],
                                 rail_contacts=dict(Counter(str(e.get('rail_contacts', 0)) for e in entries))))
            pool = catalogs[split][phase][shot][str(int(far))]
            start_index = len(pool)
            pool.extend(entries)
            if split not in schedules:  # the training split is not scheduled
                continue
            rng = np.random.default_rng(np.random.SeedSequence([524300, task, SPLITS.index(split)]))
            live = 1 if spec['smoke'] else ((8 if segment is None else 3) if split == 'development'
                                           else (24 if segment is None else 9))
            order = np.resize(rng.permutation(len(entries)), live)
            # Schedule live rallies from this cell's openings.
            for index in order:
                options = dict(learner_far=far, shot=shot, opening_index=start_index + int(index))
                schedules[split].append((phase, int(rng.integers(2**32)), options, None))
            # Schedule this cell's drill feeds.
            for drill in row['drills'][split]:
                observed[split].add(start_identity(drill))
                options = {k: drill[k] for k in ('learner_far', 'shot', 'feed')}
                schedules[split].append((phase, int(rng.integers(2**32)), options, drill))
    # No opening may appear in two splits.
    for i, first in enumerate(SPLITS):
        for second in SPLITS[i + 1:]:  # each pair of splits once
            if observed[first] & observed[second]:  # shared opening
                raise ValueError(f'Opening overlap between {first} and {second}')
    # Shuffle each schedule with a fixed seed.
    for split, schedule in schedules.items():
        rng = np.random.default_rng(524400 + SPLITS.index(split))
        rng.shuffle(schedule)
    # A full run's held-out suite must have the agreed counts.
    if not spec['smoke']:
        held = schedules['held_out']
        counts = Counter('live' if drill is None else ('direct' if drill['shot'] == 'direct' else 'bank')
                         for _, _, _, drill in held)
        if counts != {'live': 768, 'bank': 640, 'direct': 160}:  # unexpected suite size
            raise ValueError(f'Unexpected held-out counts: {counts}')
    pilot = dict(passed=True, coverage=coverage)
    write(root / 'manifest.json', dict(spec=spec, pilot=pilot, catalogs=catalogs,
                                      evaluation_schedules=schedules))


def legacy_manifest(spec, smoke):
    """Load the verified speed-cap sweep manifest, trimmed to a few rallies for smoke runs."""
    path = Path(spec['legacy_path'])
    if checksum(path) != spec['legacy_sha256']:  # legacy file must be unchanged
        raise ValueError('The legacy schedule changed after preparation')
    manifest = read(path)
    # Smoke runs keep one hardest-phase live rally and one drill per bank shot.
    if smoke:
        rows = manifest['evaluation_schedules']['held_out']
        manifest['evaluation_schedules']['held_out'] = [
            next(row for row in rows if row[0] == 3 and row[3] is None),
            *(next(row for row in rows if row[0] == 3 and row[3] is not None
                   and row[3]['shot'] == shot) for shot in SHOTS[1:]),
        ]
    return manifest


def train_task(root, task, manifest):
    """Fine-tune one parent replicate with its own reward speed cap."""
    spec = manifest['spec']
    parent, replicate = tasks(spec)[task]
    train(root, 'confirm', task, manifest, parent, RECIPE, replicate,
          forward_speed_cap=spec['reward_caps'][parent])


def evaluate_task(root, task, manifest):
    """Evaluate a frozen parent or fine-tuned checkpoint on the new and legacy held-out suites."""
    spec = manifest['spec']
    # The first tasks are the frozen parents; the rest are fine-tuned runs.
    if task < len(PARENTS):
        parent = tuple(PARENTS)[task]
        checkpoint = checked_parent(spec, parent)
        row = dict(parent=parent, label='frozen', checkpoint=str(checkpoint),
                   sha256=spec['parents'][parent])
    else:
        row = read(report_path(root, 'confirm', task - len(PARENTS)))
        row['label'] = 'fine_tuned'
        checkpoint = Path(row['checkpoint'])
        if checksum(checkpoint) != row['sha256']:  # checkpoint must match its training report
            raise ValueError(f'Checkpoint changed before evaluation: {checkpoint}')
    row['metrics'] = evaluate(checkpoint, manifest, 'held_out')
    row['legacy'] = evaluate(checkpoint, legacy_manifest(spec, spec['smoke']), 'held_out')
    write(report_path(root, 'final', task), row)


def outcomes(rows):
    """Count goals and concessions over a group of rallies."""
    counts = Counter(row['outcome'] for row in rows)
    return dict(count=len(rows), goals=counts['scored'], conceded=counts['conceded'],
                concession_rate=counts['conceded'] / len(rows))


def summarize(row):
    """Reduce one evaluation to live, bank, fastest, late-segment, direct and legacy outcomes."""
    metrics = row['metrics']
    live = metrics['live']
    banks = [drill for drill in metrics['fast_banks'] if drill['planned_shot'] != 'direct']
    direct = [drill for drill in metrics['fast_banks'] if drill['planned_shot'] == 'direct']
    fastest = [drill for drill in banks if drill['phase'] == 3]
    late = [drill for drill in banks if drill['segment'] >= 2]
    previous_fastest = row['legacy']['drills_by_protocol']['band_4']
    grouped = {}
    # Break live rallies and drills down by opening type.
    for label, rows in (('live', live), ('drills', [*banks, *direct])):
        groups = defaultdict(list)
        # Key each rally by phase, shot, segment, method and rail contacts.
        for shot in rows:
            reference = shot.get('reference_rails') or ()
            key = (shot['phase'], shot['planned_shot'], shot['segment'], shot['opening_method'],
                   len(reference), shot.get('reference_rail_target', False))
            groups[key].append(shot)
        grouped[label] = [
            dict(phase=key[0], shot=key[1], segment=key[2], method=key[3], rail_contacts=key[4],
                 corner_target=key[5], **outcomes(shots))
            for key, shots in groups.items()
        ]
    result = {key: value for key, value in row.items() if key not in ('metrics', 'legacy')}
    scored = outcomes(live)
    return dict(result, goals=scored['goals'], conceded=scored['conceded'],
                goal_differential=scored['goals'] - scored['conceded'],
                bank=outcomes(banks), fastest=outcomes(fastest), late=outcomes(late),
                direct=outcomes(direct),
                legacy_fastest=sum(rail['conceded'] for rail in previous_fastest.values()),
                legacy_fastest_right=previous_fastest['right_bank']['conceded'],
                forward_release_speed=speed_summary([speed for rally in live
                                                     for speed in rally['learner_forward_release_speeds']]),
                rejection_rate=metrics['rejection_rate'], by_opening=grouped)


def gates(candidate, parent):
    """Check a fine-tune concedes fewer banks than its parent without losing elsewhere."""
    result = {key: candidate[key]['conceded'] < parent[key]['conceded']
              for key in ('bank', 'fastest')}
    result.update({key: candidate[key]['conceded'] <= parent[key]['conceded']
                   for key in ('late', 'direct')})
    result.update({key: candidate[key] <= parent[key]
                   for key in ('legacy_fastest', 'legacy_fastest_right')})
    result.update({key: candidate[key] >= parent[key] for key in ('goals', 'goal_differential')})
    return result


def report(root, spec):
    """Gate fine-tunes against their parents, rank qualifiers and select one per parent."""
    rows = [summarize(read(report_path(root, 'final', task)))
            for task in range(len(PARENTS) + len(tasks(spec)))]
    frozen = {row['parent']: row for row in rows if row['label'] == 'frozen'}
    candidates = [row for row in rows if row['label'] == 'fine_tuned']
    # A candidate qualifies only if it passes every gate against its parent.
    for row in candidates:
        row['gates'] = gates(row, frozen[row['parent']])
        row['qualifies'] = all(row['gates'].values())
    ranking = sorted((row for row in candidates if row['qualifies']),
                     key=lambda row: (row['fastest']['conceded'], row['bank']['conceded'],
                                      -row['goal_differential'], row['parent'], row['seed']))
    selected = {parent: next((row for row in ranking if row['parent'] == parent), baseline)
                for parent, baseline in frozen.items()}
    write(root / 'report.json', dict(frozen=frozen, candidates=candidates,
                                     ranking=ranking, selected=selected))


def smoke_check(root, manifest):
    """Train and evaluate one tiny run on a few representative rallies end to end."""
    smoke_root = root / 'smoke'
    spec = dict(manifest['spec'], smoke=True, confirmation_steps=128)
    rows = manifest['evaluation_schedules']['held_out']
    schedule = [next(row for row in rows if row[0] == phase and row[3] is None and row[2]['shot'] == 'direct')
                for phase in range(4)]
    schedule.append(next(
        row for row in rows if row[0] == 3 and row[3] is None and row[2]['shot'] == 'left_bank'
        and manifest['catalogs']['held_out'][3]['left_bank'][str(int(row[2]['learner_far']))]
        [row[2]['opening_index']]['segment'] == 3
    ))
    schedule.extend(next(row for row in rows if row[0] == 3 and row[3] is not None
                         and row[3]['shot'] == shot and row[3]['segment'] == segment)
                    for shot, segment in (('direct', None), ('left_bank', 0), ('right_bank', 3)))
    smoke = dict(manifest, spec=spec, evaluation_schedules={'held_out': schedule})
    write(smoke_root / 'manifest.json', smoke)
    train_task(smoke_root, 0, smoke)
    evaluate_task(smoke_root, 0, smoke)
    evaluate_task(smoke_root, len(PARENTS), smoke)
    frozen, candidate = [summarize(read(report_path(smoke_root, 'final', task)))
                         for task in (0, len(PARENTS))]
    write(smoke_root / 'report.json', dict(passed=True, frozen=frozen,
                                           candidate=candidate, gates=gates(candidate, frozen)))


def main():
    """Run one staged cluster step under a per-task lock."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--task', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')))
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--require-early-bank', action=argparse.BooleanOptionalAction, default=False,
                        help='require banks to bounce before midfield during calibration')
    args = parser.parse_args()
    root, stage, task = args.output.resolve(), args.stage, args.task
    lock = root / 'locks' / f'{stage}-{task:03d}.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(1)
        # Prepare needs inputs, calibration needs the spec, the rest need the manifest.
        if stage == 'prepare':
            if args.inputs is None:  # needs the parents and legacy manifest
                parser.error('prepare requires --inputs')
            prepare(root, args.inputs.resolve(), args.smoke, args.require_early_bank)
        elif stage in ('catalog', 'freeze'):
            spec = read(root / 'spec.json')
            if stage == 'catalog':  # one cell per task, else merge all cells
                prepare_cell(root, spec, task)
            else:
                freeze(root, spec)
        else:
            manifest = read(root / 'manifest.json')
            # Dispatch smoke check, training, final evaluation or report.
            if stage == 'smoke':
                smoke_check(root, manifest)
            elif stage == 'train':
                train_task(root, task, manifest)
            elif stage == 'final':
                evaluate_task(root, task, manifest)
            else:
                report(root, manifest['spec'])


# Run as a script.
if __name__ == '__main__':
    main()

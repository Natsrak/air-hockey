# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Recalibrate the human-style mallet and compare both opponents on matched openings."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from decision_making.cluster.experiments import checksum, read, write
from .evaluate import load_agent
from .human_scripted_mallet import (AIM_ERROR_METRES, HAND_DRAG, REACTION_SECONDS,
                                    WINDUP_HOLD_SECONDS, stroke_for)
from .scripted_curriculum import MIXTURES, SHOTS, ScriptedRallyEnv, Stroke
from .scripted_shot_calibration import physical_attempt, simulate_opening, target_window


CELLS = tuple((phase, shot) for phase, mix in enumerate(MIXTURES)
              for shot, weight in zip(SHOTS, mix) if weight)


def shot_options(row, far, shot):
    """Build reset options that replay a cataloged opening."""
    return dict(learner_far=far, shot=shot, opening=row['opening'],
                goal_x=row['goal_x'], stroke=Stroke(**row['stroke']))


def compare_cell(task):
    """Recalibrate one difficulty/shot cell for the human mallet and play both opponents."""
    checkpoint, phase, shot, original, per_side, seed = task
    torch.set_num_threads(1)
    agent, config = load_agent(checkpoint)
    human = ScriptedRallyEnv(agent, config, opponent='human')
    gantry = ScriptedRallyEnv(agent, config)
    rng = np.random.default_rng(seed)
    other_seeds = rng.integers(2**32, size=(2, per_side, 2))
    accepted = {'human': {}, 'gantry': {}}
    live = {'human': [], 'gantry': []}
    checks = []
    try:
        # Put both opponents at this difficulty.
        for env in (human, gantry):
            env.set_phase(phase)
        # Calibrate and compare with the learner at each end.
        for far in (False, True):
            side_key = str(int(far))
            # Start this end's empty opening pools.
            for pools in accepted.values():
                pools[side_key] = []
            tested = 0
            # Re-aim old openings with the human stroke, in random order.
            for row_index in rng.permutation(len(original[side_key])):
                old = original[side_key][row_index]
                tested += 1
                region = min(range(3), key=lambda i: abs(sum(target_window(human, far, i)) / 2
                                                         - old['crossing_x']))
                new = physical_attempt(human, rng, far, shot, stroke_for(phase, shot), region,
                                       opening=old['opening'], goal_x=old['goal_x'])
                # Keep matched pairs whose human opening succeeds.
                if new is not None:
                    accepted['human'][side_key].append(new)
                    accepted['gantry'][side_key].append(old)
                    # Stop once this end has enough pairs.
                    if len(accepted['human'][side_key]) == per_side:
                        break
            # Every end needs its full set of matched openings.
            if len(accepted['human'][side_key]) != per_side:
                raise ValueError(f'Only {len(accepted["human"][side_key])}/{per_side} calibrated '
                                 f'openings for difficulty {phase + 1}, {shot}, learner_far={far}')
            verified, early_banks = 0, 0
            # Validate each pair on fresh seeds and play both rallies.
            for i, (new, old) in enumerate(zip(accepted['human'][side_key], accepted['gantry'][side_key])):
                validation_rng = np.random.default_rng(other_seeds[int(far), i, 0])
                forecast = simulate_opening(human, validation_rng, shot_options(new, far, shot))
                verified += forecast is not None
                # Count banks that hit a rail too early.
                if shot != 'direct':
                    early_banks += human.flight.early_bank(shot)
                rally_seed = int(other_seeds[int(far), i, 1])
                live['human'].append(play_rally(human, agent, rally_seed, shot_options(new, far, shot)))
                live['gantry'].append(play_rally(gantry, agent, rally_seed, shot_options(old, far, shot)))
            checks.append(dict(learner_far=far, attempted=tested, accepted=per_side,
                               fresh_seed_goal=verified,
                               fresh_seed_early_bank=(early_banks if shot != 'direct' else None)))
    finally:
        human.close()
        gantry.close()
    return dict(phase=phase, shot=shot, catalog=accepted, live=live, calibration=checks)


def play_rally(env, agent, seed, options):
    """Play one rally to its end and record its outcome and puck speeds."""
    observation, _ = env.reset(seed=seed, options=options)
    # Step the learner until the rally ends.
    while True:
        observation, _, ended, truncated, info = env.step(agent.predict(observation))
        # Report the finished rally.
        if ended or truncated:
            return dict(seed=seed, learner_far=options['learner_far'], outcome=info['outcome'],
                        launch_speed=env.first_shot_speed, arrival_speed_before_defender_touch=env.flight.arrival_speed,
                        first_rails=env.flight.hits)


def speed_summary(speeds):
    """Count, median and range of the known speeds."""
    speeds = [speed for speed in speeds if speed is not None]
    # No speeds recorded.
    if not speeds:
        return dict(count=0, median=None, minimum=None, maximum=None)
    return dict(count=len(speeds), median=float(np.median(speeds)),
                minimum=min(speeds), maximum=max(speeds))


def summary(rallies):
    """Tally rally outcomes, goal difference and puck speeds."""
    counts = Counter(row['outcome'] for row in rallies)
    return dict(rallies=len(rallies), outcomes=dict(counts),
                goal_difference=counts['scored'] - counts['conceded'],
                concession_rate=counts['conceded'] / len(rallies),
                launch_speed=speed_summary(row['launch_speed'] for row in rallies),
                arrival_speed_before_defender_touch=speed_summary(
                    row['arrival_speed_before_defender_touch'] for row in rallies))


def main():
    """Recalibrate every cell in parallel, then save the catalog and comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--manifest', type=Path, required=True, help='original scripted campaign manifest')
    parser.add_argument('--output', type=Path, required=True, help='new output directory')
    parser.add_argument('--per-side', type=int, default=6, help='matched openings per end and shot type')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=471000)
    args = parser.parse_args()
    # Counts must be positive.
    if min(args.per_side, args.workers) < 1:
        parser.error('--per-side and --workers must be positive')
    original = read(args.manifest)['catalogs']['held_out']
    args.output.mkdir(parents=True, exist_ok=False)
    tasks = [(args.checkpoint.resolve(), phase, shot, original[phase][shot], args.per_side, args.seed + index)
             for index, (phase, shot) in enumerate(CELLS)]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        cells = []
        # Collect cells as workers finish.
        for cell in executor.map(compare_cell, tasks):
            cells.append(cell)
            print(f"Difficulty {cell['phase'] + 1}, {cell['shot']}: calibrated and compared", flush=True)
    catalogs = {mode: [{cell['shot']: cell['catalog'][mode] for cell in cells if cell['phase'] == phase}
                       for phase in range(4)] for mode in ('gantry', 'human')}
    settings = dict(seed=args.seed, per_side=args.per_side,
                    checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=checksum(args.checkpoint),
                    source_manifest_sha256=checksum(args.manifest),
                    reaction_seconds=REACTION_SECONDS, windup_hold_seconds=WINDUP_HOLD_SECONDS,
                    opening_aim_error_metres=AIM_ERROR_METRES, hand_drag=HAND_DRAG)
    write(args.output / 'manifest.json',
          dict(settings=settings, catalogs={'held_out': catalogs['gantry']}, human_catalog=catalogs['human']))
    comparisons = {}
    # Summarize each opponent overall and per shot.
    for mode in ('gantry', 'human'):
        comparisons[mode] = summary([row for cell in cells for row in cell['live'][mode]])
        comparisons[mode]['by_shot'] = {
            shot: summary([row for cell in cells if cell['shot'] == shot for row in cell['live'][mode]])
            for shot in SHOTS
        }
    # Add per-cell summaries and calibrated speed ranges.
    for cell in cells:
        cell['summary'] = {mode: summary(rallies) for mode, rallies in cell['live'].items()}
        cell['calibrated_speeds'] = {
            mode: {field: speed_summary(row[field] for rows in catalog.values() for row in rows)
                   for field in ('launch_speed', 'arrival_speed')}
            for mode, catalog in cell.pop('catalog').items()
        }
    write(args.output / 'comparison.json', dict(settings=settings, comparison=comparisons, cells=cells))


# Run as a script.
if __name__ == '__main__':
    main()

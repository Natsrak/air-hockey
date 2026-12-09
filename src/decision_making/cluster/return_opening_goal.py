# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Matched transfer experiment for scoring before the first refire."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np

from .experiments import REPO, checksum, code_fingerprint, digest, initialization, read, source_config, write
from .policy_diagnostics import reserved_ranges
from .pool import schedule
from .return_refire_campaign import DRILLS, _config_for, verify_refire
from .return_refire_focus import ARMS, STRATA, freeze_suites, matched_metrics, replay, validate_training
from .return_shot_diagnostic import XML_SHA256
from .return_near_miss_diagnostic import PARENT as DIAGNOSTIC_PARENT
from decision_making.rl.train_ppo import _resolve_config, make_env


WORKFLOW = 'return-opening-goal'
NEAR_MISS_WORKFLOW = 'return-opening-near-miss'
OPENING_ONLY_WORKFLOW = 'return-opening-only'
PARENT_SHA256 = 'cc2a6a86fbbc7f595404cfb57810944110704a0fc88cff6524b4c349e1118144'
SEEDS = (20261311, 20261312, 20261313)
DEV_START, TRANSFER_START = 94400000, 94410000
SMOKE_DEV, SMOKE_TRANSFER = 94500000, 94510000
TEST_STARTS = dict(validation=dict(nominal=94420000, targeted=94430000),
                   test=dict(nominal=94460000, targeted=94470000),
                   pilot=dict(nominal=94520000, targeted=94530000))
BONUS = 5.
REJECTION_MARGIN = .10
RATE_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Design:
    """Training seeds, seed-block offset and treatment setting for one experiment variant."""
    seeds: tuple[int, int, int]
    offset: int
    treatment_field: str
    treatment_value: float | bool
    report_name: str


DESIGNS = {
    WORKFLOW: Design(SEEDS, 0, 'opening_goal_bonus', BONUS, 'paired-opening-goal'),
    NEAR_MISS_WORKFLOW: Design((20261321, 20261322, 20261323), 300_000,
                              'opening_near_miss_bonus', 1., 'paired-opening-near-miss'),
    OPENING_ONLY_WORKFLOW: Design((20261341, 20261342, 20261343), 500_000,
                                 'stop_at_first_refire', True, 'paired-opening-only'),
}


def audited_blocks(workflow=WORKFLOW):
    """Seed ranges this variant reserves: its training seeds plus its offset evaluation blocks."""
    design = DESIGNS[workflow]
    return [(seed, seed+1) for seed in design.seeds] + [
        (start+design.offset, stop+design.offset)
        for start,stop in ((94400000, 94500000), (94500000, 94560000))]


def check_ranges(ranges, workflow=WORKFLOW):
    """Refuse if any reserved block overlaps an archived seed range."""
    blocks = audited_blocks(workflow)
    # Any overlap would reuse seeds from an earlier campaign
    if any(lo < stop and start < hi for lo, hi in ranges for start, stop in blocks):
        raise ValueError('Opening-goal seed reservation overlaps an archived range')


def audit(cache, workflow=WORKFLOW):
    """Check the reserved blocks against archived campaign files in the dashboard cache."""
    bundle = read(cache)
    ranges = [span for path, value in bundle['files'].items()
              if Path(path).name in ('campaign.json', 'tasks.json', 'evaluation_context.json')
              for span in reserved_ranges(json.loads(value))]
    check_ranges(ranges, workflow)
    return dict(blocks=audited_blocks(workflow), archived_ranges=len(ranges), snapshot=bundle['collected_at'])


def verified_diagnostic(path):
    """Require the near-miss diagnostic to have passed its 20% gate; return its fingerprint."""
    report = read(path)
    parent = report['groups'][f'{DIAGNOSTIC_PARENT}/refire']['overall']
    count = parent['outcomes']['near_miss']
    # Re-check the gate from the raw counts, not just the stored flag
    if (not report['qualifies_for_training'] or report['minimum_near_miss_fraction'] != .20
            or parent['episodes'] != 300 or not parent['unconverted']
            or count / parent['unconverted'] < .20):
        raise ValueError('Near-miss diagnostic did not meet the training gate')
    return dict(path=str(path.resolve()), sha256=checksum(path), opening_sha256=report['opening_sha256'],
                near_misses=count, unconverted=parent['unconverted'])


def resolve(campaign):
    """Validate physics, parent, recipe and frozen suites before any training starts."""
    init = campaign['initialization']
    # The near-miss variant also needs its diagnostic evidence unchanged
    if campaign['workflow']['type'] == NEAR_MISS_WORKFLOW:
        evidence = campaign['diagnostic']
        if verified_diagnostic(Path(evidence['path'])) != evidence:  # report edited since configuration
            raise ValueError('Frozen diagnostic evidence changed')
    # Require corrected physics, the frozen control parent and its inherited config
    if checksum(REPO/'decision_making/physics/air_hockey.xml') != XML_SHA256:
        raise ValueError('Expected corrected refire physics')
    if init['source_sha256'] != PARENT_SHA256 or init['reset_exploration']:
        raise ValueError('Expected the frozen control actor and copied exploration state')
    parent = _resolve_config(source_config(init), checkpoint=True)
    if _config_for(parent, 'standard') != campaign['config']:
        raise ValueError('Campaign config must inherit the frozen control recipe')
    kw = parent['environment_kwargs']
    # The parent trained on the original mix with refires and no shaping
    if (kw['shot_mixture'] != {'direct': .4, 'left_bank': .3, 'right_bank': .3}
            or any(kw.get(key) for key in ('opening_focus', 'opening_goal_bonus', 'opening_near_miss_bonus',
                                           'near_miss_bonus', 'aim_bonus', 'stop_at_first_refire'))
            or not kw.get('refire')):
        raise ValueError('Unexpected frozen control training recipe')
    smoke = campaign['workflow']['smoke_only']
    stages = {'pilot': 10} if smoke else {'validation': 300, 'test': 600}
    # Suites must exist exactly for the planned evaluation stages
    if campaign['suites'].keys() != stages.keys():
        raise ValueError('Unexpected evaluation stages')
    # Check each stage's nominal 40/30/30 shot mix and equal targeted strata
    for stage, count in stages.items():
        suites = campaign['suites'][stage]
        expected_nominal = dict(direct=count*4//10, left_bank=count*3//10, right_bank=count*3//10)
        if (Counter(r['shot_type'] for r in suites['nominal']) != expected_nominal  # wrong suite composition
                or Counter(r['stratum'] for r in suites['targeted']) != dict.fromkeys(STRATA, 2 if smoke else count//3)):
            raise ValueError(f'Unexpected frozen suite counts for {stage}')
    # Suites must match their recorded digests and never repeat a seed
    if campaign['suite_sha256'] != {stage: {name: digest(rows) for name, rows in suites.items()}
                                    for stage, suites in campaign['suites'].items()}:
        raise ValueError('Frozen suite digest mismatch')
    seeds = [r['seed'] for suites in campaign['suites'].values() for rows in suites.values() for r in rows]
    if len(set(seeds)) != len(seeds):
        raise ValueError('Repeated frozen evaluation seed')
    campaign['code_fingerprint'] = code_fingerprint()
    return campaign


def build_tasks(campaign, root, stage):
    """Matched control/targeted fine-tunes, or evaluations of every actor on every suite and drill."""
    smoke = campaign['workflow']['smoke_only']
    workflow = campaign['workflow']['type']
    design = DESIGNS[workflow]
    common = campaign['config']
    dev = dict(evaluation_seed_start=(SMOKE_DEV if smoke else DEV_START)+design.offset,
               evaluation_episodes=10 if smoke else 100)
    # Training stage: pilot for smoke, return-confirm for production
    if stage == ('pilot' if smoke else 'return-confirm'):
        tasks = []
        # One run per seed and arm, both from the frozen control
        for seed, arm in product(design.seeds[:1] if smoke else design.seeds, ARMS):
            config = dict(_config_for(common, 'refire'), seed=seed)
            config['training'].update(dev, total_steps=16 if smoke else 1_000_000)
            config['early_stopping']['enabled'] = False
            # Opening-only runs halve the learning rate and log training episodes
            if workflow == OPENING_ONLY_WORKFLOW:
                config['ppo']['learning_rate'] *= .5
                config['training']['diagnostics'] = True
            # Only the targeted arm gets the variant's treatment
            if arm == 'targeted':
                config['environment_kwargs'][design.treatment_field] = design.treatment_value
            evaluation = _config_for(common, 'refire')
            evaluation['training'].update(dev)
            tasks.append(dict(kind='train', config=config, evaluation_config=evaluation, seed=seed, condition=arm,
                initialization=dict(campaign['initialization'], critic_seed=seed,
                                    diagnostic_seed_start=(SMOKE_TRANSFER if smoke else TRANSFER_START)+design.offset),
                verify_opening_goal=smoke))
        return tasks
    # Only production validation and test evaluate
    if smoke or stage not in ('validation', 'test'):
        raise ValueError(f'Unsupported opening-goal stage {stage}')
    from .campaign import stage_result
    candidates = stage_result(root, 'return-confirm')['candidates']
    selection = checksum(root/'validation/collected.json') if stage == 'test' else None
    actors = [{k: c[k] for k in ('id', 'condition', 'seed', 'checkpoint', 'checkpoint_sha256')}
              for c in candidates]
    init = campaign['initialization']
    actors.append(dict(id='frozen-control-20261232', condition='frozen', seed=None,
                       checkpoint=init['source'], checkpoint_sha256=init['source_sha256']))
    return [dict(kind='refire-focus-evaluation', actor=actor, config=_config_for(common, drill), drill=drill,
                 suite=name, suite_sha256=campaign['suite_sha256'][stage][name], openings=openings,
                 validation_sha256=selection)
            for (name, openings), drill, actor in product(campaign['suites'][stage].items(), DRILLS, actors)]


def verify_reward(config):
    """Exercise real goal crossings and the command accounting in both arms."""
    bonus = config['environment_kwargs'].get('opening_goal_bonus', 0.)
    # Refires only happen when the episode does not stop at the first one
    if not config['environment_kwargs'].get('stop_at_first_refire'):
        verify_refire(config)
    outcomes = {}
    with closing(make_env(config)) as env:
        table = env.physics.model.geom('table')
        x, y = table.pos[:2]
        half = table.size[1]
        radius = env.physics.model.geom('puck_geom').size[0]
        # Spawn the puck at each scripted outcome and check reward and accounting
        for name, spawn_x, spawn_y, vy, relaunches, reward, terminal, outcome in (
            ('opening_goal', x, y+half+radius-.001, 1., 0, 10.+bonus, True, 'goal_scored'),
            ('later_goal', x, y+half+radius-.001, 1., 1, 10., True, 'goal_scored'),
            ('concession', x, y-half-radius+.001, -1., 0, -10., True, 'goal_conceded'),
            ('wall', .16, y+half-.035, 1., 0, 0., True, 'opponent_back_wall'),
        ):
            env.reset(seed=config['seed'])
            env.refire_count = relaunches
            env._spawn_puck((spawn_x, spawn_y), (0., vy))
            hold = 2*(env._center()-env.bounds[:, 0])/np.diff(env.bounds)[:, 0]-1
            _, actual, done, truncated, info = env.step(hold)
            # One accepted hold command and the scripted reward and outcome
            if (actual, done, truncated, info['outcome'], info['command_count'], info['rejected_commands']) != (
                    reward, terminal, False, outcome, 1, 0):
                raise ValueError(f'Unexpected {name} reward or command accounting: {actual}, {info}')
            outcomes[name] = actual
        env.reset(seed=config['seed'])
        # Force a planner rejection so this check is independent of motion limits.
        env.xy_motion.command = lambda target: False
        _, reward, done, truncated, info = env.step(hold)
        expected = -config['environment_kwargs']['rejection_penalty_per_second'] * info['state']['time']
        # A rejected command must cost exactly the per-second penalty
        if (done or truncated or info['command_count'] != 1 or info['rejected_commands'] != 1
                or not np.isclose(reward, expected, rtol=0, atol=1e-12)):
            raise ValueError('Command rejection reward changed')
        outcomes['forced_rejection'] = reward
    return outcomes


def verify_near_miss(config):
    """Check the near-miss bonus pays only for an opening return landing near the goal."""
    bonus = config['environment_kwargs'].get('opening_near_miss_bonus', 0.)
    outcomes = {}
    with closing(make_env(config)) as env:
        table = env.physics.model.geom('table')
        wall = table.pos[1]+table.size[1]
        radius = env.physics.model.geom('puck_geom').size[0]
        left, _ = env.physics.goal_puck_center_bounds('rail_end_pos')
        hold = 2*(env._center()-env.bounds[:, 0])/np.diff(env.bounds)[:, 0]-1
        # Hit the end wall at scripted distances from the goal and check the payout
        for name, distance, relaunches, returned, expected in (
            ('opening_near_miss', .05, 0, True, bonus/2),
            ('opening_wide_miss', .11, 0, True, 0.),
            ('later_near_miss', .05, 1, True, 0.),
            ('wall_without_return', .05, 0, False, 0.),
        ):
            env.reset(seed=config['seed'])
            env.contacted = env.rally_contacted = env.refire_armed = True
            env.returned = returned
            env.refire_count = relaunches
            env._spawn_puck((left-distance, wall-radius-.001), (0., 1.))
            _, actual, done, truncated, info = env.step(hold)
            # The wall hit must relaunch and pay exactly the expected bonus
            if (done or truncated or info['refire_count'] != relaunches+1 or info['rejected_commands']
                    or not np.isclose(actual, expected, rtol=0, atol=1e-12)):
                raise ValueError(f'Unexpected {name} reward or relaunch: {actual}, {info}')
            outcomes[name] = actual
    return outcomes


def verify_smoke(campaign, task, result):
    """Smoke evidence: reward checks plus a replay of every pilot suite with the trained actor."""
    rewards = verify_reward(task['config'])
    # Variant-specific reward checks
    if campaign['workflow']['type'] == NEAR_MISS_WORKFLOW:
        rewards.update(verify_near_miss(task['config']))
    actor = {k: result[k] for k in ('checkpoint', 'checkpoint_sha256')}
    replayed = {f'{name}/{drill}': len(replay(_config_for(campaign['config'], drill), actor, openings))
                for (name, openings), drill in product(campaign['suites']['pilot'].items(), DRILLS)}
    evidence = dict(rewards=rewards, replayed=replayed)
    # Opening-only runs also check the episode stops at the first refire
    if campaign['workflow']['type'] == OPENING_ONLY_WORKFLOW:
        evidence['boundary'] = verify_opening_boundary(task['config'])
    return evidence


def verify_opening_boundary(config):
    """Force a would-be relaunch, including at the exact time limit."""
    stopped = config['environment_kwargs'].get('stop_at_first_refire', False)
    outcomes = {}
    with closing(make_env(config)) as env:
        table = env.physics.model.geom('table')
        wall = table.pos[1]+table.size[1]
        radius = env.physics.model.geom('puck_geom').size[0]
        hold = 2*(env._center()-env.bounds[:, 0])/np.diff(env.bounds)[:, 0]-1
        # Trigger a relaunch mid-episode, then again on the final step
        for at_limit in (False, True):
            env.reset(seed=config['seed'])
            env.contacted = env.rally_contacted = env.refire_armed = env.returned = True
            env._spawn_puck((.16, wall-radius+.0005), (0., 1.))
            # Put the clock one step before the time limit
            if at_limit:
                env.physics.data.time = env.episode_seconds-env.dt
            _, reward, terminated, truncated, info = env.step(hold)
            outcome = 'timeout' if at_limit else 'opening_rally_ended' if stopped else None
            expected = (stopped and not at_limit, at_limit, outcome, int(not stopped and not at_limit), 0., 1, 0)
            observed = (terminated, truncated, info['outcome'], info['refire_count'], reward,
                        info['command_count'], info['rejected_commands'])
            # Termination, outcome and relaunch count must match the stop setting
            if observed != expected:
                raise ValueError(f'Unexpected opening boundary {observed} instead of {expected}')
            outcomes['time_limit' if at_limit else 'first_wall'] = dict(
                terminated=terminated, truncated=truncated, outcome=outcome, relaunches=info['refire_count'])
    return outcomes


def rejection_pass(cells, seed=None):
    """True if targeted rejection stays within 0.10 points of the frozen control in every cell."""
    # Check every suite/drill cell, for all seeds or one
    for cell in cells:
        rates = [p['targeted']['rejection_pct'] for p in cell['pairs'].values()] if seed is None else [
            cell['pairs'][str(seed)]['targeted']['rejection_pct']]
        # Any cell over the margin fails
        if mean(rates) > cell['frozen']['rejection_pct'] + REJECTION_MARGIN + RATE_TOLERANCE:
            return False
    return True


def overall_cells(comparisons):
    """Overall cells in order: nominal refire, nominal standard, targeted refire, targeted standard."""
    return [comparisons[f'{suite}/{drill}/overall'] for suite, drill in product(('nominal', 'targeted'), DRILLS)]


def select(comparisons, seeds=SEEDS):
    """Pick the targeted seed with most nominal opening goals among those passing the rejection guard."""
    refire, standard, *_ = overall_cells(comparisons)
    eligible = [seed for seed in seeds if rejection_pass(overall_cells(comparisons), seed)]
    def rank(seed):
        """Sort key: opening goals, then conversion, then standard-drill rejection."""
        current = refire['pairs'][str(seed)]['targeted']
        conversion = current['conversion_pct']
        return (-current['opening_goals_per_100'], -(conversion if conversion is not None else -1.),
                standard['pairs'][str(seed)]['targeted']['rejection_pct'], seed)
    return min(eligible, key=rank, default=None)


def gates(comparisons, selected_seed):
    """Practical-win gates: opening-goal gains vs control and frozen, rejection and standard-drill guardrails."""
    refire, standard, *_ = overall_cells(comparisons)
    key = 'opening_goals_per_100'
    improvement = mean(p['targeted'][key] for p in refire['pairs'].values()) - refire['frozen'][key]
    return dict(opening_goals_vs_control=refire['mean_change'][key] >= 1 - RATE_TOLERANCE,
                opening_goals_vs_frozen=improvement >= 1 - RATE_TOLERANCE,
                matched_seeds=sum(p['change'][key] > 0 for p in refire['pairs'].values()) >= 2,
                treatment_rejection=rejection_pass(overall_cells(comparisons)),
                selected_rejection=selected_seed is not None and rejection_pass(overall_cells(comparisons), selected_seed),
                standard_net=standard['mean_change']['net_per_100'] >= -2 - RATE_TOLERANCE)


def export_selected(root, actor, report_name='paired-opening-goal'):
    """Export the winning checkpoint to a hardware .npz in testable_ready, verifying provenance."""
    from decision_making.hardware.export_policy import export
    path = Path(actor['checkpoint'])
    # Checkpoint must be the one that was evaluated
    if checksum(path) != actor['checkpoint_sha256']:
        raise ValueError('Selected checkpoint checksum mismatch')
    folder = REPO/'decision_making/hardware/testable_ready'/root.name
    folder.parent.mkdir(parents=True, exist_ok=True)
    stem = report_name.removeprefix('paired-').replace('-', '_')
    name = f'{stem}_seed{actor["seed"]}.npz'
    with TemporaryDirectory(dir=folder.parent) as work:
        artifact = Path(work)/name
        result = export(path, artifact)
        # Export must come from this checkpoint and the return_2d v4 interface
        if result['source_sha256'] != actor['checkpoint_sha256'] or result['interface'] != 'return_2d_v4':
            raise ValueError('Unexpected export provenance')
        sha = checksum(artifact)
        folder.mkdir(exist_ok=True)
        destination = folder/name
        # Keep an identical earlier export; otherwise move the new one into place
        if destination.exists():
            if checksum(destination) != sha:  # a different file already exported
                raise ValueError('Existing export differs from regenerated checkpoint export')
        else:
            artifact.rename(destination)
    return dict(path=str(destination), sha256=sha, observations_checked=result['observations_checked'],
                maximum_action_error=result['maximum_action_error'])


def report_text(result):
    """Markdown report: overall table per suite, drill and actor, plus training openings if logged."""
    title = result.get('title', 'Opening-goal fine-tuning')
    lines = [f'# {title}', '', f'Practical win **{result["practical_win"]}**.', '',
             'Conversion, return rate and rejection are percentages. Goals and concessions are per 100 episodes.',
             'Training arms are equally weighted across the three matched seeds.', '',
             '| Suite and drill | Actor | Opening goals | Conversion | Return rate | Net goals | Conceded | Rejection |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    # One row per overall cell and actor; shot-group cells stay in the JSON
    for name, cell in result['comparisons'].items():
        if not name.endswith('/overall'):  # skip shot-group cells
            continue
        for arm in ('frozen', *ARMS):  # frozen control, then each trained arm
            values = [cell['frozen']] if arm == 'frozen' else [pair[arm] for pair in cell['pairs'].values()]
            fields = ['undefined' if any(row[k] is None for row in values) else f'{mean(row[k] for row in values):.2f}'
                      for k in ('opening_goals_per_100', 'conversion_pct', 'return_pct',
                                'net_per_100', 'conceded_per_100', 'rejection_pct')]
            lines.append('| '+' | '.join([name.removesuffix('/overall'), arm, *fields])+' |')
    lines.extend(['', 'See the JSON report for matched seeds, shot groups, and the individual guardrails.', ''])
    # Opening-only reports add how many openings each run trained on
    if 'training_openings' in result:
        lines.extend(['## Opening opportunities during training', '',
                      '| Training seed | Arm | Openings per million transitions | Completed episodes |',
                      '|---|---|---:|---:|'])
        for row in result['training_openings']:  # one row per training run
            lines.append(f'| {row["seed"]} | {row["condition"]} | {row["openings_per_million"]:.1f} | '
                         f'{row["completed_episodes"]} |')
        lines.append('')
    return '\n'.join(lines)


def training_openings(candidate):
    """Count episodes (openings) a run trained on, from its training episode log."""
    path = Path(candidate['run_directory'])/'training_episodes.jsonl'
    completed = transitions = 0
    # Sum completed episodes and their lengths from the log
    if path.is_file():
        with path.open() as stream:
            for line in stream:  # one rollout per line
                for episode in json.loads(line)['episodes']:
                    completed += 1
                    transitions += episode['length']
    budget = candidate['newly_trained_steps']
    # The log must fit the step budget, and a full run must finish an episode
    if transitions > budget or (budget == 1_000_000 and not completed):
        raise ValueError('Training episode logs do not agree with the transition budget')
    # A reset after the final step counts only if the actor stepped in that episode.
    started = completed + int(transitions < budget)
    return dict(seed=candidate['seed'], condition=candidate['condition'], completed_episodes=completed,
                openings=started, transitions=budget, openings_per_million=1_000_000*started/budget)


def collect(campaign, root, stage, tasks, outputs):
    """Summarize training, select a seed at validation, or gate and export the winner at test."""
    workflow = campaign['workflow']['type']
    # Training stages: validate the runs and attach variant extras
    if stage in ('pilot', 'return-confirm'):
        result = dict(candidates=validate_training(campaign, tasks, outputs, parent_sha256=PARENT_SHA256))
        if workflow == OPENING_ONLY_WORKFLOW:  # count training openings
            result['training_openings'] = [training_openings(c) for c in result['candidates']]
        if stage == 'pilot':  # keep smoke evidence
            result['smoke'] = [output['smoke'] for output in outputs]
        return result
    design = DESIGNS[workflow]
    comparisons = matched_metrics(tasks, outputs, design.seeds)
    result = dict(comparisons=comparisons, suite_sha256=campaign['suite_sha256'][stage],
                  evaluation_artifacts=outputs)
    # Near-miss variant: carry the diagnostic evidence
    if 'diagnostic' in campaign:
        result['diagnostic'] = campaign['diagnostic']
        result['title'] = 'Opening near-miss fine-tuning'
    # Opening-only variant: carry the training-opening counts
    if workflow == OPENING_ONLY_WORKFLOW:
        result['title'] = 'Opening-only training comparison'
        result['training_openings'] = read(root/'return-confirm/collected.json')['training_openings']
    # Validation only selects a seed
    if stage == 'validation':
        result['selected_seed'] = select(comparisons, design.seeds)
        return result
    validation = root/'validation/collected.json'
    frozen_hash = checksum(validation)
    # Test tasks must have been built from this exact validation result
    if any(task['validation_sha256'] != frozen_hash for task in tasks):
        raise ValueError('Validation selection changed after test preparation')
    selected = read(validation)['selected_seed']
    checks = gates(comparisons, selected)
    result.update(selected_seed=selected, validation_sha256=frozen_hash, gates=checks,
                  practical_win=all(checks.values()), export=None)
    # Export the selected targeted actor only on a practical win
    if result['practical_win']:
        actor = next(task['actor'] for task in tasks
                     if task['actor']['condition'] == 'targeted' and task['actor']['seed'] == selected)
        result['export'] = export_selected(root, actor, design.report_name)
    write(root/f'{design.report_name}.json', result)
    (root/f'{design.report_name}.md').write_text(report_text(result))
    return result


def main():
    """Audit seeds, or write the campaign JSON for the chosen variant with frozen suites."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument('--near-miss', action='store_true')
    variants.add_argument('--opening-only', action='store_true')
    parser.add_argument('--diagnostic-report', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    workflow = OPENING_ONLY_WORKFLOW if args.opening_only else NEAR_MISS_WORKFLOW if args.near_miss else WORKFLOW
    design = DESIGNS[workflow]
    # Audit mode only writes the seed audit
    if args.audit_only:
        write(args.output, audit(args.audit, workflow))
        return
    # Campaign generation needs a checkpoint, and near-miss also its diagnostic
    if not args.checkpoint:
        parser.error('--checkpoint is required for campaign generation')
    if args.near_miss and not args.diagnostic_report:
        parser.error('--near-miss requires --diagnostic-report')
    seed_audit = read(args.audit)
    # The audit must cover this variant's reserved blocks
    if not seed_audit['archived_ranges'] or seed_audit['blocks'] != [list(b) for b in audited_blocks(workflow)]:
        raise ValueError('Missing seed audit for this reservation')
    init = initialization(args.checkpoint)
    # Only the frozen control checkpoint may be the parent
    if init['source_sha256'] != PARENT_SHA256:
        raise ValueError('Unexpected parent checkpoint')
    config = _config_for(_resolve_config(source_config(init), checkpoint=True), 'standard')
    sizes = {'pilot': (10, 2)} if args.smoke else {'validation': (300, 100), 'test': (600, 200)}
    evidence = dict(diagnostic=verified_diagnostic(args.diagnostic_report)) if args.near_miss else {}
    suites = {stage: freeze_suites(config, args.smoke,
                                  starts={k:v+design.offset for k,v in TEST_STARTS[stage].items()}, nominal_count=size,
                                  per_stratum=count) for stage, (size, count) in sizes.items()}
    write(args.output, resolve(dict(workflow=dict(type=workflow,
        stages=['pilot'] if args.smoke else ['return-confirm', 'validation', 'test'], smoke_only=args.smoke),
        initialization=init, config=config, suites=suites, seed_audit=seed_audit,
        suite_sha256={stage:{key:digest(rows) for key,rows in group.items()} for stage,group in suites.items()},
        development_schedule=schedule(dict(seed_start=(SMOKE_DEV if args.smoke else DEV_START)+design.offset,
                                           episodes=10 if args.smoke else 100), config),
        slurm=dict(partition='compsci', cpus=8, mem_gb=8, time='1-00:00:00', concurrency=0), device='cpu', **evidence)))


# Run as a script
if __name__ == '__main__':
    main()

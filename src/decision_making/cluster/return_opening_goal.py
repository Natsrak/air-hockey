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
    design = DESIGNS[workflow]
    return [(seed, seed+1) for seed in design.seeds] + [
        (start+design.offset, stop+design.offset)
        for start,stop in ((94400000, 94500000), (94500000, 94560000))]


def check_ranges(ranges, workflow=WORKFLOW):
    blocks = audited_blocks(workflow)
    if any(lo < stop and start < hi for lo, hi in ranges for start, stop in blocks):
        raise ValueError('Opening-goal seed reservation overlaps an archived range')


def audit(cache, workflow=WORKFLOW):
    bundle = read(cache)
    ranges = [span for path, value in bundle['files'].items()
              if Path(path).name in ('campaign.json', 'tasks.json', 'evaluation_context.json')
              for span in reserved_ranges(json.loads(value))]
    check_ranges(ranges, workflow)
    return dict(blocks=audited_blocks(workflow), archived_ranges=len(ranges), snapshot=bundle['collected_at'])


def verified_diagnostic(path):
    report = read(path)
    parent = report['groups'][f'{DIAGNOSTIC_PARENT}/refire']['overall']
    count = parent['outcomes']['near_miss']
    if (not report['qualifies_for_training'] or report['minimum_near_miss_fraction'] != .20
            or parent['episodes'] != 300 or not parent['unconverted']
            or count / parent['unconverted'] < .20):
        raise ValueError('Near-miss diagnostic did not meet the training gate')
    return dict(path=str(path.resolve()), sha256=checksum(path), opening_sha256=report['opening_sha256'],
                near_misses=count, unconverted=parent['unconverted'])


def resolve(campaign):
    init = campaign['initialization']
    if campaign['workflow']['type'] == NEAR_MISS_WORKFLOW:
        evidence = campaign['diagnostic']
        if verified_diagnostic(Path(evidence['path'])) != evidence:
            raise ValueError('Frozen diagnostic evidence changed')
    if checksum(REPO/'decision_making/physics/air_hockey.xml') != XML_SHA256:
        raise ValueError('Expected corrected refire physics')
    if init['source_sha256'] != PARENT_SHA256 or init['reset_exploration']:
        raise ValueError('Expected the frozen control actor and copied exploration state')
    parent = _resolve_config(source_config(init), checkpoint=True)
    if _config_for(parent, 'standard') != campaign['config']:
        raise ValueError('Campaign config must inherit the frozen control recipe')
    kw = parent['environment_kwargs']
    if (kw['shot_mixture'] != {'direct': .4, 'left_bank': .3, 'right_bank': .3}
            or any(kw.get(key) for key in ('opening_focus', 'opening_goal_bonus', 'opening_near_miss_bonus',
                                           'near_miss_bonus', 'aim_bonus', 'stop_at_first_refire'))
            or not kw.get('refire')):
        raise ValueError('Unexpected frozen control training recipe')
    smoke = campaign['workflow']['smoke_only']
    stages = {'pilot': 10} if smoke else {'validation': 300, 'test': 600}
    if campaign['suites'].keys() != stages.keys():
        raise ValueError('Unexpected evaluation stages')
    for stage, count in stages.items():
        suites = campaign['suites'][stage]
        expected_nominal = dict(direct=count*4//10, left_bank=count*3//10, right_bank=count*3//10)
        if (Counter(r['shot_type'] for r in suites['nominal']) != expected_nominal
                or Counter(r['stratum'] for r in suites['targeted']) != dict.fromkeys(STRATA, 2 if smoke else count//3)):
            raise ValueError(f'Unexpected frozen suite counts for {stage}')
    if campaign['suite_sha256'] != {stage: {name: digest(rows) for name, rows in suites.items()}
                                    for stage, suites in campaign['suites'].items()}:
        raise ValueError('Frozen suite digest mismatch')
    seeds = [r['seed'] for suites in campaign['suites'].values() for rows in suites.values() for r in rows]
    if len(set(seeds)) != len(seeds):
        raise ValueError('Repeated frozen evaluation seed')
    campaign['code_fingerprint'] = code_fingerprint()
    return campaign


def build_tasks(campaign, root, stage):
    smoke = campaign['workflow']['smoke_only']
    workflow = campaign['workflow']['type']
    design = DESIGNS[workflow]
    common = campaign['config']
    dev = dict(evaluation_seed_start=(SMOKE_DEV if smoke else DEV_START)+design.offset,
               evaluation_episodes=10 if smoke else 100)
    if stage == ('pilot' if smoke else 'return-confirm'):
        tasks = []
        for seed, arm in product(design.seeds[:1] if smoke else design.seeds, ARMS):
            config = dict(_config_for(common, 'refire'), seed=seed)
            config['training'].update(dev, total_steps=16 if smoke else 1_000_000)
            config['early_stopping']['enabled'] = False
            if workflow == OPENING_ONLY_WORKFLOW:
                config['ppo']['learning_rate'] *= .5
                config['training']['diagnostics'] = True
            if arm == 'targeted':
                config['environment_kwargs'][design.treatment_field] = design.treatment_value
            evaluation = _config_for(common, 'refire')
            evaluation['training'].update(dev)
            tasks.append(dict(kind='train', config=config, evaluation_config=evaluation, seed=seed, condition=arm,
                initialization=dict(campaign['initialization'], critic_seed=seed,
                                    diagnostic_seed_start=(SMOKE_TRANSFER if smoke else TRANSFER_START)+design.offset),
                verify_opening_goal=smoke))
        return tasks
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
    if not config['environment_kwargs'].get('stop_at_first_refire'):
        verify_refire(config)
    outcomes = {}
    with closing(make_env(config)) as env:
        table = env.physics.model.geom('table')
        x, y = table.pos[:2]
        half = table.size[1]
        radius = env.physics.model.geom('puck_geom').size[0]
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
            if (actual, done, truncated, info['outcome'], info['command_count'], info['rejected_commands']) != (
                    reward, terminal, False, outcome, 1, 0):
                raise ValueError(f'Unexpected {name} reward or command accounting: {actual}, {info}')
            outcomes[name] = actual
        env.reset(seed=config['seed'])
        # Force a planner rejection so this check is independent of motion limits.
        env.xy_motion.command = lambda target: False
        _, reward, done, truncated, info = env.step(hold)
        expected = -config['environment_kwargs']['rejection_penalty_per_second'] * info['state']['time']
        if (done or truncated or info['command_count'] != 1 or info['rejected_commands'] != 1
                or not np.isclose(reward, expected, rtol=0, atol=1e-12)):
            raise ValueError('Command rejection reward changed')
        outcomes['forced_rejection'] = reward
    return outcomes


def verify_near_miss(config):
    bonus = config['environment_kwargs'].get('opening_near_miss_bonus', 0.)
    outcomes = {}
    with closing(make_env(config)) as env:
        table = env.physics.model.geom('table')
        wall = table.pos[1]+table.size[1]
        radius = env.physics.model.geom('puck_geom').size[0]
        left, _ = env.physics.goal_puck_center_bounds('rail_end_pos')
        hold = 2*(env._center()-env.bounds[:, 0])/np.diff(env.bounds)[:, 0]-1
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
            if (done or truncated or info['refire_count'] != relaunches+1 or info['rejected_commands']
                    or not np.isclose(actual, expected, rtol=0, atol=1e-12)):
                raise ValueError(f'Unexpected {name} reward or relaunch: {actual}, {info}')
            outcomes[name] = actual
    return outcomes


def verify_smoke(campaign, task, result):
    rewards = verify_reward(task['config'])
    if campaign['workflow']['type'] == NEAR_MISS_WORKFLOW:
        rewards.update(verify_near_miss(task['config']))
    actor = {k: result[k] for k in ('checkpoint', 'checkpoint_sha256')}
    replayed = {f'{name}/{drill}': len(replay(_config_for(campaign['config'], drill), actor, openings))
                for (name, openings), drill in product(campaign['suites']['pilot'].items(), DRILLS)}
    evidence = dict(rewards=rewards, replayed=replayed)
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
        for at_limit in (False, True):
            env.reset(seed=config['seed'])
            env.contacted = env.rally_contacted = env.refire_armed = env.returned = True
            env._spawn_puck((.16, wall-radius+.0005), (0., 1.))
            if at_limit:
                env.physics.data.time = env.episode_seconds-env.dt
            _, reward, terminated, truncated, info = env.step(hold)
            outcome = 'timeout' if at_limit else 'opening_rally_ended' if stopped else None
            expected = (stopped and not at_limit, at_limit, outcome, int(not stopped and not at_limit), 0., 1, 0)
            observed = (terminated, truncated, info['outcome'], info['refire_count'], reward,
                        info['command_count'], info['rejected_commands'])
            if observed != expected:
                raise ValueError(f'Unexpected opening boundary {observed} instead of {expected}')
            outcomes['time_limit' if at_limit else 'first_wall'] = dict(
                terminated=terminated, truncated=truncated, outcome=outcome, relaunches=info['refire_count'])
    return outcomes


def rejection_pass(cells, seed=None):
    for cell in cells:
        rates = [p['targeted']['rejection_pct'] for p in cell['pairs'].values()] if seed is None else [
            cell['pairs'][str(seed)]['targeted']['rejection_pct']]
        if mean(rates) > cell['frozen']['rejection_pct'] + REJECTION_MARGIN + RATE_TOLERANCE:
            return False
    return True


def overall_cells(comparisons):
    return [comparisons[f'{suite}/{drill}/overall'] for suite, drill in product(('nominal', 'targeted'), DRILLS)]


def select(comparisons, seeds=SEEDS):
    refire, standard, *_ = overall_cells(comparisons)
    eligible = [seed for seed in seeds if rejection_pass(overall_cells(comparisons), seed)]
    def rank(seed):
        current = refire['pairs'][str(seed)]['targeted']
        conversion = current['conversion_pct']
        return (-current['opening_goals_per_100'], -(conversion if conversion is not None else -1.),
                standard['pairs'][str(seed)]['targeted']['rejection_pct'], seed)
    return min(eligible, key=rank, default=None)


def gates(comparisons, selected_seed):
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
    from decision_making.hardware.export_policy import export
    path = Path(actor['checkpoint'])
    if checksum(path) != actor['checkpoint_sha256']:
        raise ValueError('Selected checkpoint checksum mismatch')
    folder = REPO/'decision_making/hardware/testable_ready'/root.name
    folder.parent.mkdir(parents=True, exist_ok=True)
    stem = report_name.removeprefix('paired-').replace('-', '_')
    name = f'{stem}_seed{actor["seed"]}.npz'
    with TemporaryDirectory(dir=folder.parent) as work:
        artifact = Path(work)/name
        result = export(path, artifact)
        if result['source_sha256'] != actor['checkpoint_sha256'] or result['interface'] != 'return_2d_v4':
            raise ValueError('Unexpected export provenance')
        sha = checksum(artifact)
        folder.mkdir(exist_ok=True)
        destination = folder/name
        if destination.exists():
            if checksum(destination) != sha:
                raise ValueError('Existing export differs from regenerated checkpoint export')
        else:
            artifact.rename(destination)
    return dict(path=str(destination), sha256=sha, observations_checked=result['observations_checked'],
                maximum_action_error=result['maximum_action_error'])


def report_text(result):
    title = result.get('title', 'Opening-goal fine-tuning')
    lines = [f'# {title}', '', f'Practical win **{result["practical_win"]}**.', '',
             'Conversion, return rate and rejection are percentages. Goals and concessions are per 100 episodes.',
             'Training arms are equally weighted across the three matched seeds.', '',
             '| Suite and drill | Actor | Opening goals | Conversion | Return rate | Net goals | Conceded | Rejection |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for name, cell in result['comparisons'].items():
        if not name.endswith('/overall'):
            continue
        for arm in ('frozen', *ARMS):
            values = [cell['frozen']] if arm == 'frozen' else [pair[arm] for pair in cell['pairs'].values()]
            fields = ['undefined' if any(row[k] is None for row in values) else f'{mean(row[k] for row in values):.2f}'
                      for k in ('opening_goals_per_100', 'conversion_pct', 'return_pct',
                                'net_per_100', 'conceded_per_100', 'rejection_pct')]
            lines.append('| '+' | '.join([name.removesuffix('/overall'), arm, *fields])+' |')
    lines.extend(['', 'See the JSON report for matched seeds, shot groups, and the individual guardrails.', ''])
    if 'training_openings' in result:
        lines.extend(['## Opening opportunities during training', '',
                      '| Training seed | Arm | Openings per million transitions | Completed episodes |',
                      '|---|---|---:|---:|'])
        for row in result['training_openings']:
            lines.append(f'| {row["seed"]} | {row["condition"]} | {row["openings_per_million"]:.1f} | '
                         f'{row["completed_episodes"]} |')
        lines.append('')
    return '\n'.join(lines)


def training_openings(candidate):
    path = Path(candidate['run_directory'])/'training_episodes.jsonl'
    completed = transitions = 0
    if path.is_file():
        with path.open() as stream:
            for line in stream:
                for episode in json.loads(line)['episodes']:
                    completed += 1
                    transitions += episode['length']
    budget = candidate['newly_trained_steps']
    if transitions > budget or (budget == 1_000_000 and not completed):
        raise ValueError('Training episode logs do not agree with the transition budget')
    # A reset after the final step counts only if the actor stepped in that episode.
    started = completed + int(transitions < budget)
    return dict(seed=candidate['seed'], condition=candidate['condition'], completed_episodes=completed,
                openings=started, transitions=budget, openings_per_million=1_000_000*started/budget)


def collect(campaign, root, stage, tasks, outputs):
    workflow = campaign['workflow']['type']
    if stage in ('pilot', 'return-confirm'):
        result = dict(candidates=validate_training(campaign, tasks, outputs, parent_sha256=PARENT_SHA256))
        if workflow == OPENING_ONLY_WORKFLOW:
            result['training_openings'] = [training_openings(c) for c in result['candidates']]
        if stage == 'pilot':
            result['smoke'] = [output['smoke'] for output in outputs]
        return result
    design = DESIGNS[workflow]
    comparisons = matched_metrics(tasks, outputs, design.seeds)
    result = dict(comparisons=comparisons, suite_sha256=campaign['suite_sha256'][stage],
                  evaluation_artifacts=outputs)
    if 'diagnostic' in campaign:
        result['diagnostic'] = campaign['diagnostic']
        result['title'] = 'Opening near-miss fine-tuning'
    if workflow == OPENING_ONLY_WORKFLOW:
        result['title'] = 'Opening-only training comparison'
        result['training_openings'] = read(root/'return-confirm/collected.json')['training_openings']
    if stage == 'validation':
        result['selected_seed'] = select(comparisons, design.seeds)
        return result
    validation = root/'validation/collected.json'
    frozen_hash = checksum(validation)
    if any(task['validation_sha256'] != frozen_hash for task in tasks):
        raise ValueError('Validation selection changed after test preparation')
    selected = read(validation)['selected_seed']
    checks = gates(comparisons, selected)
    result.update(selected_seed=selected, validation_sha256=frozen_hash, gates=checks,
                  practical_win=all(checks.values()), export=None)
    if result['practical_win']:
        actor = next(task['actor'] for task in tasks
                     if task['actor']['condition'] == 'targeted' and task['actor']['seed'] == selected)
        result['export'] = export_selected(root, actor, design.report_name)
    write(root/f'{design.report_name}.json', result)
    (root/f'{design.report_name}.md').write_text(report_text(result))
    return result


def main():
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
    if args.audit_only:
        write(args.output, audit(args.audit, workflow))
        return
    if not args.checkpoint:
        parser.error('--checkpoint is required for campaign generation')
    if args.near_miss and not args.diagnostic_report:
        parser.error('--near-miss requires --diagnostic-report')
    seed_audit = read(args.audit)
    if not seed_audit['archived_ranges'] or seed_audit['blocks'] != [list(b) for b in audited_blocks(workflow)]:
        raise ValueError('Missing seed audit for this reservation')
    init = initialization(args.checkpoint)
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


if __name__ == '__main__':
    main()

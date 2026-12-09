# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Matched refire fine-tuning on weak opening shots for the corrected :27 actor."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from copy import deepcopy
from itertools import product
import json
import multiprocessing
import os
from pathlib import Path
from statistics import mean

from .experiments import REPO, checkpoint_state, checksum, code_fingerprint, digest, initialization, read, source_config, write
from .policy_diagnostics import reserved_ranges
from .pool import schedule
from .return_refire_campaign import DRILLS, _config_for, verify_refire
from .return_shot_diagnostic import XML_SHA256, initial_state, observe_opening
from decision_making.rl.evaluate import load_agent
from decision_making.rl.shot_sampler import slow_opening
from decision_making.rl.train_ppo import _resolve_config, make_env


WORKFLOW = 'return-refire-focus'
PARENT_SHA256 = '83482aeae732df39b0a8255781674ee0e4a35503ab06336f7eb71b1d3c4f0c92'
ARMS = ('control', 'targeted')
SEEDS = (20261231, 20261232, 20261233)
SMOKE_STARTS = dict(development=94200000, nominal=94210000, targeted=94220000, transfer=94250000)
STARTS = {name: start + 100_000 for name, start in SMOKE_STARTS.items()}
STRATA = ('slow_right_bank', 'faster_right_bank', 'slow_other')


def audit(cache):
    """Check this experiment's training seeds and suite blocks against archived campaign files."""
    cache = read(cache)
    ranges = []
    # Collect seed ranges from archived campaign, task and evaluation files
    for path, value in cache['files'].items():
        if Path(path).name in ('campaign.json', 'tasks.json', 'evaluation_context.json'):  # files with seed schedules
            ranges.extend(reserved_ranges(json.loads(value)))
    blocks = [(seed, seed + 1) for seed in SEEDS] + [
        (start, start + (30_000 if name == 'targeted' else 10_000))
        for starts in (SMOKE_STARTS, STARTS) for name, start in starts.items()]
    # Any overlap would reuse seeds from an earlier campaign
    if any(lo < end and start < hi for lo, hi in blocks for start, end in ranges):
        raise ValueError('Reserved experiment seeds overlap archived manifests')
    return dict(archived_ranges=len(ranges), checked_blocks=blocks, snapshot=cache['collected_at'])


def freeze_suites(config, smoke, *, starts=None, nominal_count=None, per_stratum=None):
    """Record a nominal opening suite and a targeted suite of weak-shot strata as fixed initial states."""
    # Fill unset sizes and seed starts with smoke or production defaults
    if starts is None:
        starts = SMOKE_STARTS if smoke else STARTS
    if nominal_count is None:
        nominal_count = 10 if smoke else 600
    if per_stratum is None:
        per_stratum = 2 if smoke else 200
    suites = {'nominal': [], 'targeted': []}
    with closing(make_env(config)) as env:
        def opening(seed, shot_type=None):
            """Reset on a seed and capture the opening's initial state and shot trace."""
            _, info = env.reset(seed=seed, options={'shot_type': shot_type} if shot_type else None)
            trace = info['shot']
            return dict(seed=seed, options=initial_state(info), shot_type=trace['shot_type'],
                        arrival_seconds=trace['arrival_seconds'])

        # Nominal suite follows the standard shot schedule
        for entry in schedule(dict(seed_start=starts['nominal'], episodes=nominal_count), config):
            suites['nominal'].append(opening(**entry))
        # Each stratum searches its own 10k-seed block for qualifying openings
        for i, stratum in enumerate(STRATA):
            start = starts['targeted'] + 10000*i
            selected = []
            for seed in range(start, start + 10000):  # scan seeds until the stratum is full
                row = opening(seed, 'right_bank' if i < 2 else None)
                is_right = row['shot_type'] == 'right_bank'
                is_slow = slow_opening(row)
                # Keep openings matching this stratum's (right bank, slow) pattern
                if (is_right, is_slow) == ((True, True), (True, False), (False, True))[i]:
                    selected.append(dict(row, stratum=stratum))
                    if len(selected) == per_stratum:  # stratum full
                        break
            # The block ran out before filling the stratum
            if len(selected) != per_stratum:
                raise ValueError(f'Insufficient qualifying openings for {stratum}')
            suites['targeted'].extend(selected)
    return suites


def resolve(campaign):
    """Validate physics, the :27 parent, its settings and the frozen suites before training."""
    # Require corrected physics and the frozen :27 parent with its own exploration state
    if checksum(REPO / 'decision_making/physics/air_hockey.xml') != XML_SHA256:
        raise ValueError('Expected corrected refire XML')
    init = campaign['initialization']
    if init['source_sha256'] != PARENT_SHA256 or init['reset_exploration']:
        raise ValueError('Expected the frozen :27 actor and copied exploration state')
    source = _resolve_config(source_config(init), checkpoint=True)
    common = _resolve_config(campaign['config'])
    refire = _config_for(common, 'refire')
    # Parent must have trained with the same refire env, PPO and network settings, on the original mix
    if (source['environment_kwargs'] != refire['environment_kwargs']
            or source['ppo'] != common['ppo'] or source['network'] != common['network']):
        raise ValueError('Archived evaluation settings and parent training settings differ')
    if common['environment_kwargs']['shot_mixture'] != {'direct': .4, 'left_bank': .3, 'right_bank': .3}:
        raise ValueError('Unexpected original opening distribution')
    suites = campaign['suites']
    smoke = campaign['workflow']['smoke_only']
    nominal_counts = {'direct': 4, 'left_bank': 3, 'right_bank': 3} if smoke else {
        'direct': 240, 'left_bank': 180, 'right_bank': 180}
    # Suite sizes and digests must match what was frozen
    if (Counter(row['shot_type'] for row in suites['nominal']) != nominal_counts
            or Counter(row['stratum'] for row in suites['targeted']) != dict.fromkeys(STRATA, 2 if smoke else 200)):
        raise ValueError('Unexpected frozen test suite counts')
    if campaign['suite_sha256'] != {name: digest(rows) for name, rows in suites.items()}:
        raise ValueError('Frozen opening suite digest mismatch')
    campaign['code_fingerprint'] = code_fingerprint()
    return campaign


def build_tasks(campaign, root, stage):
    """Matched control/targeted fine-tunes, or test evaluations of every actor, suite and drill."""
    smoke = campaign['workflow']['smoke_only']
    starts = SMOKE_STARTS if smoke else STARTS
    common = campaign['config']
    dev = dict(evaluation_seed_start=starts['development'], evaluation_episodes=10 if smoke else 100)
    # Training stage: pilot for smoke, return-confirm for production
    if stage == ('pilot' if smoke else 'return-confirm'):
        tasks = []
        # One run per seed and arm, both from the :27 parent
        for seed, arm in product(SEEDS[:1] if smoke else SEEDS, ARMS):
            config = dict(_config_for(common, 'refire'), seed=seed)
            config['training'].update(dev, total_steps=16 if smoke else 1_000_000)
            config['early_stopping']['enabled'] = False
            # The targeted arm oversamples weak openings
            if arm == 'targeted':
                config['environment_kwargs']['opening_focus'] = True
            evaluation = _config_for(common, 'refire')
            evaluation['training'].update(dev)
            tasks.append(dict(kind='train', config=config, evaluation_config=evaluation, seed=seed, condition=arm,
                              initialization=dict(campaign['initialization'], critic_seed=seed,
                                                  diagnostic_seed_start=starts['transfer']), verify_focus=smoke))
        return tasks
    # Only production has a test stage
    if stage != 'test' or smoke:
        raise ValueError(f'Unsupported focus stage {stage}')
    from .campaign import stage_result
    candidates = stage_result(root, 'return-confirm')['candidates']
    parent = campaign['initialization']
    actors = [dict(id=c['id'], condition=c['condition'], seed=c['seed'], checkpoint=c['checkpoint'],
                   checkpoint_sha256=c['checkpoint_sha256']) for c in candidates]
    actors.append(dict(id='return-confirm:27-frozen', condition='frozen', seed=None,
                       checkpoint=parent['source'], checkpoint_sha256=parent['source_sha256']))
    return [dict(kind='refire-focus-evaluation', actor=actor, config=_config_for(common, drill),
                 drill=drill, suite=name, suite_sha256=campaign['suite_sha256'][name], openings=openings)
            for (name, openings), drill, actor in product(campaign['suites'].items(), DRILLS, actors)]


def replay(config, actor, openings):
    """Play each frozen opening with one actor and record the opening outcome."""
    import torch
    torch.set_num_threads(1)
    path = Path(actor['checkpoint'])
    # Checkpoint must be the one recorded in the task
    if checksum(path) != actor['checkpoint_sha256']:
        raise ValueError('Actor checksum mismatch')
    agent, _ = load_agent(path)
    with closing(make_env(config)) as env:
        return [dict(seed=row['seed'], shot_type=row['shot_type'], stratum=row.get('stratum'),
                     **observe_opening(agent, env, row['seed'], row['options'])) for row in openings]


def verify_smoke(campaign, task, result):
    """Smoke evidence: a forced refire, opening-focus branches, and a replay of every suite."""
    config = task['config']
    verify_refire(config)
    counts = Counter()
    with closing(make_env(config)) as env:
        # Sample 32 resets and count which opening-focus branch produced each
        for seed in range(SMOKE_STARTS['transfer'], SMOKE_STARTS['transfer']+32):
            _, info = env.reset(seed=seed)
            shot = info['shot']
            branch = shot.get('opening_focus_branch', 'control')
            # A branch's opening must actually be the kind it promises
            if ((branch == 'right_bank' and shot['shot_type'] != branch)
                    or (branch == 'slow' and not slow_opening(shot))):
                raise ValueError('Smoke opening did not satisfy its branch')
            counts[branch] += 1
    expected = {'original', 'right_bank', 'slow'} if task['condition'] == 'targeted' else {'control'}
    # Targeted runs must hit every branch; control only the plain sampler
    if counts.keys() != expected:
        raise ValueError(f'Smoke did not exercise all branches for {task["condition"]}')
    actor = {k: result[k] for k in ('checkpoint', 'checkpoint_sha256')}
    replayed = {}
    # Replay every suite on both drills with the trained actor
    for name, openings in campaign['suites'].items():
        for drill in DRILLS:  # refire and standard
            replayed[f'{name}/{drill}'] = len(replay(_config_for(campaign['config'], drill), actor, openings))
    return dict(branch_counts=dict(counts), replayed=replayed, forced_refire=True)


def evaluate_task(task, attempt):
    """Replay a task's openings across the Slurm task's CPUs and save the episode records."""
    # Openings must match the frozen suite digest
    if digest(task['openings']) != task['suite_sha256']:
        raise ValueError('Evaluation opening manifest changed')
    workers = min(int(os.environ.get('SLURM_CPUS_PER_TASK', '1')), len(task['openings']))
    # Replay in-process on one CPU, otherwise split across a spawned process pool
    if workers == 1:
        rows = replay(task['config'], task['actor'], task['openings'])
    else:
        openings = task['openings']
        chunks = [openings[len(openings)*i//workers:len(openings)*(i+1)//workers] for i in range(workers)]
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            rows = [row for chunk in pool.map(replay, [task['config']]*workers, [task['actor']]*workers, chunks)
                    for row in chunk]
    path = attempt / 'episodes.json'
    write(path, rows)
    return dict(episodes_path=str(path), episodes_sha256=checksum(path), suite_sha256=task['suite_sha256'],
                actor=task['actor'], drill=task['drill'], suite=task['suite'])


def metrics(rows):
    """Opening returns, goals and conversion, plus per-100 scoring and rejection rates."""
    n = len(rows)
    returned = sum(r['opening_return_seconds'] is not None for r in rows)
    goals = sum(r['opening_goal'] for r in rows)
    converted = sum(r['opening_goal'] and r['opening_return_seconds'] is not None for r in rows)
    scored, conceded = (sum(r[key] for r in rows) for key in ('goals_scored', 'goals_conceded'))
    return dict(episodes=n, opening_returns=returned, opening_goals=goals, converted_returns=converted,
                conversion_pct=100*converted/returned if returned else None,
                opening_goals_per_100=100*goals/n,
                contact_pct=100*sum(r['first_contact_seconds'] is not None for r in rows)/n,
                return_pct=100*returned/n, scored_per_100=100*scored/n, conceded_per_100=100*conceded/n,
                net_per_100=100*(scored-conceded)/n, timeout_pct=100*sum(r['timeout'] for r in rows)/n,
                rejection_pct=100*sum(r['rejected_commands'] for r in rows)/max(1, sum(r['command_count'] for r in rows)))


def validate_training(campaign, tasks, outputs, *, parent_sha256=PARENT_SHA256):
    """Check every run trained as frozen from the parent's actor, and both arms of a pair started identically."""
    import torch
    smoke = campaign['workflow']['smoke_only']
    initial_states = defaultdict(dict)
    candidates = []
    # Check each training result against its task
    for task, output in zip(tasks, outputs, strict=True):
        result, = output['candidates']
        init = result['initialization']
        # Arm, seed, step budget, initialization and checkpoint must match the frozen task
        if (result['condition'] != task['condition'] or result['seed'] != task['seed']
                or result['starting_steps'] != 0 or result['newly_trained_steps'] != (16 if smoke else 1_000_000)
                or init != task['initialization'] or checksum(result['checkpoint']) != result['checkpoint_sha256']):
            raise ValueError('Training result differs from frozen task')
        directory = Path(result['run_directory']).parents[1] / 'initialization'
        transfer = read(directory / 'transfer.json')
        initialized = checkpoint_state(directory / 'initialized.pt')
        source = checkpoint_state(init['source'], parent_sha256)
        agent = initialized['agent']
        # Fresh state whose actor and log_std equal the parent's
        if (transfer['source_sha256'] != parent_sha256 or initialized['environment_steps'] != 0
                or agent['optimizer']['state']
                or any(not torch.equal(value, source['agent']['network'][key])
                       for key, value in agent['network'].items() if key.startswith('actor.') or key == 'log_std')):
            raise ValueError('Unexpected transfer state')
        initial_states[result['seed']][result['condition']] = agent['network']
        candidates.append(result)
    # Both arms on a seed must start from identical networks, critic included
    for pair in initial_states.values():
        if pair.keys() != set(ARMS) or any(not torch.equal(value, pair['targeted'][key])
                                           for key, value in pair['control'].items()):
            raise ValueError('Initial actor, exploration or critic differ within a pair')
    return candidates


def matched_metrics(tasks, outputs, seeds):
    """Metrics per suite/drill/group cell for each actor, with targeted-minus-control changes per seed."""
    cells = defaultdict(dict)
    # Validate each evaluation and add its metrics to the matching cells
    for task, result in zip(tasks, outputs, strict=True):
        for key in ('actor', 'drill', 'suite', 'suite_sha256'):  # result must echo its task
            if result[key] != task[key]:
                raise ValueError('Evaluation result differs from frozen task')
        path = Path(result['episodes_path'])
        # Episode file must be unchanged since the worker wrote it
        if checksum(path) != result['episodes_sha256']:
            raise ValueError('Episode records changed')
        rows = read(path)
        fields = ('seed', 'shot_type', 'stratum')
        # Episodes must follow the frozen opening order
        if [tuple(r.get(k) for k in fields) for r in rows] != [
                tuple(r.get(k) for k in fields) for r in task['openings']]:
            raise ValueError('Evaluation opening coverage mismatch')
        groups = defaultdict(list)
        # File each episode under overall, its shot type and its stratum
        for row in rows:
            groups['overall'].append(row)
            groups[row['shot_type']].append(row)
            if row['stratum'] is not None:  # targeted suite only
                groups[row['stratum']].append(row)
        actor = task['actor']
        # Store this actor's metrics in each group's cell
        for name, subset in groups.items():
            cell = cells[(task['suite'], task['drill'], name)]
            key = actor['seed'], actor['condition']
            if key in cell:  # each actor once per cell
                raise ValueError('Duplicate actor evaluation')
            cell[key] = metrics(subset)
    comparisons = {}
    # Pair arms by seed within each cell
    for (suite, drill, group), cell in sorted(cells.items()):
        # Every seed's two arms plus the frozen actor are required
        if cell.keys() != {(seed, arm) for seed in seeds for arm in ARMS} | {(None, 'frozen')}:
            raise ValueError('Incomplete matched evaluation')
        fields = tuple(cell[seeds[0], ARMS[0]])
        pairs = {}
        for seed in seeds:  # targeted minus control on each seed
            a, b = (cell[seed, arm] for arm in ARMS)
            pairs[str(seed)] = dict(control=a, targeted=b, change={
                k: b[k]-a[k] if b[k] is not None and a[k] is not None else None for k in fields})
        changes = [r['change'] for r in pairs.values()]
        comparisons[f'{suite}/{drill}/{group}'] = dict(frozen=cell[None, 'frozen'], pairs=pairs,
            mean_change={k: mean(r[k] for r in changes) if all(r[k] is not None for r in changes) else None
                         for k in fields})
    return comparisons


def compare(tasks, outputs):
    """Paired comparison plus practical-win gates on conversion, opening goals, consistency and net."""
    comparisons = matched_metrics(tasks, outputs, SEEDS)
    target = comparisons['targeted/refire/overall']
    standard = comparisons['nominal/standard/overall']
    effect = target['mean_change']
    gates = dict(conversion=effect['conversion_pct'] is not None and effect['conversion_pct'] >= 2,
                 opening_goals=effect['opening_goals_per_100'] >= 1,
                 seed_consistency=sum((p['change']['conversion_pct'] or 0) > 0 for p in target['pairs'].values()) >= 2,
                 standard_net=standard['mean_change']['net_per_100'] >= -2)
    return dict(comparisons=comparisons, gates=gates, practical_win=all(gates.values()))


def markdown(result):
    """Markdown table of mean targeted-minus-control changes per cell."""
    lines = ['# Targeted opening fine-tuning', '', f'Practical win **{result["practical_win"]}**.', '',
             'Treatment minus control, averaged across three matched training seeds. Conversion and rejection use percentage points.',
             'Goals, concessions and net use counts per 100 episodes.', '',
             '| Suite, drill and group | Conversion | Opening goals | Scored | Conceded | Net | Contact (pp) | Return (pp) | Timeout (pp) | Rejection |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    fields = ('conversion_pct', 'opening_goals_per_100', 'scored_per_100', 'conceded_per_100', 'net_per_100',
              'contact_pct', 'return_pct', 'timeout_pct', 'rejection_pct')
    # One row per suite/drill/group cell
    for label, cell in result['comparisons'].items():
        values = [cell['mean_change'][field] for field in fields]
        lines.append('| ' + ' | '.join([label, *('undefined' if v is None else f'{v:+.2f}' for v in values)]) + ' |')
    lines.extend(['', 'The JSON report contains absolute rates for the frozen actor and both arms, plus every seed pair.', ''])
    return '\n'.join(lines)


def collect(campaign, root, stage, tasks, outputs):
    """Validate training runs, or write the paired opening comparison for the test."""
    # Training stages: validate runs and keep smoke evidence
    if stage in ('pilot', 'return-confirm'):
        result = dict(candidates=validate_training(campaign, tasks, outputs))
        if stage == 'pilot':  # smoke pilot only
            result['smoke'] = [output['smoke'] for output in outputs]
        return result
    result = compare(tasks, outputs)
    result['suite_sha256'] = campaign['suite_sha256']
    result['evaluation_artifacts'] = outputs
    write(root / 'paired-opening-comparison.json', result)
    (root / 'paired-opening-comparison.md').write_text(markdown(result))
    return result


def main():
    """Audit seeds, or freeze suites and write the focus campaign JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-config', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--audit', type=Path, required=True, help='Dashboard cache with --audit-only, seed audit JSON otherwise')
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    # Audit mode only writes the seed audit
    if args.audit_only:
        write(args.output, audit(args.audit))
        return
    # Campaign generation needs the archived config and the parent checkpoint
    if not args.archive_config or not args.checkpoint:
        parser.error('--archive-config and --checkpoint are required for campaign generation')
    config = read(args.archive_config)['config']
    init = initialization(args.checkpoint)
    # Only the corrected :27 checkpoint may be the parent
    if init['source_sha256'] != PARENT_SHA256:
        raise ValueError('Expected corrected :27 parent')
    seed_audit = read(args.audit)
    # The seed audit must have checked at least one archived range
    if seed_audit['archived_ranges'] < 1:
        raise ValueError('Seed audit is empty')
    suites = freeze_suites(config, args.smoke)
    starts = SMOKE_STARTS if args.smoke else STARTS
    campaign = dict(workflow=dict(type=WORKFLOW, stages=['pilot'] if args.smoke else ['return-confirm', 'test'],
                                  smoke_only=args.smoke),
                    initialization=init, config=config, suites=suites,
                    suite_sha256={name:digest(rows) for name,rows in suites.items()}, seed_audit=seed_audit,
                    development_schedule=schedule(dict(seed_start=starts['development'],
                                                       episodes=10 if args.smoke else 100), config),
                    slurm=dict(partition='compsci', cpus=8, mem_gb=8, time='1-00:00:00', concurrency=0),
                    device='cpu')
    write(args.output, resolve(campaign))


# Run as a script
if __name__ == '__main__':
    main()

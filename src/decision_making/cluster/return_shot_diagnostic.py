# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Replay the corrected refire finalists on a frozen suite of mirrored openings."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path

import numpy as np

from .experiments import REPO, checksum, code_fingerprint, digest, read, write
from .policy_diagnostics import reserved_ranges
from .pool import schedule
from .return_refire_campaign import DRILLS, _config_for
from decision_making.rl.evaluate import _episode, load_agent
from decision_making.rl.train_ppo import make_env


XML_SHA256 = 'e5edfab00315d6fc26eb8961fbe2d3bbb226aa34c1e447e19ac11734164a44a4'
SHOT_TYPES = ('direct', 'left_bank', 'right_bank')
REFLECTED = dict(direct='direct', left_bank='right_bank')
FAILURES = ('missed contact', 'contact without return', 'return without opening goal')
SEED_BLOCK = 10_000


def archived_inputs(archive, campaign_name, seed_start):
    """Read a Duke campaign root or a dashboard artifact bundle."""
    # A directory is a live campaign root; a file is the dashboard cache
    if archive.is_dir():
        frozen = read(archive / 'campaign.json')
        test = read(archive / 'test/collected.json')
        ranges = reserved_ranges(frozen) + reserved_ranges(test['suite'])
        episode_records = {}
    else:
        cache = read(archive)
        root, = [root for root in cache['roots'] if Path(root).name == campaign_name]
        files = cache['files']
        frozen = json.loads(files[root + '/campaign.json'])
        test = json.loads(files[root + '/test/collected.json'])
        ranges = []
        # Collect seed ranges from every archived campaign file
        for name, data in files.items():
            if Path(name).name in ('campaign.json', 'tasks.json', 'evaluation_context.json'):  # files with seed schedules
                ranges.extend(reserved_ranges(json.loads(data)))
        episode_records = {name: json.loads(value) for name, value in files.items()
                           if name.startswith(root + '/test/') and Path(name).name.startswith('episodes_')}
    # The diagnostic's seed block must be unused
    if any(seed_start < hi and seed_start + SEED_BLOCK > lo for lo, hi in ranges):
        raise ValueError('Diagnostic seed block overlaps archived seeds')
    suites = {drill: schedule(frozen['evaluation']['test' if drill == 'refire' else 'standard_test'],
                              _config_for(frozen['config'], drill)) for drill in DRILLS}
    # Rebuilding the schedule must reproduce the archived test suite
    if suites['refire'] != test['suite']:
        raise ValueError('Reconstructed refire schedule differs from the archive')

    # Some dashboard snapshots omit raw episodes. Include them in verification when available.
    refs = {}
    for row in test['candidates']:
        path = Path(row['episode_records'])
        if row['condition'] != 'original':  # trained actors only
            records = read(path) if path.is_file() else episode_records.get(str(path))
            if records:  # raw episodes were available
                refs['refire', row['id']] = {record['seed']: record for record in records}
    # A live root also has standard-drill episodes in each task's result
    if archive.is_dir():
        from .campaign import task_status
        for index, task in enumerate(read(archive / 'test/tasks.json')['tasks']):  # each test task
            candidate, = task['candidates']
            if candidate['drill'] == 'standard' and candidate['condition'] != 'original':  # trained actors, standard drill
                status = task_status(archive, 'test', index)
                result, = read(Path(status['attempt']) / 'result.json')['evaluation']['candidates']
                refs['standard', candidate['id']] = {
                    record['seed']: record for record in read(result['episode_records'])}
    return frozen['config'], suites, refs, len(ranges), frozen['code_fingerprint']


def reflect(options, center_x):
    """Mirror an opening's puck and mallet across the table centerline."""
    x, y = options['puck_position']
    vx, vy = options['puck_velocity']
    return dict(puck_position=[2 * center_x - x, y], puck_velocity=[-vx, vy],
                mallet_x=2 * center_x - options['mallet_x'])


def initial_state(info):
    """Reset options (puck position and velocity, mallet x) that reproduce this opening."""
    s = info['state']
    return dict(puck_position=[s['puck_x'], s['puck_y']],
                puck_velocity=[s['puck_vx'], s['puck_vy']], mallet_x=s['mallet_x'])


def freeze_openings(config, seed_start, pairs_per_type):
    """Sample original/mirrored opening pairs per shot type, plus tercile bin boundaries."""
    rows, discarded = [], Counter()
    with closing(make_env(config)) as env:
        table = env.physics.model.geom('table')
        center, half_width = float(table.pos[0]), float(table.size[0])
        seeds = iter(range(seed_start, seed_start + SEED_BLOCK))
        # Direct shots mirror to direct; left banks mirror to right banks
        for shot, mirror_shot in REFLECTED.items():
            accepted = 0
            # Draw seeds until this shot type has enough valid pairs
            while accepted < pairs_per_type:
                seed = next(seeds, None)
                if seed is None:  # seed block exhausted
                    raise ValueError('Ran out of diagnostic seeds while sampling valid pairs')
                _, info = env.reset(seed=seed, options={'shot_type': shot})
                original = initial_state(info)
                mirrored = reflect(original, center)
                # Discard mirrors the mallet cannot start from or that change shot category
                if not env.bounds[0, 0] <= mirrored['mallet_x'] <= env.bounds[0, 1]:
                    discarded['mirrored paddle outside workspace'] += 1
                    continue
                trace = env.shot_sampler.trace(mirrored['puck_position'], mirrored['puck_velocity'],
                                               defense_y=env.defense_y, seconds=env._opening_shot_seconds())
                if trace is None:  # never reaches the defense line
                    discarded['mirrored puck did not cross defense line'] += 1
                    continue
                if trace['shot_type'] != mirror_shot:  # mirror became another shot type
                    discarded['mirrored puck changed opening category'] += 1
                    continue
                original_trace = info['shot']
                pair = seed
                # Store both orientations of the accepted pair
                for orientation, options, details in (('original', original, original_trace),
                                                       ('mirrored', mirrored, trace)):
                    rows.append(dict(id=f'{pair}-{orientation}', pair=pair, orientation=orientation,
                                     seed=seed, options=options, launch_speed=float(np.linalg.norm(options['puck_velocity'])),
                                     paddle_offset=abs(details['crossing_x'] - options['mallet_x']), **details))
                accepted += 1
    cuts = {name: np.quantile([r[name] for r in rows], [1/3, 2/3]).tolist()
            for name in ('arrival_seconds', 'paddle_offset')}
    cuts['crossing_x'] = [center - half_width/3, center + half_width/3]
    return dict(openings=rows, discarded=dict(discarded), center_x=center, bin_boundaries=cuts,
                seed_start=seed_start, seed_block=SEED_BLOCK)


def episode_metrics(result):
    """Flatten an evaluator episode tuple into outcome, goal and command counts."""
    reward, length, terminated, truncated, info = result
    return dict(episode_return=reward, length=length, terminated=terminated, timeout=truncated,
                outcome=info['outcome'], goals_scored=info['goals_scored'],
                goals_conceded=info['goals_conceded'], command_count=info['command_count'],
                rejected_commands=info['rejected_commands'], refire_count=info['refire_count'])


def observe_opening(agent, env, seed, options, *, track_end_wall=False):
    """Play one episode, timing the opening rally's first contact, return, refire and end-wall hit."""
    contact_time = return_time = first_refire = None
    end_wall = None
    advance = env._advance
    puck_y = env.physics._qpos['puck_y']
    # End-wall tracking needs the puck velocity DOFs and goal mouth edges
    if track_end_wall:
        puck_velocity = [env.physics._dof[f'puck_{axis}'] for axis in ('x', 'y')]
        goal_left, goal_right = env.physics.goal_puck_center_bounds('rail_end_pos')

    def observed_advance():
        """Wrap the env's physics step to record opening events as they happen."""
        nonlocal contact_time, return_time, first_refire, end_wall
        # After a relaunch the opening is over; only note when it happened
        if env.refire_count:
            if first_refire is None:  # first relaunch
                first_refire = float(env.physics.data.time)
            return advance()
        # Stop observing once everything of interest is recorded
        if return_time is not None and (not track_end_wall or end_wall is not None):
            return advance()
        before_y = env.physics.data.qpos[puck_y]
        incoming = env.physics.data.qvel[puck_velocity].copy() if return_time is not None else None
        state = advance()
        # First mallet contact
        if contact_time is None and env._contact():
            contact_time = state['time']
        # Return: after contact, the puck crosses the return line moving away
        if (contact_time is not None and before_y < env.return_y <= state['puck_y']
                and state['puck_vy'] > 0 and return_time is None):
            return_time = state['time']
        # End-wall hit after the return that is not a goal: record where and how fast
        if incoming is not None and env._back_wall_contact() and env.physics.check_goal() is None:
            x = state['puck_x']
            end_wall = dict(seconds=state['time'], x_m=x, speed_m_s=float(np.linalg.norm(incoming)),
                            goal_distance_m=max(0., goal_left-x, x-goal_right))
        return state

    env._advance = observed_advance
    try:
        result = episode_metrics(_episode(agent, env, seed, options))
    finally:
        del env._advance
    # Events must be ordered: contact, then return, all before any relaunch
    if ((return_time is not None and contact_time > return_time)
            or bool(first_refire is not None) != bool(result['refire_count'])
            or (first_refire is not None and
                any(t is not None and t > first_refire for t in (contact_time, return_time)))):
        raise ValueError('Inconsistent opening contact, return or relaunch times')
    result.update(first_contact_seconds=contact_time, opening_return_seconds=return_time,
                  first_refire_seconds=first_refire,
                  opening_goal=bool(result['goals_scored'] and not result['refire_count']))
    # Only tracked runs report the end-wall hit
    if track_end_wall:
        result['opening_end_wall'] = end_wall
    return result


class CrossingPaddle:
    """Issue a fixed XY crossing target through the actor's actual motion planner."""
    def __init__(self, env, x):
        """Normalize the crossing point on the defense line into an action."""
        target = np.clip([x, env.defense_y], env.bounds[:, 0], env.bounds[:, 1])
        self.action = 2 * (target - env.bounds[:, 0]) / np.diff(env.bounds)[:, 0] - 1

    def predict(self, observation):
        """Always command the same crossing target."""
        return self.action


def play_group(config, drill, model, openings, archived_suite, archived_records):
    """Play every frozen opening on one drill with one actor (or the scripted paddle), after parity checks."""
    import torch
    torch.set_num_threads(1)
    actor = load_agent(Path(model['checkpoint']))[0] if model else None
    parity = []
    with closing(make_env(_config_for(config, drill))) as env:
        # For trained actors, first check instrumentation against the plain evaluator
        if actor is not None:
            for shot in SHOT_TYPES:  # one archived seed per shot type
                opening = next(row for row in archived_suite if row['shot_type'] == shot)
                seed = opening['seed']
                options = {'shot_type': shot}
                expected = episode_metrics(_episode(actor, env, seed, options))
                actual = observe_opening(actor, env, seed, options)
                # Instrumented replay must equal the plain one exactly
                if any(actual[key] != value for key, value in expected.items()):
                    raise ValueError(f'Instrumentation changed {model["id"]} {drill} seed {seed}')
                archived = archived_records.get(seed)
                archived_keys = ('outcome', 'goals_scored', 'goals_conceded', 'command_count', 'rejected_commands')
                parity.append(dict(seed=seed, shot_type=shot, evaluator_match=True,
                                   archived_match=None if archived is None else
                                   all(actual[k] == archived[k] for k in archived_keys)))
        rows = []
        # Replay every frozen opening
        for opening in openings:
            agent = actor if actor is not None else CrossingPaddle(env, opening['crossing_x'])
            result = observe_opening(agent, env, opening['seed'], opening['options'])
            rows.append(dict(opening_id=opening['id'], **result))
    return dict(actor=model['id'] if model else 'scripted', drill=drill, parity=parity, episodes=rows)


def summarize(rows):
    """Scoring, contact and return rates for a group, with each episode's first opening failure."""
    n = len(rows)
    if n == 0:  # empty group
        raise ValueError('Cannot summarize a group without episodes')
    failures = Counter()
    reachable_misses = 0
    # Classify each episode by where the opening rally first failed
    for row in rows:
        # Missed the puck; count it as reachable if the scripted paddle made contact
        if row['first_contact_seconds'] is None:
            failures[FAILURES[0]] += 1
            reachable_misses += row['scripted_contact']
        elif row['opening_return_seconds'] is None:
            failures[FAILURES[1]] += 1
        elif not row['opening_goal']:
            failures[FAILURES[2]] += 1
    net = sum(row['goals_scored'] - row['goals_conceded'] for row in rows)
    commands = sum(row['command_count'] for row in rows)
    return dict(episodes=n, scored_per_100=100*sum(r['goals_scored'] for r in rows)/n,
                conceded_per_100=100*sum(r['goals_conceded'] for r in rows)/n,
                net_per_100=100*net/n, timeout_pct=100*sum(r['timeout'] for r in rows)/n,
                rejection_pct=100*sum(r['rejected_commands'] for r in rows)/max(commands, 1),
                mean_refires=sum(r['refire_count'] for r in rows)/n,
                contact_pct=100*(n-failures[FAILURES[0]])/n,
                return_pct=100*sum(r['opening_return_seconds'] is not None for r in rows)/n,
                opening_goal_pct=100*sum(r['opening_goal'] for r in rows)/n,
                failure_counts={key:failures[key] for key in FAILURES}, scripted_reachable_misses=reachable_misses)


def build_report(suite, groups):
    """Bucket results by shot and geometry bands, contrast mirror pairs, and collect parity checks."""
    openings = {row['id']: row for row in suite['openings']}
    by_cut = suite['bin_boundaries']
    labels = dict(crossing_x=('left', 'center', 'right'), arrival_seconds=('short', 'medium', 'long'),
                  paddle_offset=('small', 'medium', 'large'))
    buckets = defaultdict(list)
    mirror_pairs = defaultdict(dict)
    parity = []
    signals = ('net_per_100', 'contact_pct', 'return_pct')
    indexed = {}
    # Index each group's episodes by opening, requiring full, unique coverage
    for group in groups:
        key = group['drill'], group['actor']
        if key in indexed:  # one result file per drill and actor
            raise ValueError(f'Duplicate result group {key}')
        rows = group['episodes']
        if len(rows) != len(openings) or {r['opening_id'] for r in rows} != openings.keys():  # every opening once
            raise ValueError(f'Incomplete or duplicate openings for {key}')
        indexed[key] = {r['opening_id']: r for r in rows}
    # File each episode into overall, shot and banded buckets, and its mirror pair
    for (drill, actor), rows in indexed.items():
        for opening_id, result in rows.items():  # each opening this actor played
            opening = openings[opening_id]
            scripted = indexed[drill, 'scripted'][opening_id]
            row = dict(result, scripted_contact=scripted['first_contact_seconds'] is not None)
            buckets[drill, actor, 'overall', 'all'].append(row)
            buckets[drill, actor, 'shot', opening['shot_type']].append(row)
            for dimension, boundaries in by_cut.items():  # crossing, arrival and offset bands
                band = labels[dimension][int(np.searchsorted(boundaries, opening[dimension], side='right'))]
                buckets[drill, actor, dimension, band].append(row)
                buckets[drill, actor, f'{opening["shot_type"]} {dimension}', band].append(row)
            mirror_pairs[drill, actor, opening['pair']][opening['orientation']] = row
    cells = [dict(drill=d, actor=a, dimension=k, band=b, **summarize(rows))
             for (d, a, k, b), rows in sorted(buckets.items())]
    mirrored = defaultdict(list)
    # Group mirror pairs by the original's shot type
    for (drill, actor, pair), pair_rows in mirror_pairs.items():
        original = openings[f'{pair}-original']
        mirrored[drill, actor, original['shot_type']].append(pair_rows)
    contrasts = []
    # Mirrored minus original for each drill, actor and shot type
    for (drill, actor, shot), pairs in sorted(mirrored.items()):
        a, b = [summarize([pair[side] for pair in pairs]) for side in ('original', 'mirrored')]
        contrasts.append(dict(drill=drill, actor=actor, original_shot=shot, pairs=len(pairs),
                              **{key: b[key] - a[key] for key in signals}))
    for group in groups:  # gather every group's parity checks
        parity.extend(dict(drill=group['drill'], actor=group['actor'], **r) for r in group['parity'])
    geometry = defaultdict(list)
    # Measure how far each mirror's crossing and arrival differ from a perfect reflection
    for row in suite['openings']:
        if row['orientation'] == 'original':  # visit each pair once
            other = openings[f'{row["pair"]}-mirrored']
            geometry[row['shot_type']].append((abs(row['crossing_x']+other['crossing_x']-2*suite['center_x']),
                                               abs(row['arrival_seconds']-other['arrival_seconds'])))
    geometry = {shot: dict(crossing_mm=np.percentile(rows, 95, axis=0)[0]*1000,
                           arrival_ms=np.percentile(rows, 95, axis=0)[1]*1000)
                for shot, rows in geometry.items()}
    return dict(cells=cells, mirror_contrasts=contrasts, mirror_trace_p95=geometry, parity=parity)


def report_markdown(report, suite):
    """Markdown report: mirror geometry, mirror contrasts, per-drill tables and weakest groups."""
    parity = report['parity']
    archived = [row for row in parity if row['archived_match'] is not None]
    lines = ['# Incoming-shot replay with corrected physics', '',
             f'{report["actor_episodes"]:,} actor episodes across {len(suite["openings"])} openings per drill. The scripted paddle '
             'commands the traced crossing point from launch using the simulator’s normal motion planner.',
             'Contact and return refer to the opening rally. Goals, net, timeouts and rejection cover '
             'the full episode. Net is per 100 episodes. Groups below 50 openings are flagged as sparse.', '',
             f'Instrumentation matched the unmodified evaluator on {len(parity)} archived-seed replays. '
             + (f'{sum(r["archived_match"] for r in archived)} of {len(archived)} also matched the saved per-episode results.'
                if archived else 'The local archive contains the schedules and aggregate results. Raw Duke episodes were unavailable.'),
             '',
             '## Mirror geometry', '',
             '| Original shot | 95th percentile crossing error (mm) | 95th percentile arrival error (ms) |',
             '|---|---:|---:|']
    # Mirror geometry table, one row per shot type
    for shot, stats in report['mirror_trace_p95'].items():
        lines.append(f'| {shot} | {stats["crossing_mm"]:.3f} | {stats["arrival_ms"]:.3f} |')
    lines += ['', '## Matched mirror differences', '',
              'Mirrored minus original. The bank comparison is right minus left. Direct-shot originals '
              'can start on either side.', '',
              '| Drill | Actor | Original shot | Pairs | Net Δ | Contact Δ (pp) | Return Δ (pp) |',
              '|---|---|---|---:|---:|---:|---:|']
    # Mirror contrast table
    for r in report['mirror_contrasts']:
        lines.append(f'| {r["drill"]} | {r["actor"]} | {r["original_shot"]} | {r["pairs"]} | '
                     f'{r["net_per_100"]:+.2f} | {r["contact_pct"]:+.2f} | {r["return_pct"]:+.2f} |')
    # One full results table per drill
    for drill in DRILLS:
        cells = [r for r in report['cells'] if r['drill'] == drill]
        lines += ['', f'## {drill.title()} drill', '',
                  '| Actor | Group | N | Contact % | Return % | Opening goal % | Scored / 100 | Conceded / 100 | Net | Timeout % | Rejection % | Scripted-contact misses |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in cells:  # one row per actor and group
            suffix = ' (sparse)' if r['episodes'] < 50 else ''
            fields = ' | '.join(f'{r[k]:.2f}' for k in ('contact_pct', 'return_pct', 'opening_goal_pct',
                                'scored_per_100', 'conceded_per_100', 'net_per_100', 'timeout_pct', 'rejection_pct'))
            lines.append(f'| {r["actor"]} | {r["dimension"]} / {r["band"]}{suffix} | '
                         f'{r["episodes"]} | {fields} | {r["scripted_reachable_misses"]} |')
    lines += ['', '## Weakest well-sampled groups', '',
              'For each actor and drill, groups are ranked by full-episode net goals. The dominant '
              'failure uses the opening rally. Alternative actors saw the same exact openings.', '',
              '| Drill | Actor | Group | N | Net | Most common failure | Better actor on same openings |',
              '|---|---|---|---:|---:|---|---|']
    comparable = defaultdict(list)
    # Keep trained actors' well-sampled (50+) non-overall groups
    for r in report['cells']:
        if r['actor'] != 'scripted' and r['dimension'] != 'overall' and r['episodes'] >= 50:
            comparable[r['drill'], r['actor']].append(r)
    same_openings = defaultdict(list)
    # Index groups across actors so the same openings can be compared
    for (drill, actor), rows in comparable.items():
        for r in rows:  # each group of this actor
            same_openings[drill, r['dimension'], r['band']].append(r)
    # List each actor's two weakest groups and whether another actor did better
    for (drill, actor), rows in comparable.items():
        for r in sorted(rows, key=lambda x: (x['net_per_100'], -x['episodes']))[:2]:  # two lowest net
            failure = max(FAILURES, key=r['failure_counts'].get)
            better = max(same_openings[drill, r['dimension'], r['band']], key=lambda x: x['net_per_100'])
            alternative = (f'{better["actor"]} ({better["net_per_100"]:+.2f})'
                           if better['net_per_100'] > r['net_per_100'] else '—')
            lines.append(f'| {drill} | {actor} | {r["dimension"]} / {r["band"]} | {r["episodes"]} | '
                         f'{r["net_per_100"]:+.2f} | {failure} ({r["failure_counts"][failure]}) | {alternative} |')
    return '\n'.join(lines) + '\n'


def run(args):
    """Freeze the openings, replay all actors on both drills in parallel, and write the report."""
    bundle = read(args.bundle / 'manifest.json')
    # Require the corrected physics model
    if checksum(REPO / 'decision_making/physics/air_hockey.xml') != XML_SHA256:
        raise ValueError('The simulator XML differs from the corrected refire campaign')
    config, archives, refs, audited, frozen_fingerprint = archived_inputs(
        args.archive, bundle['campaign'], args.seed_start)
    models = []
    # Verify each bundled checkpoint
    for row in bundle['models']:
        checkpoint = args.bundle / row['local_checkpoint']
        if checksum(checkpoint) != row['checkpoint_sha256']:  # differs from the manifest
            raise ValueError(f'Checkpoint checksum mismatch for {row["id"]}')
        models.append(dict(id=row['id'], checkpoint=str(checkpoint.resolve()), sha256=row['checkpoint_sha256']))
    # Expect the five distinct finalists
    if len(models) != 5 or len({row['id'] for row in models}) != 5:
        raise ValueError('Expected five distinct actors in the corrected-physics export bundle')
    suite = freeze_openings(config, args.seed_start, args.pairs_per_type)
    suite.update(campaign=bundle['campaign'], config=config, models=models, xml_sha256=XML_SHA256,
                 code_fingerprint=code_fingerprint(), source_campaign_fingerprint=frozen_fingerprint,
                 runtime={name: version(name) for name in ('mujoco', 'torch', 'numpy', 'gymnasium')},
                 audited_seed_ranges=audited)
    args.output.mkdir(parents=True, exist_ok=False)
    suite_path = args.output / 'suite.json'
    write(suite_path, suite)
    print(f'Frozen {len(suite["openings"])} openings in {suite_path}', flush=True)
    jobs = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        # One job per drill and actor; None is the scripted paddle
        for drill, model in product(DRILLS, [None, *models]):
            actor = model['id'] if model else 'scripted'
            target = args.output / drill / f'{actor.replace(":", "_")}.json'
            jobs[pool.submit(play_group, config, drill, model, suite['openings'], archives[drill],
                             refs.get((drill, actor), {}))] = target
        # Save each group as it finishes
        for future in as_completed(jobs):
            path = jobs[future]
            result = future.result()
            write(path, result)
            print(f'{result["drill"]} {result["actor"]}: {len(result["episodes"])} episodes', flush=True)
    report = build_report(read(suite_path), [read(path) for path in sorted(jobs.values())])
    report.update(suite_digest=digest(suite), actor_episodes=len(suite['openings'])*len(models)*len(DRILLS))
    write(args.output / 'summary.json', report)
    (args.output / 'report.md').write_text(report_markdown(report, suite))


def main():
    """Parse arguments and run the diagnostic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--archive', type=Path, default=Path('.campaign-dashboard/artifacts.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed-start', type=int, default=94_100_000)
    parser.add_argument('--pairs-per-type', type=int, default=100)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    # Reject non-positive seed start, pair count or worker count
    if min(args.seed_start, args.pairs_per_type, args.workers) < 1:
        parser.error('Seeds, pair counts and worker counts must be positive')
    run(args)


# Run as a script
if __name__ == '__main__':
    main()

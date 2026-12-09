# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Measure first-rally end-wall misses before deciding whether to train."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from importlib.metadata import version
from itertools import product
import json
import multiprocessing
import os
from pathlib import Path
import platform
from statistics import mean

from .experiments import REPO, checksum, code_fingerprint, digest, initialization, read, source_config, write
from .policy_diagnostics import reserved_ranges
from .pool import schedule
from .return_refire_campaign import DRILLS, _config_for
from .return_shot_diagnostic import SHOT_TYPES, XML_SHA256, initial_state, observe_opening
from decision_making.rl.evaluate import load_agent
from decision_making.rl.train_ppo import _resolve_config, make_env


SEED_START = 94600000
EPISODES = 300
PARENT = 'frozen-control-20261232'
CANDIDATE = 'opening-goal-20261311'
SHAS = {PARENT: 'cc2a6a86fbbc7f595404cfb57810944110704a0fc88cff6524b4c349e1118144',
        CANDIDATE: '4dda7b59c51e7fd2b9a9791700faf5d17fd86b6a85842173078081c8321fd581'}
GROUPS = tuple(product(SHAS, DRILLS))
OUTCOMES = ('opening_goal', 'near_miss', 'wide_miss', 'no_end_wall')


def check_ranges(ranges):
    """Refuse if the diagnostic seed block overlaps any archived seed range."""
    if any(lo < SEED_START+EPISODES and SEED_START < hi for lo, hi in ranges):
        raise ValueError('Diagnostic seed block overlaps archived seeds')


def audit(cache):
    """Collect seed ranges from archived campaign files in the dashboard cache and check ours is fresh."""
    bundle = read(cache)
    ranges = [span for name, value in bundle['files'].items()
              if Path(name).name in ('campaign.json', 'tasks.json', 'evaluation_context.json')
              for span in reserved_ranges(json.loads(value))]
    check_ranges(ranges)
    return dict(snapshot=bundle['collected_at'], archived_ranges=len(ranges), seed_start=SEED_START, episodes=EPISODES)


def prepare(root, parent, candidate, seed_audit):
    """Freeze the suite: verified actors, unshaped parent config and the 300 opening states."""
    # Require the corrected physics model and a matching seed audit
    if checksum(REPO/'decision_making/physics/air_hockey.xml') != XML_SHA256:
        raise ValueError('Expected corrected refire XML')
    if (seed_audit['seed_start'], seed_audit['episodes']) != (SEED_START, EPISODES) or not seed_audit['archived_ranges']:
        raise ValueError('Expected archived seed audit for this diagnostic')
    actors = {}
    # Pin the parent and candidate checkpoints by hash
    for name, path in zip(SHAS, (parent, candidate), strict=True):
        init = initialization(path)
        if init['source_sha256'] != SHAS[name]:  # not the expected checkpoint
            raise ValueError(f'Checkpoint checksum mismatch for {name}')
        actors[name] = init
    config = _config_for(_resolve_config(source_config(actors[PARENT]), checkpoint=True), 'standard')
    kw = config['environment_kwargs']
    # The parent must use the original shot mix with no reward shaping
    if (kw['shot_mixture'] != {'direct': .4, 'left_bank': .3, 'right_bank': .3}
            or any(kw.get(k) for k in ('opening_focus', 'opening_goal_bonus', 'aim_bonus', 'near_miss_bonus'))):
        raise ValueError('Expected the parent original-mix recipe without shaping')
    openings = []
    with closing(make_env(config)) as env:
        # Record each seed's initial state so every actor replays the same opening
        for row in schedule(dict(seed_start=SEED_START, episodes=EPISODES), config):
            _, info = env.reset(seed=row['seed'], options={'shot_type':row['shot_type']})
            openings.append(dict(row, options=initial_state(info)))
    root.mkdir(parents=True, exist_ok=False)
    write(root/'suite.json', dict(openings=openings, opening_sha256=digest(openings), actors=actors, config=config,
                                 xml_sha256=XML_SHA256, code_fingerprint=code_fingerprint(), seed_audit=seed_audit,
                                 runtime=dict(python=platform.python_version(), versions={name:version(name)
                                     for name in ('mujoco', 'torch', 'gymnasium', 'numpy')})))


def replay_chunk(actor, config, openings):
    """Replay a slice of openings with one actor, tracking end-wall impacts."""
    import torch
    torch.set_num_threads(1)
    path = Path(actor['source'])
    # Checkpoint must be unchanged since preparation
    if checksum(path) != actor['source_sha256']:
        raise ValueError('Diagnostic checkpoint changed')
    agent, _ = load_agent(path)
    with closing(make_env(config)) as env:
        return [dict(seed=row['seed'], shot_type=row['shot_type'],
                     **observe_opening(agent, env, row['seed'], row['options'], track_end_wall=True))
                for row in openings]


def run_task(root, index):
    """Run one Slurm array task: replay all openings for one (actor, drill), split across CPUs."""
    suite = read(root/'suite.json')
    openings = suite['openings']
    # Code, openings and physics must be unchanged since preparation
    if (suite['code_fingerprint'] != code_fingerprint() or digest(openings) != suite['opening_sha256']
            or checksum(REPO/'decision_making/physics/air_hockey.xml') != suite['xml_sha256']):
        raise ValueError('Diagnostic inputs changed after preparation')
    actor, drill = GROUPS[index]
    config = _config_for(suite['config'], drill)
    workers = min(len(openings), int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    chunks = [openings[len(openings)*i//workers:len(openings)*(i+1)//workers] for i in range(workers)]
    # Replay in-process on one CPU, otherwise in a spawned process pool
    if workers == 1:
        rows = replay_chunk(suite['actors'][actor], config, openings)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            rows = [row for chunk in pool.map(replay_chunk, [suite['actors'][actor]]*workers,
                                             [config]*workers, chunks) for row in chunk]
    write(root/f'{actor}-{drill}.json', dict(actor=actor, drill=drill, opening_sha256=suite['opening_sha256'], rows=rows))


def classify(row):
    """Label an opening return: goal, near miss (within 100 mm of the goal), wide miss or no end-wall hit."""
    # A goal outranks any wall impact
    if row['opening_goal']:
        return 'opening_goal'
    impact = row['opening_end_wall']
    # The return never reached the opponent's end wall
    if impact is None:
        return 'no_end_wall'
    return 'near_miss' if impact['goal_distance_m'] <= .100+1e-12 else 'wide_miss'


def metrics(rows):
    """Outcome counts, near-miss share of unconverted returns, and mean wall impact speed."""
    returned = [row for row in rows if row['opening_return_seconds'] is not None]
    counts = Counter(map(classify, returned))
    total = len(returned)-counts['opening_goal']
    impacts = [r['opening_end_wall'] for r in returned if r['opening_end_wall'] is not None]
    return dict(episodes=len(rows), returns=len(returned), unconverted=total,
                outcomes={k:counts[k] for k in OUTCOMES},
                near_miss_fraction=counts['near_miss']/total if total else None,
                mean_wall_impact_speed_m_s=mean(r['speed_m_s'] for r in impacts) if impacts else None)


def collect(root):
    """Check coverage, summarize each actor/drill, and apply the 20% near-miss training gate."""
    suite = read(root/'suite.json')
    keys = ('seed', 'shot_type')
    expected = [tuple(row[k] for k in keys) for row in suite['openings']]
    groups = {}
    # Load and validate each array task's output
    for actor, drill in GROUPS:
        d = read(root/f'{actor}-{drill}.json')
        # Output must cover exactly the frozen openings
        if ((d['actor'],d['drill']) != (actor,drill) or d['opening_sha256'] != suite['opening_sha256']
                or [tuple(row[k] for k in keys) for row in d['rows']] != expected):
            raise ValueError(f'Opening coverage mismatch for {actor} {drill}')
        rows = d['rows']
        # Each end-wall hit must fall between the return and the first refire
        for row in rows:
            wall = row['opening_end_wall']
            start, stop = row['opening_return_seconds'], row['first_refire_seconds']
            if wall is not None and (start is None or wall['seconds'] < start  # hit outside the opening return
                                     or (stop is not None and wall['seconds'] > stop)):
                raise ValueError('End-wall event fell outside the opening return')
        groups[f'{actor}/{drill}'] = dict(overall=metrics(rows), shots={
            kind:metrics([r for r in rows if r['shot_type']==kind]) for kind in SHOT_TYPES})
    parent = groups[f'{PARENT}/refire']['overall']
    fraction = parent['near_miss_fraction']
    qualifies = fraction is not None and fraction >= .20
    dominant = max(OUTCOMES[1:], key=parent['outcomes'].get) if parent['unconverted'] else None
    report = dict(groups=groups, opening_sha256=suite['opening_sha256'], minimum_near_miss_fraction=.20,
                  qualifies_for_training=qualifies, largest_unconverted_group=dominant)
    write(root/'near-miss-report.json', report)
    lines = ['# Opening end-wall diagnostic', '',
             f'Near-miss gate **{"passed" if qualifies else "failed"}**. The frozen control recorded '
             f'{parent["outcomes"]["near_miss"]} near misses among {parent["unconverted"]} unconverted refire returns.',
             '', 'A near miss is a first opening end-wall impact within 100 mm of the legal goal opening.',
             '', '| Actor and drill | Opening | Episodes | Returns | Goals | Near misses | Wide misses | No end-wall hit | Mean impact speed (m/s) |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    # One table row per actor/drill and shot type, plus an all-shots row
    for label, group in groups.items():
        for shot, cell in (('all', group['overall']), *group['shots'].items()):
            speed = cell['mean_wall_impact_speed_m_s']
            values = [cell['episodes'],cell['returns'],*cell['outcomes'].values(),
                      f'{speed:.3f}' if speed is not None else '—']
            lines.append('| '+' | '.join(map(str,[label,shot,*values]))+' |')
    (root/'near-miss-report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(qualifies_for_training=qualifies, parent=parent, largest_unconverted_group=dominant)),flush=True)


def main():
    """Dispatch audit, prepare, run (one Slurm array task) or collect."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('audit','prepare','run','collect'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--index',type=int,choices=range(len(GROUPS)),default=int(os.environ.get('SLURM_ARRAY_TASK_ID','0')))
    args = parser.parse_args()
    # Dispatch on mode
    if args.mode == 'audit':
        if not args.audit:  # needs the dashboard cache
            parser.error('audit requires --audit DASHBOARD_CACHE')
        write(args.root, audit(args.audit))
    elif args.mode == 'prepare':
        if not all((args.audit,args.parent,args.candidate)):  # needs all three inputs
            parser.error('prepare requires --audit, --parent, and --candidate')
        prepare(args.root, args.parent, args.candidate, read(args.audit))
    elif args.mode == 'run':
        run_task(args.root,args.index)
    else:
        collect(args.root)


# Run as a script
if __name__ == '__main__':
    main()

# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Paired longitudinal replay of stationary-defender serves."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import hashlib
import math
import multiprocessing as mp

import torch

from .serve_timing_study import SEEDS, SERVE_TEST, evaluate_suite, heldout_shard, totals
from .timed_reward_study import load, write
from decision_making.rl.evaluate import load_agent

STEPS = (256000, 486400, 1000000)
ARMS = ('control', 'curriculum')


def check_rows(rows):
    """Require the 100 held-out serves (50 seeds, left then right) in order."""
    keys = [(r['seed'], r['side']) for r in rows]
    expected = [(SERVE_TEST+i//2, ('left','right')[i%2]) for i in range(100)]
    # Any gap, repeat or reordering breaks the pairing across checkpoints
    if keys != expected:
        raise ValueError('Missing, duplicate, or misordered serve keys')


def verify_final(rows, reference):
    """Check the final-checkpoint replay reproduces the original held-out counts."""
    check_rows(rows)
    check_rows(reference)
    # Compare each serve's counts; float sums within tolerance, counts exactly
    for a,b in zip(rows, reference):
        x,y = a['counts'], b['counts']
        if x.keys() != y.keys() or any(  # any count differs
            not math.isclose(v,y[k],rel_tol=1e-9,abs_tol=1e-10) if k.endswith('_sum') else v != y[k]
            for k,v in x.items()
        ):
            raise ValueError(f"Final checkpoint differs at {a['seed']} {a['side']}")


def changes(old, new, field):
    """Indices of serves where an event appeared in only the earlier (lost) or later (gained) checkpoint."""
    lost, gained = [], []
    # Compare each serve's event between checkpoints
    for i,(a,b) in enumerate(zip(old,new,strict=True)):
        before,after = (r['counts'].get(field,0)>0 for r in (a,b))
        if before and not after:  # lost
            lost.append(i)
        if after and not before:  # gained
            gained.append(i)
    return lost,gained


def replay(root, source, index):
    """Replay one Slurm array task's run (arm, seed) at three checkpoints and trace serves that changed."""
    arm,seed = ARMS[index//3],SEEDS[index%3]
    folder = source/arm/str(seed)
    summary, = folder.glob('*/summary.json')
    paths, records, hashes = {}, {}, {}
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn')) as pool:
        # Score the same 100 serves at each saved checkpoint
        for step in STEPS:
            filename = 'latest.pt' if step==1000000 else f'step_{step:09d}.pt'
            path = summary.parent/'checkpoints'/filename
            state = torch.load(path,map_location='cpu',weights_only=False)
            # Checkpoint must be from this run at the expected step
            if state['environment_steps'] != step or state['config']['seed'] != seed:
                raise ValueError(f'Unexpected checkpoint metadata {path}')
            paths[step] = path
            hashes[step] = hashlib.sha256(path.read_bytes()).hexdigest()
            jobs = [(path,'practice',range(i,min(i+13,100))) for i in range(0,100,13)]
            rows = [row for shard in pool.map(heldout_shard,jobs) for row in shard]
            check_rows(rows)
            records[step] = rows
    verify_final(records[1000000],load(folder/'practice.json'))
    examples = []
    # For consecutive checkpoints, trace the first serve that lost or gained each event
    for a,b in zip(STEPS,STEPS[1:]):
        for field in ('direct','opening_contact'):  # direct shots and first touches
            for label,indices in zip(('lost','gained'),changes(records[a],records[b],field)):
                if not indices:  # nothing changed this way
                    continue
                i = indices[0]
                pair = {}
                for step in (a,b):  # replay that serve with tracing at both checkpoints
                    agent,cfg = load_agent(paths[step])
                    row, = evaluate_suite(agent,cfg,SERVE_TEST,True,[i],traces=True)
                    if row['counts'] != records[step][i]['counts']:  # traced replay must match
                        raise ValueError('Trace replay diverged')
                    pair[step] = row
                examples.append(dict(field=field,change=label,pair=pair))
    write(root/arm/str(seed)/'traces.json',examples)
    write(root/arm/str(seed)/'replay.json',dict(arm=arm,seed=seed,verified=True,hashes=hashes,records=records))


def report_retention(root):
    """Tabulate serve skills per checkpoint, count lost/gained serves, and suggest the next experiment."""
    lines =['# Serve retention', '', 'Each checkpoint faced the same 100 serves. All six final replays reproduced the original event counts.', '',
             '| Seed | Arm | Steps | Touched | Crossed after touch | Direct shots | Goals (bank) | Paddle m/s at touch | Arrival s at touch |',
             '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    paired = ['','| Seed | Arm | Steps | Touched serves lost / gained | Direct-shot serves lost / gained |',
              '|---:|---|---|---:|---:|']
    summary = {}
    # Every seed and arm, from its verified replay
    for seed in SEEDS:
        for arm in ARMS:  # control and curriculum
            result = load(root/arm/str(seed)/'replay.json')
            if not result['verified'] or result['arm']!=arm or result['seed']!=seed:  # wrong or unverified replay
                raise ValueError('Invalid replay report')
            rows = {int(k):v for k,v in result['records'].items()}
            # One table row per checkpoint
            for step in STEPS:
                check_rows(rows[step])
                c = totals(rows[step])
                summary[arm,seed,step] = c
                def avg(key,n):
                    """Per-event average, or a dash when no events occurred."""
                    return f'{c[key]/c[n]:.3f}' if c[n] else '—'
                lines.append(f"| {seed} | {arm} | {step:,} | {c['opening_contact']} | {c['opening_crossing']} | {c['direct']} | {c['goals']} ({c['bank_goals']}) | {avg('first_paddle_speed_sum','opening_contact')} | {avg('first_arrival_sum','timed_first_contacts')} |")
            # Serves lost and gained between every pair of checkpoints
            for a,b in combinations(STEPS,2):
                metrics = [' / '.join(str(len(v)) for v in changes(rows[a],rows[b],field)) for field in ('opening_contact','direct')]
                paired.append(f"| {seed} | {arm} | {a:,} → {b:,} | {' | '.join(metrics)} |")
    def fade(arm,seed,key):
        """Drop in an event count from 486,400 steps to the final checkpoint."""
        return summary[arm,seed,486400][key]-summary[arm,seed,1000000][key]
    def qualifies(key,minimum):
        """True if the curriculum faded by at least minimum, and more than control, on 2+ seeds."""
        return sum(fade('curriculum',s,key)>=minimum and fade('curriculum',s,key)>fade('control',s,key) for s in SEEDS)>=2
    # Pick the conclusion from the strongest evidence of skill fading
    if qualifies('direct',5):
        conclusion = 'Direct shots faded. Test retaining 20% serve-practice starts in the final half.'
    elif qualifies('opening_contact',15):
        conclusion = 'Contact faded. Test a retained practice mix and track contact and shot accuracy separately.'
    elif sum(all(summary['curriculum',s,t]['direct']<5 for t in STEPS[:2]) for s in SEEDS)>=2:
        conclusion = 'Direct shots were rare at both intermediate checkpoints. Evaluate frozen policies on open-goal serves.'
    else:
        conclusion = 'Mixed evidence. Replay intervening checkpoints around the largest change before selecting training.'
    (root/'report.md').write_text('\n'.join(lines+paired+['',conclusion])+'\n')

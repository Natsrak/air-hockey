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
    keys = [(r['seed'], r['side']) for r in rows]
    expected = [(SERVE_TEST+i//2, ('left','right')[i%2]) for i in range(100)]
    if keys != expected:
        raise ValueError('Missing, duplicate, or misordered serve keys')


def verify_final(rows, reference):
    check_rows(rows)
    check_rows(reference)
    for a,b in zip(rows, reference):
        x,y = a['counts'], b['counts']
        if x.keys() != y.keys() or any(
            not math.isclose(v,y[k],rel_tol=1e-9,abs_tol=1e-10) if k.endswith('_sum') else v != y[k]
            for k,v in x.items()
        ):
            raise ValueError(f"Final checkpoint differs at {a['seed']} {a['side']}")


def changes(old, new, field):
    lost, gained = [], []
    for i,(a,b) in enumerate(zip(old,new,strict=True)):
        before,after = (r['counts'].get(field,0)>0 for r in (a,b))
        if before and not after:
            lost.append(i)
        if after and not before:
            gained.append(i)
    return lost,gained


def replay(root, source, index):
    arm,seed = ARMS[index//3],SEEDS[index%3]
    folder = source/arm/str(seed)
    summary, = folder.glob('*/summary.json')
    paths, records, hashes = {}, {}, {}
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn')) as pool:
        for step in STEPS:
            filename = 'latest.pt' if step==1000000 else f'step_{step:09d}.pt'
            path = summary.parent/'checkpoints'/filename
            state = torch.load(path,map_location='cpu',weights_only=False)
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
    for a,b in zip(STEPS,STEPS[1:]):
        for field in ('direct','opening_contact'):
            for label,indices in zip(('lost','gained'),changes(records[a],records[b],field)):
                if not indices:
                    continue
                i = indices[0]
                pair = {}
                for step in (a,b):
                    agent,cfg = load_agent(paths[step])
                    row, = evaluate_suite(agent,cfg,SERVE_TEST,True,[i],traces=True)
                    if row['counts'] != records[step][i]['counts']:
                        raise ValueError('Trace replay diverged')
                    pair[step] = row
                examples.append(dict(field=field,change=label,pair=pair))
    write(root/arm/str(seed)/'traces.json',examples)
    write(root/arm/str(seed)/'replay.json',dict(arm=arm,seed=seed,verified=True,hashes=hashes,records=records))


def report_retention(root):
    lines = ['# Serve retention', '', 'Each checkpoint faced the same 100 serves. All six final replays reproduced the original event counts.', '',
             '| Seed | Arm | Steps | Touched | Crossed after touch | Direct shots | Goals (bank) | Paddle m/s at touch | Arrival s at touch |',
             '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    paired = ['','| Seed | Arm | Steps | Touched serves lost / gained | Direct-shot serves lost / gained |',
              '|---:|---|---|---:|---:|']
    summary = {}
    for seed in SEEDS:
        for arm in ARMS:
            result = load(root/arm/str(seed)/'replay.json')
            if not result['verified'] or result['arm']!=arm or result['seed']!=seed:
                raise ValueError('Invalid replay report')
            rows = {int(k):v for k,v in result['records'].items()}
            for step in STEPS:
                check_rows(rows[step])
                c = totals(rows[step])
                summary[arm,seed,step] = c
                def avg(key,n):
                    return f'{c[key]/c[n]:.3f}' if c[n] else '—'
                lines.append(f"| {seed} | {arm} | {step:,} | {c['opening_contact']} | {c['opening_crossing']} | {c['direct']} | {c['goals']} ({c['bank_goals']}) | {avg('first_paddle_speed_sum','opening_contact')} | {avg('first_arrival_sum','timed_first_contacts')} |")
            for a,b in combinations(STEPS,2):
                metrics = [' / '.join(str(len(v)) for v in changes(rows[a],rows[b],field)) for field in ('opening_contact','direct')]
                paired.append(f"| {seed} | {arm} | {a:,} → {b:,} | {' | '.join(metrics)} |")
    def fade(arm,seed,key):
        return summary[arm,seed,486400][key]-summary[arm,seed,1000000][key]
    def qualifies(key,minimum):
        return sum(fade('curriculum',s,key)>=minimum and fade('curriculum',s,key)>fade('control',s,key) for s in SEEDS)>=2
    if qualifies('direct',5):
        conclusion = 'Direct shots faded. Test retaining 20% serve-practice starts in the final half.'
    elif qualifies('opening_contact',15):
        conclusion = 'Contact faded. Test a retained practice mix and track contact and shot accuracy separately.'
    elif sum(all(summary['curriculum',s,t]['direct']<5 for t in STEPS[:2]) for s in SEEDS)>=2:
        conclusion = 'Direct shots were rare at both intermediate checkpoints. Evaluate frozen policies on open-goal serves.'
    else:
        conclusion = 'Mixed evidence. Replay intervening checkpoints around the largest change before selecting training.'
    (root/'report.md').write_text('\n'.join(lines+paired+['',conclusion])+'\n')

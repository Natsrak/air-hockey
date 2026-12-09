# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Paired continuations from the 486,400-step serve curriculum checkpoints."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import multiprocessing as mp

import torch

from .serve_timing_study import SEEDS, evaluate_suite, totals
from .timed_reward_study import load, write
from decision_making.rl.evaluate import load_agent
from decision_making.rl.train_ppo import train

PARENT = 486400
FINAL = 1000000
# Independent of earlier practice, live-test, and periodic development suites.
SUITES = {'practice': (811203000,100),'original': (811204000,300),'stronger': (811205000,100)}
ARMS = ('original_schedule','retained_practice')


def branch(parent, destination, seed, probability):
    """Copy a 486,400-step parent checkpoint with only its late-practice probability changed."""
    state = torch.load(parent,map_location='cpu',weights_only=False)
    cfg = deepcopy(state['config'])
    kw = cfg['environment_kwargs']
    # Parent must be the expected serve-curriculum checkpoint; arm is 0 or 0.2
    if (state['environment_steps'] != PARENT or cfg['seed'] != seed or not kw.get('serve_curriculum')
            or kw.get('late_practice_probability',0.) != 0 or cfg['training']['total_steps'] != FINAL
            or cfg['execution'] != dict(rollout_workers=4,evaluation_workers=8)
            or probability not in (0.,.2)):
        raise ValueError('Unexpected checkpoint or continuation conditions')
    kw['late_practice_probability'] = probability
    # Only the config field changes. Keep the source checkpoint immutable and
    # use the ordinary strict resume loader on the derived artifact.
    state['config'] = cfg
    destination.parent.mkdir(parents=True,exist_ok=True)
    tmp = destination.with_suffix('.tmp')
    torch.save(state,tmp)
    tmp.replace(destination)
    return cfg


def shard(job):
    """Evaluate one slice of a suite's episodes in a worker process."""
    path,suite,indices = job
    torch.set_num_threads(1)
    agent,cfg = load_agent(path)
    # Stronger suite: opponent 25% faster and quicker to accelerate
    if suite == 'stronger':
        for key in ('opponent_speed','opponent_acceleration'):
            cfg['environment_kwargs'][key] *= 1.25
    return evaluate_suite(agent,cfg,SUITES[suite][0],suite=='practice',indices)


def run(root,source,index):
    """Run one arm/seed continuation (index 0-5) to 1M steps and evaluate its checkpoints."""
    seed = SEEDS[index%3]
    arm = ARMS[index//3]
    folder = root/arm/str(seed)
    parent, = (source/'curriculum'/str(seed)).glob('*/checkpoints/step_000486400.pt')
    derived = folder/'branch.pt'
    cfg = branch(parent,derived,seed,(0.,.2)[index//3])
    write(folder/'provenance.json',dict(parent=str(parent.resolve()),sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
                                        seed=seed,suites=SUITES,late_probability=cfg['environment_kwargs']['late_practice_probability']))
    summaries = list(folder.glob('*/summary.json'))
    # Reuse a finished continuation; otherwise train it
    if summaries:
        summary, = summaries
        run_dir = summary.parent
    else:
        run_dir = train(cfg,resume=derived,output_root=folder,checkpoint_steps=(750000,))
    summary = load(run_dir/'summary.json')
    # Continuation must cover exactly the remaining transition budget
    if (summary['session_environment_steps'] != FINAL-PARENT
            or sum(c['transitions'] for c in summary['episode_modes'].values()) != FINAL-PARENT
            or sum(c['transitions'] for c in summary['late_episode_modes'].values()) != 500000):
        raise ValueError('Continuation transition budget mismatch')
    rollout = cfg['ppo']['rollout_steps']
    mid = PARENT+((750000-PARENT+rollout-1)//rollout)*rollout
    stages = [('parent',parent),('midpoint',run_dir/'checkpoints'/f'step_{mid:09d}.pt'),('final',run_dir/'checkpoints/latest.pt')]
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn')) as pool:
        # Evaluate parent, midpoint and final checkpoints on each suite
        for stage,path in stages:
            for suite,(start,n) in SUITES.items():
                # Only the final checkpoint plays the match suites
                if stage != 'final' and suite != 'practice':
                    continue
                output = folder/f'{stage}_{suite}.json'
                # Already evaluated
                if output.exists():
                    continue
                width = (n+7)//8
                jobs = [(path,suite,range(i,min(i+width,n))) for i in range(0,n,width)]
                rows = [r for chunk in pool.map(shard,jobs) for r in chunk]
                sides = ('left','right') if suite=='practice' else ('robot','opponent')
                # Every seed and side must be present, in order
                if [(r['seed'],r['side']) for r in rows] != [(start+i//2,sides[i%2]) for i in range(n)]:
                    raise ValueError('Incomplete evaluation suite')
                write(output,rows)


def report(root):
    """Write the late-practice tables and the advance decision for retained practice."""
    practice = ['| Seed | Schedule | Checkpoint | Touches | Crossings | Direct shots | Goals | Paddle m/s at contact |',
                '|---:|---|---|---:|---:|---:|---:|---:|']
    matches = ['| Seed | Schedule | Opponent | Games | Goals for / against | Wins | Incoming touches / deliveries | Goals on opening robot serve |',
               '|---:|---|---|---:|---:|---:|---:|---:|']
    usage = ['| Seed | Schedule | Late practice starts / all starts | Late practice transitions / 500,000 |',
             '|---:|---|---:|---:|']
    scores = {}
    gains = []
    # Tabulate each seed's two arms
    for seed in SEEDS:
        parent_counts = None
        for arm in ARMS:
            folder = root/arm/str(seed)
            summary, = folder.glob('*/summary.json')
            counts = load(summary)['late_episode_modes']
            starts = sum(mode['attempts'] for mode in counts.values())
            usage.append(f"| {seed} | {arm} | {counts['practice']['attempts']}/{starts} | {counts['practice']['transitions']} |")
            # Practice-suite counts at each checkpoint
            for stage in ('parent','midpoint','final'):
                rows = load(folder/f'{stage}_practice.json')
                c = totals(rows)
                # Both arms share a parent, so its outcomes must match
                if stage=='parent':
                    identity = [(r['seed'],r['side'],r['counts'].get('direct',0),r['counts']['goals'],r['counts'].get('opening_contact',0)) for r in rows]
                    if parent_counts is not None and parent_counts != identity:
                        raise ValueError('Parent practice outcomes differ between paired runs')
                    parent_counts = identity
                speed = f"{c['first_paddle_speed_sum']/c['opening_contact']:.3f}" if c['opening_contact'] else '—'
                practice.append(f"| {seed} | {arm} | {stage} | {c['opening_contact']} | {c['opening_crossing']} | {c['direct']} | {c['goals']} | {speed} |")
                # Keep final practice totals for scoring
                if stage=='final':
                    scores[seed,arm,'practice'] = c
            # Final checkpoint's match results against both opponents
            for suite in ('original','stronger'):
                rows = load(folder/f'final_{suite}.json')
                c = totals(rows)
                o = totals(rows,'opponent')
                c['incoming'],c['delivered'] = o['opening_contact'],o['opening_opportunity']
                scores[seed,arm,suite] = c
                openings = sum(r['opening_robot_goal'] for r in rows)
                matches.append(f"| {seed} | {arm} | {suite} | {c['games']} | {c['goals']} / {c['conceded']} | {c['wins']} | {c['incoming']}/{c['delivered']} | {openings} |")
        gains.append(scores[seed,ARMS[1],'original']['goals'] > scores[seed,ARMS[0],'original']['goals'])
    from collections import Counter
    base,ret = [sum((scores[s,arm,'original'] for s in SEEDS),Counter()) for arm in ARMS]
    delta = ret['incoming']/ret['delivered']-base['incoming']/base['delivered']
    advance = sum(gains)>=2 and ret['goals']>base['goals'] and ret['wins']>=base['wins'] and delta>=-.05-1e-10
    write(root/'decision.json',dict(advance=advance,improved_seeds=sum(gains),incoming_rate_difference=delta))
    lines = ['# Late serve practice', '', f'Advance retained practice: {advance}. Original-opponent scoring improved for {sum(gains)}/3 seeds. Pooled incoming-contact difference: {delta:+.1%}.',
             '',*matches,'','Practice counts per 100 serves.','',*practice,'',*usage]
    (root/'report.md').write_text('\n'.join(lines)+'\n')

# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Paired, opponent-aware timed match reward study. All suites use both servers per seed."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from decision_making.rl.evaluate import load_agent
from decision_making.rl.match_events import MatchEvents
from decision_making.rl.train_ppo import make_env, train

SUITES = {'baseline': 631200000, 'development': 631201000, 'transfer': 631202000}
SERVERS = ('robot', 'opponent')
SEEDS = (501, 502, 503)
ARMS = ((.5, 0.), (0., 0.), (.5, .1), (0., .1))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def load(path):
    return json.loads(path.read_text())


def episode(agent, env, seed, server):
    obs, _ = env.reset(seed=seed, options={'server': server})
    digest = hashlib.sha256()
    while True:
        action = agent.predict(obs)
        digest.update(np.asarray(action).tobytes())
        obs, _, _, done, info = env.step(action)
        if done:
            return info, digest.hexdigest()


def measure(path, suite, variant=False, pairs=50):
    agent, cfg = load_agent(path)
    if cfg['interface_version'] != 6 or cfg.get('observation_schema') != 'opponent_position_v1':
        raise ValueError('Expected the opponent-aware timed policy')
    if variant:
        # Unseen stronger scripted opponent. Preserve the robot and sensing.
        cfg['environment_kwargs']['opponent_speed'] *= 1.25
        cfg['environment_kwargs']['opponent_acceleration'] *= 1.25
    env = make_env(cfg)
    env.events = MatchEvents(env, traces=suite == 'baseline')
    sample = {}
    by_server = {}
    try:
        for server in SERVERS:
            total = Counter()
            for offset in range(pairs):
                seed = SUITES[suite] + offset
                info, digest = episode(agent, env, seed, server)
                counts = env.events.count.copy()
                counts.update(games=1, goals=info['goals_scored'], conceded=info['goals_conceded'],
                              wins=int(info['outcome']=='win'), draws=int(info['outcome']=='draw'),
                              rejected=info['rejected_commands'], commands=info['command_count'])
                total.update(counts)
                if suite == 'baseline':
                    for kind, trace in env.events.samples.items():
                        sample.setdefault(server+'_'+kind, dict(seed=seed, frames=trace))
                    if offset == 0:
                        plain = make_env(cfg)
                        try:
                            check, other = episode(agent, plain, seed, server)
                            if other != digest or check['score'] != info['score']:
                                raise RuntimeError('Instrumented replay diverged')
                        finally:
                            plain.close()
            by_server[server] = dict(total)
    finally:
        env.close()
    return dict(checkpoint=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                suite=suite, variant=variant, by_server=by_server, traces=sample)


def choose_event(reports):
    def ratio(counts, top, bottom):
        return counts.get(top, 0)/counts[bottom] if counts.get(bottom) else None
    for server in SERVERS:
        rates = [ratio(r['by_server'][server], 'opening_contact', 'opening_opportunity') for r in reports]
        if sum(v is not None and v < .5 for v in rates) >= 2:
            return 'contact'
    both_sides = 0
    for report in reports:
        rates = [ratio(report['by_server'][side], 'opening_crossing', 'opening_contact') for side in SERVERS]
        both_sides += all(v is not None and v >= .5 for v in rates)
    return 'direct' if both_sides >= 2 else 'crossing'


def arm_name(cost, weight):
    return f'cost{cost:g}_bonus{weight:g}'


def diagnose(root, index):
    result = measure(root/'baseline'/f'actor_{index}.pt', 'baseline')
    write(root/'diagnosis'/f'actor_{index}.json', result)


def prepare(root):
    reports = [load(root/'diagnosis'/f'actor_{i}.json') for i in range(3)]
    expected = load(root/'baseline'/'pool.json')['selected']
    for i, (r, actor) in enumerate(zip(reports, expected, strict=True)):
        if r['sha256'] != actor['checkpoint_sha256'] or any(r['by_server'][s]['games'] != 50 for s in SERVERS):
            raise ValueError(f'Incomplete or mismatched baseline actor {i}')
    event = choose_event(reports)
    _, config = load_agent(root/'baseline'/'actor_0.pt')
    spec = dict(event=event, source_hashes=[r['sha256'] for r in reports], config=config)
    write(root/'study.json', spec)
    lines = ['# Opening possession diagnosis', '',
             '| Actor | Server | Games | Delivered opportunities | Touched | Crossed after touch | Goals for / against | Early replacements / comparable commands |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for i, report in enumerate(reports):
        for side, c in report['by_server'].items():
            lines.append(f"| {i} | {side} | {c['games']} | {c.get('opening_opportunity',0)} | {c.get('opening_contact',0)} | {c.get('opening_crossing',0)} | {c['goals']} / {c['conceded']} | {c.get('replaced_early',0)} / {c.get('comparable_commands',0)} |")
    lines.extend(['', '| Actor | Crossings | Direct | Opponent saves | End wall / wide | Shot goals | Bank goals | Mean contact speed (m/s) |', '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for i, report in enumerate(reports):
        c = Counter()
        for side in report['by_server'].values():
            c.update(side)
        speed = f"{c['contact_speed_sum']/c['contacts']:.3f}" if c['contacts'] else 'n/a'
        lines.append(f"| {i} | {c['crossing']} | {c['direct']} | {c['opponent_save']} | {c['end_wall_or_wide']} | {c['shot_goal']} | {c['bank_goals']} | {speed} |")
    lines.extend(['', f'Selected reward event: **{event}**.', '',
                  'Per-actor JSON files include physics-step trace windows, full-game event counts, and checkpoint hashes.'])
    (root/'diagnosis'/'report.md').write_text('\n'.join(lines)+'\n')


def treatment(root, index, sweep):
    spec = load(root/'study.json')
    arms = ARMS
    if sweep:
        cost = load(root/'screen.json')['sweep_cost']
        if cost is None:
            return
        arms = [(cost, .03), (cost, .30)]
    cost, weight = arms[index//3]
    seed = SEEDS[index%3]
    folder = root/'arms'/arm_name(cost, weight)/str(seed)
    if (folder/'development.json').exists():
        return
    cfg = deepcopy(spec['config'])
    cfg['seed'] = seed
    cfg['training'].update(total_steps=1000000, evaluation_seed_start=SUITES['development']+100)
    cfg['curriculum']['reference_steps'] = cfg['training']['total_steps']
    cfg['environment_kwargs']['rejection_penalty_per_second'] = cost
    if weight:
        cfg['environment_kwargs']['shaping'] = dict(event=spec['event'], weight=weight, steps=1000000)
    finished = sorted(folder.glob('*/summary.json'))
    if finished:
        run = finished[-1].parent
    else:
        run = train(cfg, output_root=folder)
    report = measure(run/'checkpoints'/'latest.pt', 'development')
    write(folder/'development.json', report)


def metrics(report, event):
    c = Counter()
    for side in report['by_server'].values():
        c.update(side)
    return dict(win=c['wins']/c['games'], difference=(c['goals']-c['conceded'])/c['games'],
                goals=c['goals']/c['games'], conceded=c['conceded']/c['games'],
                behavior=c[event]/c['games'], rejected=c['rejected']/c['commands'])


def screen(root, final):
    event = load(root/'study.json')['event']
    arms = list(ARMS)
    if final:
        cost = load(root/'screen.json')['sweep_cost']
        if cost is not None:
            arms.extend([(cost,.03),(cost,.30)])
    scores = {}
    for cost, weight in arms:
        key = arm_name(cost, weight)
        scores[key] = [metrics(load(root/'arms'/key/str(seed)/'development.json'),event) for seed in SEEDS]
    def rank(key):
        return tuple(mean(x[k] for x in scores[key]) for k in ('win','difference'))
    ordered = sorted(scores, key=rank, reverse=True)
    eligible = []
    for cost in (.5, 0.):
        base, shaped = (arm_name(cost, weight) for weight in (0.,.1))
        improved = sum(a['goals'] > b['goals'] and a['behavior'] > b['behavior']
                       for a,b in zip(scores[shaped],scores[base]))
        if improved >= 2 and rank(shaped)[0] >= rank(base)[0]:
            eligible.append(cost)
    result = dict(seed_order=SEEDS, scores=scores, ranking=ordered, winner=ordered[0],
                  sweep_cost=max(eligible,key=lambda cost: rank(arm_name(cost,.1))) if eligible else None)
    write(root/('selection.json' if final else 'screen.json'),result)


def transfer(root, index):
    winner = load(root/'selection.json')['winner']
    arm = (arm_name(.5,0.),winner)[index//3]
    if index >= 3 and arm == arm_name(.5,0.):
        return
    seed = SEEDS[index%3]
    dev = load(root/'arms'/arm/str(seed)/'development.json')
    for variant in (False,True):
        out = root/'transfer'/arm/str(seed)/('stronger.json' if variant else 'original.json')
        if not out.exists():
            write(out,measure(Path(dev['checkpoint']), 'transfer', variant))


def finish(root):
    spec = load(root/'study.json')
    selection = load(root/'selection.json')
    lines = ['# Held-out match results', '', 'Selected recipe: '+selection['winner'], '',
             '| Arm | Seed | Opponent | Wins / games | Goal difference / game | Goals for / against | Target events / game | Rejected commands |',
             '|---|---:|---|---:|---:|---:|---:|---:|']
    for arm in dict.fromkeys([arm_name(.5,0.),selection['winner']]):
        for seed in SEEDS:
            for opponent in ('original','stronger'):
                path = root/'transfer'/arm/str(seed)/(opponent+'.json')
                report = load(path)
                m = metrics(report,spec['event'])
                c = Counter()
                for side in report['by_server'].values():
                    c.update(side)
                lines.append(f"| {arm} | {seed} | {opponent} | {c['wins']} / {c['games']} | {m['difference']:.3f} | {c['goals']} / {c['conceded']} | {m['behavior']:.3f} | {m['rejected']:.2%} |")
    (root/'transfer'/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('stage',choices=('diagnose','prepare','train','screen','sweep','select','transfer','finish'))
    parser.add_argument('index',type=int,nargs='?',default=0)
    a = parser.parse_args()
    torch.set_num_threads(1)
    root = a.root.resolve()
    if a.stage == 'diagnose':
        diagnose(root,a.index)
    elif a.stage == 'prepare':
        prepare(root)
    elif a.stage in ('train','sweep'):
        treatment(root,a.index,a.stage=='sweep')
    elif a.stage == 'finish':
        finish(root)
    elif a.stage == 'transfer':
        transfer(root,a.index)
    else:
        screen(root,a.stage=='select')


if __name__ == '__main__':
    main()

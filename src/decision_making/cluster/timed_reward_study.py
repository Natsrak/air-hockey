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
    """Write JSON atomically through a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def load(path):
    """Read a JSON file."""
    return json.loads(path.read_text())


def episode(agent, env, seed, server):
    """Play one game from a server and return its final info and a hash of every action."""
    obs, _ = env.reset(seed=seed, options={'server': server})
    digest = hashlib.sha256()
    # Step until the game ends
    while True:
        action = agent.predict(obs)
        digest.update(np.asarray(action).tobytes())
        obs, _, _, done, info = env.step(action)
        if done:  # game over
            return info, digest.hexdigest()


def measure(path, suite, variant=False, pairs=50):
    """Play 50 seeds from each server and total the match events; the baseline suite also keeps traces and checks replay."""
    agent, cfg = load_agent(path)
    if cfg['interface_version'] != 6 or cfg.get('observation_schema') != 'opponent_position_v1':  # only the timed, opponent-aware interface is supported
        raise ValueError('Expected the opponent-aware timed policy')
    if variant:  # stronger-opponent variant
        # Unseen stronger scripted opponent. Preserve the robot and sensing.
        cfg['environment_kwargs']['opponent_speed'] *= 1.25
        cfg['environment_kwargs']['opponent_acceleration'] *= 1.25
    env = make_env(cfg)
    env.events = MatchEvents(env, traces=suite == 'baseline')
    sample = {}
    by_server = {}
    try:
        # Each server, then each paired seed
        for server in SERVERS:
            total = Counter()
            for offset in range(pairs):  # each seed
                seed = SUITES[suite] + offset
                info, digest = episode(agent, env, seed, server)
                counts = env.events.count.copy()
                counts.update(games=1, goals=info['goals_scored'], conceded=info['goals_conceded'],
                              wins=int(info['outcome']=='win'), draws=int(info['outcome']=='draw'),
                              rejected=info['rejected_commands'], commands=info['command_count'])
                total.update(counts)
                # Baseline: keep one trace per event type and check the first seed against an uninstrumented replay
                if suite == 'baseline':
                    for kind, trace in env.events.samples.items():  # first trace of each event
                        sample.setdefault(server+'_'+kind, dict(seed=seed, frames=trace))
                    if offset == 0:  # first seed only
                        plain = make_env(cfg)
                        try:
                            check, other = episode(agent, plain, seed, server)
                            if other != digest or check['score'] != info['score']:  # actions or score differ
                                raise RuntimeError('Instrumented replay diverged')
                        finally:
                            plain.close()
            by_server[server] = dict(total)
    finally:
        env.close()
    return dict(checkpoint=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                suite=suite, variant=variant, by_server=by_server, traces=sample)


def choose_event(reports):
    """Pick the event to reward: contact if touches are rare, else direct shots or crossings."""
    def ratio(counts, top, bottom):
        """Ratio of two counts, or None when the denominator is missing or zero."""
        return counts.get(top, 0)/counts[bottom] if counts.get(bottom) else None
    # Contact is the weak point if 2+ actors touch under half of openings on either side
    for server in SERVERS:
        rates = [ratio(r['by_server'][server], 'opening_contact', 'opening_opportunity') for r in reports]
        if sum(v is not None and v < .5 for v in rates) >= 2:  # two or more actors below 50%
            return 'contact'
    both_sides = 0
    # Count actors that cross after most touches on both sides
    for report in reports:
        rates = [ratio(report['by_server'][side], 'opening_crossing', 'opening_contact') for side in SERVERS]
        both_sides += all(v is not None and v >= .5 for v in rates)
    return 'direct' if both_sides >= 2 else 'crossing'


def arm_name(cost, weight):
    """Directory name for a rejection cost and shaping weight."""
    return f'cost{cost:g}_bonus{weight:g}'


def diagnose(root, index):
    """Measure one baseline actor on the baseline suite (one array task)."""
    result = measure(root/'baseline'/f'actor_{index}.pt', 'baseline')
    write(root/'diagnosis'/f'actor_{index}.json', result)


def prepare(root):
    """Check all baseline diagnoses, choose the reward event, and write the study spec and diagnosis report."""
    reports = [load(root/'diagnosis'/f'actor_{i}.json') for i in range(3)]
    expected = load(root/'baseline'/'pool.json')['selected']
    # Each diagnosis must match its pool checkpoint and cover 50 games per server
    for i, (r, actor) in enumerate(zip(reports, expected, strict=True)):
        if r['sha256'] != actor['checkpoint_sha256'] or any(r['by_server'][s]['games'] != 50 for s in SERVERS):  # wrong checkpoint or incomplete
            raise ValueError(f'Incomplete or mismatched baseline actor {i}')
    event = choose_event(reports)
    _, config = load_agent(root/'baseline'/'actor_0.pt')
    spec = dict(event=event, source_hashes=[r['sha256'] for r in reports], config=config)
    write(root/'study.json', spec)
    lines = ['# Opening possession diagnosis', '',
             '| Actor | Server | Games | Delivered opportunities | Touched | Crossed after touch | Goals for / against | Early replacements / comparable commands |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    # Possession table, one row per actor and server
    for i, report in enumerate(reports):
        for side, c in report['by_server'].items():  # each server side
            lines.append(f"| {i} | {side} | {c['games']} | {c.get('opening_opportunity',0)} | {c.get('opening_contact',0)} | {c.get('opening_crossing',0)} | {c['goals']} / {c['conceded']} | {c.get('replaced_early',0)} / {c.get('comparable_commands',0)} |")
    lines.extend(['', '| Actor | Crossings | Direct | Opponent saves | End wall / wide | Shot goals | Bank goals | Mean contact speed (m/s) |', '|---|---:|---:|---:|---:|---:|---:|---:|'])
    # Shot outcome table, totals per actor
    for i, report in enumerate(reports):
        c = Counter()
        for side in report['by_server'].values():  # pool both servers
            c.update(side)
        speed = f"{c['contact_speed_sum']/c['contacts']:.3f}" if c['contacts'] else 'n/a'
        lines.append(f"| {i} | {c['crossing']} | {c['direct']} | {c['opponent_save']} | {c['end_wall_or_wide']} | {c['shot_goal']} | {c['bank_goals']} | {speed} |")
    lines.extend(['', f'Selected reward event: **{event}**.', '',
                  'Per-actor JSON files include physics-step trace windows, full-game event counts, and checkpoint hashes.'])
    (root/'diagnosis'/'report.md').write_text('\n'.join(lines)+'\n')


def treatment(root, index, sweep):
    """Train one arm and seed (or a cost sweep arm) and measure it on the development suite."""
    spec = load(root/'study.json')
    arms = ARMS
    # Sweep stage: try two more weights at the cost chosen by the screen
    if sweep:
        cost = load(root/'screen.json')['sweep_cost']
        if cost is None:  # no cost qualified for a sweep
            return
        arms = [(cost, .03), (cost, .30)]
    cost, weight = arms[index//3]
    seed = SEEDS[index%3]
    folder = root/'arms'/arm_name(cost, weight)/str(seed)
    if (folder/'development.json').exists():  # already measured
        return
    cfg = deepcopy(spec['config'])
    cfg['seed'] = seed
    cfg['training'].update(total_steps=1000000, evaluation_seed_start=SUITES['development']+100)
    cfg['curriculum']['reference_steps'] = cfg['training']['total_steps']
    cfg['environment_kwargs']['rejection_penalty_per_second'] = cost
    if weight:  # shaped arms reward the chosen event
        cfg['environment_kwargs']['shaping'] = dict(event=spec['event'], weight=weight, steps=1000000)
    # Reuse a finished training run if there is one
    finished = sorted(folder.glob('*/summary.json'))
    if finished:
        run = finished[-1].parent
    else:
        run = train(cfg, output_root=folder)
    report = measure(run/'checkpoints'/'latest.pt', 'development')
    write(folder/'development.json', report)


def metrics(report, event):
    """Per-game rates for wins, goals, the target event and rejected commands."""
    c = Counter()
    for side in report['by_server'].values():  # pool both servers
        c.update(side)
    return dict(win=c['wins']/c['games'], difference=(c['goals']-c['conceded'])/c['games'],
                goals=c['goals']/c['games'], conceded=c['conceded']/c['games'],
                behavior=c[event]/c['games'], rejected=c['rejected']/c['commands'])


def screen(root, final):
    """Rank arms by development wins and goal difference, and pick a rejection cost worth sweeping."""
    event = load(root/'study.json')['event']
    arms = list(ARMS)
    if final:  # final selection also includes any sweep arms
        cost = load(root/'screen.json')['sweep_cost']
        if cost is not None:  # a sweep was run
            arms.extend([(cost,.03),(cost,.30)])
    scores = {}
    # Development metrics for every arm and seed
    for cost, weight in arms:
        key = arm_name(cost, weight)
        scores[key] = [metrics(load(root/'arms'/key/str(seed)/'development.json'),event) for seed in SEEDS]
    def rank(key):
        """Mean win rate, then mean goal difference."""
        return tuple(mean(x[k] for x in scores[key]) for k in ('win','difference'))
    ordered = sorted(scores, key=rank, reverse=True)
    eligible = []
    # A cost qualifies if shaping beat no shaping on goals and behavior for 2+ seeds without losing wins
    for cost in (.5, 0.):
        base, shaped = (arm_name(cost, weight) for weight in (0.,.1))
        improved = sum(a['goals'] > b['goals'] and a['behavior'] > b['behavior']
                       for a,b in zip(scores[shaped],scores[base]))
        if improved >= 2 and rank(shaped)[0] >= rank(base)[0]:  # shaping helped and did not cost wins
            eligible.append(cost)
    result = dict(seed_order=SEEDS, scores=scores, ranking=ordered, winner=ordered[0],
                  sweep_cost=max(eligible,key=lambda cost: rank(arm_name(cost,.1))) if eligible else None)
    write(root/('selection.json' if final else 'screen.json'),result)


def transfer(root, index):
    """Evaluate the baseline arm or the winner on held-out original and stronger opponents (one array task)."""
    winner = load(root/'selection.json')['winner']
    arm = (arm_name(.5,0.),winner)[index//3]
    if index >= 3 and arm == arm_name(.5,0.):  # winner is the baseline; skip its duplicate tasks
        return
    seed = SEEDS[index%3]
    dev = load(root/'arms'/arm/str(seed)/'development.json')
    # Original and 25% stronger opponent
    for variant in (False,True):
        out = root/'transfer'/arm/str(seed)/('stronger.json' if variant else 'original.json')
        if not out.exists():  # not yet evaluated
            write(out,measure(Path(dev['checkpoint']), 'transfer', variant))


def finish(root):
    """Write the held-out results table for the baseline and winning arms."""
    spec = load(root/'study.json')
    selection = load(root/'selection.json')
    lines = ['# Held-out match results', '', 'Selected recipe: '+selection['winner'], '',
             '| Arm | Seed | Opponent | Wins / games | Goal difference / game | Goals for / against | Target events / game | Rejected commands |',
             '|---|---:|---|---:|---:|---:|---:|---:|']
    # Baseline and winner (once if the same), every seed and opponent
    for arm in dict.fromkeys([arm_name(.5,0.),selection['winner']]):
        for seed in SEEDS:  # each seed
            for opponent in ('original','stronger'):  # original and stronger
                path = root/'transfer'/arm/str(seed)/(opponent+'.json')
                report = load(path)
                m = metrics(report,spec['event'])
                c = Counter()
                for side in report['by_server'].values():  # pool both servers
                    c.update(side)
                lines.append(f"| {arm} | {seed} | {opponent} | {c['wins']} / {c['games']} | {m['difference']:.3f} | {c['goals']} / {c['conceded']} | {m['behavior']:.3f} | {m['rejected']:.2%} |")
    (root/'transfer'/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    """Dispatch one study stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('stage',choices=('diagnose','prepare','train','screen','sweep','select','transfer','finish'))
    parser.add_argument('index',type=int,nargs='?',default=0)
    a = parser.parse_args()
    torch.set_num_threads(1)
    root = a.root.resolve()
    # Route each stage to its function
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


# Run as a script
if __name__ == '__main__':
    main()

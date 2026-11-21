"""Build the paired experiment report from the frozen per-game rows."""
import argparse
from collections import Counter
from pathlib import Path

from .moving_defender import ARMS, SEEDS, SPEEDS, STEPS, SUITES
from .timed_reward_study import load, write
from .serve_timing_study import totals


def table(columns, rows):
    return ['| '+' | '.join(columns)+' |','|'+'---|'*len(columns),
            *['| '+' | '.join(map(str,r))+' |' for r in rows],'']


def suite(folder, name, n):
    rows = load(folder/f'{name}.json')
    start = SUITES[name.split('_')[0]][0]
    sides = ('robot','opponent') if name in ('original','stronger') else ('left','right')
    assert [(r['seed'],r['side']) for r in rows] == [(start+i//2,sides[i%2]) for i in range(n)]
    return rows


def matches(rows):
    c = totals(rows)
    incoming = totals(rows,'opponent')
    c.update(incoming=incoming['opening_contact'], deliveries=incoming['opening_opportunity'],
             serve_goals=sum(r['opening_robot_goal'] for r in rows))
    return c


def report(root):
    drills, development, games, modes, replay_notes = [], [], [], [], []
    scores = {}
    metrics = ('goals','opening_contact','opening_crossing','direct','opponent_save')
    for seed in SEEDS:
        parent = root/'parents'/str(seed)
        for speed in SPEEDS:
            c = totals(suite(parent,f'historical_{int(100*speed)}',100))
            drills.append([seed,f'{speed:.0%}',*[c[k] for k in metrics]])
        scores[seed,'parent','original'] = matches(suite(parent,'original',300))
        for arm in ARMS:
            folder = root/arm/str(seed)
            summary, = folder.glob('*/summary.json')
            usage = load(summary)['episode_modes']
            assert sum(m['transitions'] for m in usage.values())==245760
            modes.append([seed,arm,*[usage[m][k] for m in ('practice','live') for k in ('attempts','transitions')]])
            for step in STEPS:
                for pct in (0,100):
                    c = totals(suite(folder/str(step),f'development_{pct}',100))
                    development.append([seed,arm,step,pct,*[c[k] for k in metrics]])
            for name,n in [('original',300),('stronger',100)]:
                scores[seed,arm,name] = matches(suite(folder/str(STEPS[-1]),name,n))
        replay = load(parent/'matched_replays.json')
        saved = 0
        a,b = [suite(parent,f'historical_{pct}',100) for pct in (0,int(100*replay['speed']))]
        for i in replay['lost']:
            saved += bool(b[i]['counts'].get('opponent_save'))
        rep = replay['parent_pairs'][0]
        x,y = rep['pair']
        displaced = max(abs(z[5]-y['samples'][0][5]) for z in y['samples'])
        replay_notes.append(f"Seed {seed} lost {len(replay['lost'])} stationary goals and gained {len(replay['gained'])} at {replay['speed']:.0%} speed. The defender saved a crossing on {saved} of the lost keys. On key {y['seed']} ({y['side']}), its lateral displacement reached {displaced:.3f} m. [Matched trajectories](parents/{seed}/matched_replays.json)")
    def pool(arm):
        return sum((scores[s,arm,'original'] for s in SEEDS),Counter())
    base,treat,parent = [pool(a) for a in (*ARMS,'parent')]
    diff = treat['incoming']/treat['deliveries']-base['incoming']/base['deliveries']
    gains = sum(scores[s,'moving','original']['goals']>scores[s,'stationary','original']['goals'] for s in SEEDS)
    advance = gains>=2 and treat['goals']>base['goals'] and treat['wins']>=base['wins'] and abs(diff)<=.05+1e-10
    winner = max(SEEDS,key=lambda s:(scores[s,'parent','original']['goals'],scores[s,'parent','original']['wins'],-scores[s,'parent','original']['conceded']))
    decision = ('Advance moving-defender practice.' if advance else 'Moving-defender practice did not meet the advancement criteria.')
    if max(base['goals'],treat['goals']) < parent['goals']:
        decision += f' Retain the 256k parent for seed {winner} as the match candidate (goals, then wins, then fewest conceded).'
    for name in ('original','stronger'):
        for seed in SEEDS:
            for arm in (('parent',*ARMS) if name=='original' else ARMS):
                c=scores[seed,arm,name]
                games.append([name,seed,arm,c['games'],c['goals'],f"{c['goals']/c['games']:.3f}",c['conceded'],c['wins'],
                    f"{c['incoming']}/{c['deliveries']}",c['serve_goals']])
    header = ['Goals','Touches','Crossings','Projected direct shots','Saves']
    lines=['# Does moving-defender practice improve match scoring?','',decision,'',
           f"On 900 original-opponent matches per condition, the parents scored {parent['goals']} goals, stationary practice scored {base['goals']}, and moving practice scored {treat['goals']}. Treatment improved scoring in {gains}/3 pairs. Wins changed from {base['wins']}/900 to {treat['wins']}/900 and incoming contact changed by {100*diff:+.2f} percentage points.",'',
           '## Frozen parents on 100 matched serves per setting','',
           *table(['Seed','Defender speed',*header],drills),*replay_notes,'',
           '## Ordinary matches','',
           'Original-opponent rows use the same 150 robot openings and 150 opponent openings for every actor. The transfer opponent has 25% higher speed and acceleration over 100 separate matches. Incoming contact counts the first opponent delivery that enters the robot half on an opponent opening. Opening goals count robot-start matches where the robot scored the first goal.','',
           *table(['Opponent','Seed','Actor','Games','Goals','Goals/game','Conceded','Wins','Incoming touches/deliveries','Opening goals'],games),
           '## Phase checkpoints','',
           'Each row uses 100 development serves, balanced by initial defender side. Touches and crossings count opening opportunities. Direct shots project the puck into the goal mouth from midline velocity. Saves count opponent contact on a tracked crossing and can include shots projected wide.','',
           *table(['Seed','Arm','Total steps','Defender %',*header],development),
           '## Training exposure','',*table(['Seed','Arm','Drill starts','Drill transitions','Match starts','Match transitions'],modes),
           'Each fork restored the full 256,000-step checkpoint. Only the drill schedule and training endpoint changed. Live resets used the parent’s million-step difficulty schedule. Four rollout workers collected 245,760 transitions per actor. Phase checkpoints were fixed in advance. The periodic PPO evaluations, drill development suite, original matches, and faster-opponent matches used separate seed blocks.','']
    (root/'report.md').write_text('\n'.join(lines))
    write(root/'decision.json',dict(advance=advance,paired_improvements=gains,incoming_difference=diff,
                                    parent_goals=parent['goals'],stationary_goals=base['goals'],moving_goals=treat['goals']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    report(parser.parse_args().root)

"""Replay selected matched openings with decision-tick trajectories."""
import argparse
from pathlib import Path

import torch

from .moving_defender import SEEDS, SPEEDS, STEPS, SUITES
from .timed_reward_study import load, write
from decision_making.rl.evaluate import load_agent
from decision_making.rl.match_events import MatchEvents
from decision_making.rl.train_ppo import make_env


def opening(agent, cfg, seed, side, speed):
    env = make_env(cfg)
    env.events = MatchEvents(env)
    try:
        opts = (dict(server='robot') if speed is None else
                dict(serve_practice=True, defender_side=side, drill_speed=speed))
        obs, info = env.reset(seed=seed, options=opts)
        samples = []
        def sample(state):
            return [env.elapsed] + [state[k] for k in
                ('puck_x','puck_y','puck_vx','puck_vy','opponent_x','opponent_y','mallet_x','mallet_y')]
        samples.append(sample(info['state']))
        while env.elapsed < 5.-1e-9:
            obs, _, term, trunc, info = env.step(agent.predict(obs))
            samples.append(sample(info['goal_state'] if info.get('goal_state') else info['state']))
            if term or trunc or info['goal'] is not None:
                break
        return dict(seed=seed,side=side,speed=speed,counts=dict(env.events.count),
                    goal=info['goal'],samples=samples)
    finally:
        env.close()


def replay(root, seed):
    torch.set_num_threads(1)
    parent_dir = root/'parents'/str(seed)
    historical = [load(parent_dir/f'historical_{int(s*100)}.json') for s in SPEEDS]
    base = historical[0]
    # First reduction relative to stationary, otherwise the full-speed contrast.
    idx = next((i for i in range(1,4) if sum(r['counts']['goals'] for r in historical[i])
                < sum(r['counts']['goals'] for r in base)),3)
    speed = SPEEDS[idx]
    other = historical[idx]
    lost = [i for i,(a,b) in enumerate(zip(base,other)) if a['counts']['goals'] > b['counts']['goals']]
    gained = [i for i,(a,b) in enumerate(zip(base,other)) if a['counts']['goals'] < b['counts']['goals']]
    agent,cfg = load_agent(Path(load(parent_dir/'manifest.json')['parent']))
    pairs = []
    for label,i in [('lost',i) for i in lost[:2]] + [('gained',i) for i in gained[:1]] or [('example',0)]:
        r = base[i]
        pair = [opening(agent,cfg,r['seed'],r['side'],v) for v in (0.,speed)]
        for trace, expected in zip(pair,(r,other[i])):
            assert (trace['goal']=='opponent') == bool(expected['counts']['goals'])
        pairs.append(dict(change=label,index=i,pair=pair))
    output = dict(columns=['time','puck_x','puck_y','puck_vx','puck_vy','opponent_x','opponent_y','mallet_x','mallet_y'],
                  seed=seed,speed=speed,lost=lost,gained=gained,parent_pairs=pairs,final_pairs=[])
    for arm in ('stationary','moving'):
        folder = root/arm/str(seed)
        path, = folder.glob(f'*/checkpoints/step_{STEPS[-1]:09d}.pt')
        agent,cfg = load_agent(path)
        rows = load(folder/str(STEPS[-1])/'development_100.json')
        for i in dict.fromkeys([0,1,next((i for i,r in enumerate(rows) if r['counts']['goals']),0),
                                next((i for i,r in enumerate(rows) if r['counts'].get('direct')),1)]):
            r = rows[i]
            drill,match = [opening(agent,cfg,r['seed'],r['side'],v) for v in (1.,None)]
            assert drill['samples'][0][1:3] == match['samples'][0][1:3]
            assert (drill['goal']=='opponent') == bool(r['counts']['goals'])
            output['final_pairs'].append(dict(arm=arm,index=i,drill=drill,match=match))
    write(parent_dir/'matched_replays.json',output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('index',type=int)
    args=parser.parse_args()
    replay(args.root,SEEDS[args.index])

"""Read-only checkpoint replay; instrumentation delegates to the original command."""
import argparse, copy, json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from decision_making.rl.evaluate import load_agent, _episode
from decision_making.rl.train_ppo import make_env
from decision_making.cluster.pool import schedule

def diagnose(path):
    torch.set_num_threads(1)
    agent, config = load_agent(path)
    config['execution']['evaluation_workers'] = 1
    episodes = schedule(dict(seed_start=10000, episodes=100), config)
    env = make_env(config)
    baseline = [_episode(agent, env, x['seed'], {k:v for k,v in x.items() if k!='seed'}) for x in episodes[:2]]
    counts = Counter(); samples = {}; dense = []
    original = env._command
    def command(target):
        if env._preparing:
            return original(target)
        m = env.xy_motion
        position, velocity = m.state()
        old = copy.deepcopy(m.__dict__)
        accepted = original(target)
        counts['commands'] += 1
        near = np.minimum(position-m.bounds[:,0], m.bounds[:,1]-position).min() < .01
        counts['near_boundary'] += int(near)
        reason = 'accepted'
        if not accepted:
            p, v = target[:2], target[2:4]; lim=m.limits
            brake=max(abs(v.sum())/lim.max_acceleration, abs(v[0]-v[1])/lim.max_acceleration,
                      abs(v[0])/lim.max_acceleration_x, abs(v[1])/lim.max_acceleration_y)
            end=p+v*brake/2
            reason = 'brake_outside_workspace' if (np.any(end<m.bounds[:,0]) or np.any(end>m.bounds[:,1])) else 'trajectory_infeasible'
            for key in ['coefficients','target','duration','elapsed','arrival_velocity','brake_seconds','request']:
                assert np.array_equal(old[key], m.__dict__[key]), key
            if reason=='trajectory_infeasible' and len(target)==4 and len(dense)<10:
                probe=copy.deepcopy(m); probe._proposed_velocity=v
                feasible=next((float(t) for t in np.linspace(.001,5,2000) if probe._candidate(position,velocity,p,t) is not None),None)
                dense.append(dict(feasible_duration=feasible,position=position.tolist(),velocity=velocity.tolist(),request=target.tolist()))
        counts[reason] += 1
        if reason not in samples:
            samples[reason]=dict(position=position.tolist(),velocity=velocity.tolist(),request=target.tolist(),executed_position=m.state()[0].tolist(),executed_velocity=m.state()[1].tolist())
        return accepted
    env._command=command
    results=[]
    for i,x in enumerate(episodes):
        before=counts['commands']; rejected=counts['brake_outside_workspace']+counts['trajectory_infeasible']
        result=_episode(agent,env,x['seed'],{k:v for k,v in x.items() if k!='seed'})
        if i<2:
            assert result[:4]==baseline[i][:4]
            assert result[4]['command_count']==baseline[i][4]['command_count']
            assert result[4]['rejected_commands']==baseline[i][4]['rejected_commands']
        info=result[4]
        assert info['command_count']==counts['commands']-before
        assert info['rejected_commands']==counts['brake_outside_workspace']+counts['trajectory_infeasible']-rejected
        results.append(bool(info['is_success']))
    env.close()
    return dict(checkpoint=str(path),success_rate=np.mean(results),counts=dict(counts),examples=samples,dense_search=dense,baseline_verified=True,counters_verified=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);args=p.parse_args()
    for checkpoint in sorted(args.directory.glob('*.pt')):
        result=diagnose(checkpoint)
        checkpoint.with_suffix('.diagnostic.json').write_text(json.dumps(result,indent=2))
        print(json.dumps({k:v for k,v in result.items() if k not in ('examples','dense_search')}),flush=True)

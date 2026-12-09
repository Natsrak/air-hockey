# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Reproducible match traces and model playback checks; never trains policies."""
from __future__ import annotations
import argparse
from collections import Counter
import copy
import csv
import gzip
import json
from pathlib import Path
import time

import numpy as np

from .experiments import checksum, read, write
from .model_bundle import local_checkpoint


def reserved_ranges(value):
    """Find recorded seed schedules in configurations, suites and transfer reports."""
    result = []
    if isinstance(value, dict):
        for start_key, count_key in (('seed_start', 'episodes'), ('evaluation_seed_start', 'evaluation_episodes')):
            if type(value.get(start_key)) is int and type(value.get(count_key)) is int:
                result.append((value[start_key], value[start_key]+value[count_key]))
        if type(value.get('seed')) is int:
            result.append((value['seed'], value['seed']+1))
        for child in value.values(): result.extend(reserved_ranges(child))
    elif isinstance(value, list):
        for child in value: result.extend(reserved_ranges(child))
    return result


def reserve(bundle, output):
    """Reserve fresh ranges against all captured artifacts, not just selected actors."""
    manifest = read(Path(bundle)/'manifest.json')
    existing = reserved_ranges(manifest)
    artifacts = Path('.campaign-dashboard/artifacts.json')
    if artifacts.exists():
        for name, value in read(artifacts)['files'].items():
            if name.endswith('.json'):
                try: existing.extend(reserved_ranges(json.loads(value)))
                except (ValueError, TypeError): pass
    start = 1000000
    suites = {}
    for label, count in [('diagnostic_match',100), ('diagnostic_possession',100), ('visual_review',20),
                         ('development',100), ('validation',300), ('test',600)]:
        while any(start < hi and lo < start+count for lo, hi in existing):
            start += 10000
        suites[label] = dict(seed_start=start, episodes=count)
        existing.append((start,start+count)); start += 10000
    destination = Path(output)/'seed_reservations.json'
    if destination.exists(): raise FileExistsError(destination)
    write(destination, dict(suites=suites, audited_ranges=len(existing),
        manifest_sha256=checksum(Path(bundle)/'manifest.json'),
        artifacts_sha256=checksum(artifacts) if artifacts.exists() else None))
    return suites


def smoke(bundle, output, seed_start):
    import torch
    from decision_making.rl.evaluate import load_agent, evaluate
    from decision_making.rl.train_ppo import make_env
    torch.set_num_threads(1)
    bundle, output = Path(bundle), Path(output)
    if output.exists(): raise FileExistsError(output)
    output.mkdir(parents=True)
    results=[]
    for model in read(bundle/'manifest.json')['models']:
        path=local_checkpoint(bundle, model)
        if checksum(path)!=model['sha256']:raise ValueError('Checkpoint hash mismatch')
        agent, config=load_agent(path)
        config.setdefault('execution',{})['evaluation_workers']=1
        env=make_env(config); observations=[]; records=[]
        try:
            metrics=evaluate(agent,env,range(seed_start,seed_start+2),episode_records=records,
                             observation_callback=lambda obs: observations.append(obs) if len(observations)<1024 else None)
        finally:env.close()
        if model.get('hardware_artifact'):
            np.savez_compressed(Path(model['hardware_artifact']).with_suffix('.observations.npz'),observations=np.asarray(observations))
        result=dict(label=model['label'],sha256=model['sha256'],metrics=metrics,episodes=records)
        write(output/(model['label']+'.json'),result);results.append(result)
        print('Playback verified',model['label'],flush=True)
    write(output/'summary.json',dict(results=results,seed_start=seed_start,episodes=2))


def match_config(manifest, source):
    common=copy.deepcopy(next(m for m in manifest['models'] if m['label']=='match_A_seed101')['resolved_config'])
    common.pop('curriculum',None)
    common['environment_kwargs']['rejection_penalty_per_second']=0.
    common.setdefault('execution',{})['evaluation_workers']=1
    if source and source.get('observation_schema')=='opponent_position_v1':
        common['observation_schema']=source['observation_schema']
        common['environment_kwargs']['opponent_sensor']=copy.deepcopy(source['environment_kwargs']['opponent_sensor'])
    else:
        common.pop('observation_schema',None)
        common['environment_kwargs'].pop('opponent_sensor',None)
    return common


def run_match(bundle, output, label, suite):
    import torch
    from decision_making.rl.evaluate import load_agent, _episode
    from decision_making.rl.train_ppo import make_env
    from decision_making.rl.transfer import planned_xy_adapter
    from .pool import summarize
    torch.set_num_threads(1)
    bundle, output=Path(bundle).resolve(),Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    manifest=read(bundle/'manifest.json')
    source=None;agent=None;model=None
    if label!='idle':
        model=next(m for m in manifest['models'] if m['label']==label)
        path=local_checkpoint(bundle,model)
        if checksum(path)!=model['sha256']:raise ValueError('Checkpoint hash mismatch')
        agent,source=load_agent(path)
    config=match_config(manifest,source)
    env=make_env(config)
    if agent is not None:
        source_env=make_env(source)
        try:
            a,b=planned_xy_adapter(source,config,source_env,env)
            if a!=b:raise ValueError('Diagnostic requires identical named input/action contracts')
        finally:source_env.close()
    # Verify instrumentation/counterfactual sampling has no effect on two replays.
    baselines=[]
    if agent is not None:
        for i in range(2):
            seed=suite['seed_start']+i
            baselines.append(_episode(agent,env,seed,dict(server='robot' if i%2==0 else 'opponent')))
    records=[];sampled=Counter();elapsed=time.perf_counter()
    from decision_making.rl.motion_diagnostics import command_reason
    with gzip.open(output/'decisions.jsonl.gz','wt') as trace:
        try:
            for index in range(suite['episodes']):
                seed=suite['seed_start']+index;options=dict(server='robot' if index%2==0 else 'opponent')
                obs,info=env.reset(seed=seed,options=options);total=0.;length=0
                with torch.random.fork_rng():
                    torch.manual_seed(seed)
                    while True:
                        before=env.physics.get_state()
                        if agent is None:
                            position=env.motion.state()[0]
                            action=np.r_[2*(position-env.bounds[:,0])/np.diff(env.bounds)[:,0]-1,np.zeros(2)]
                        else:action=agent.predict(obs)
                        alternate=None
                        if agent is not None and length%10==0:
                            sample=agent.action_select(obs).action
                            from decision_making.hardware.actions import decode_action
                            request=decode_action(sample,env.bounds,env.limits.max_speed)
                            probe=copy.deepcopy(env.motion);accepted=probe.command(request)
                            reason=command_reason(probe,request,accepted);sampled[reason]+=1
                            alternate=dict(action=sample.tolist(),accepted=bool(accepted),reason=reason)
                        previous=copy.deepcopy(env.motion.__dict__)
                        next_obs,reward,terminated,truncated,info=env.step(action)
                        after=env.physics.get_state();total+=reward;length+=1
                        # A goal may reset motion; inspect rejected-plan preservation
                        # directly on a clone, separately from physics advancement.
                        if not info['command_accepted']:
                            probe=copy.deepcopy(env.motion);probe.__dict__=copy.deepcopy(previous)
                            from decision_making.hardware.actions import decode_action
                            assert not probe.command(decode_action(action,env.bounds,env.limits.max_speed))
                            for key in ('coefficients','target','duration','elapsed','arrival_velocity','brake_seconds','request'):
                                assert np.array_equal(previous[key],probe.__dict__[key]),key
                        trace.write(json.dumps(dict(seed=seed,step=length,observation=obs.tolist(),action=np.asarray(action).tolist(),
                            command_accepted=bool(info['command_accepted']),reason=info['command_reason'],
                            sampled_counterfactual=alternate,before=before,after=after,
                            goal_reward=info['goal_reward'],path_length_m=info['path_length_m']))+'\n')
                        obs=next_obs
                        if terminated or truncated:break
                assert sum(info['rejection_reasons'].values())==info['rejected_commands']
                if index<2 and baselines:
                    baseline=baselines[index]
                    assert baseline[:4]==(total,length,terminated,truncated)
                    assert baseline[4]['state']==info['state']
                    assert baseline[4]['command_count']==info['command_count']
                record=dict(seed=seed,shot_type='match',episode_return=total,length=length,success=info['is_success'],
                    goals_scored=info['goals_scored'],goals_conceded=info['goals_conceded'],contacted=info['contacted'],
                    successful_return=False,timeout=False,outcome=info['outcome'],initial_server=info['initial_server'],
                    score_difference=info['goals_scored']-info['goals_conceded'])
                for key in ('command_count','rejected_commands','rejection_reasons','path_length_m','stationary_seconds','contact_count'):
                    record[key]=info[key]
                records.append(record)
                if index%10==0:print(label,index+1,'/',suite['episodes'],flush=True)
        finally:env.close()
    report=dict(label=label,checkpoint_sha256=model['sha256'] if model else None,config=config,suite=suite,
        metrics=summarize(records),episodes=records,sampled_counterfactual_counts=dict(sampled),
        replay_parity_verified=agent is not None,counters_verified=True,wall_seconds=time.perf_counter()-elapsed)
    write(output/'report.json',report)
    return report


def collect(output):
    output=Path(output)
    reports=[read(p) for p in sorted(output.glob('*/report.json'))]
    if not reports:raise ValueError('No diagnostic reports')
    rows=[]
    for r in reports:
        rows.append(dict(label=r['label'],**{k:v for k,v in r['metrics'].items() if isinstance(v,(float,int))}))
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (output/'summary.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    write(output/'summary.json',dict(results=reports))
    lines=['# Match diagnosis','','| Policy | Wins | Goals/match | Rejection | Path m/match | Contacts/match |', '|---|---:|---:|---:|---:|---:|']
    for r in reports:
        m=r['metrics'];lines.append(f'| {r["label"]} | {m["win_rate"]:.3f} | {m["goal_scored_rate"]:.3f} | '
            f'{m.get("command_rejection_rate",0):.3f} | {m["mean_path_length_m"]:.3f} | {m["mean_contact_count"]:.3f} |')
    (output/'report.md').write_text('\n'.join(lines)+'\n')


def possession(bundle, output, label, suite):
    import torch
    from decision_making.rl.evaluate import load_agent,evaluate
    from decision_making.rl.train_ppo import make_env
    from .possession_diagnostic import diagnostic_config
    from .pool import summarize
    torch.set_num_threads(1)
    model=next(m for m in read(Path(bundle)/'manifest.json')['models'] if m['label']==label)
    path=local_checkpoint(bundle,model)
    if checksum(path)!=model['sha256']:raise ValueError('Checkpoint changed')
    agent,source=load_agent(path);config=diagnostic_config(source)
    config.setdefault('execution',{})['evaluation_workers']=1
    # A single-paddle drill has no opponent. Supply the documented undetected
    # placeholder explicitly for D; this is not live opponent sensing evidence.
    if source.get('observation_schema')=='opponent_position_v1':
        predict=agent.predict
        agent.predict=lambda obs:predict(np.r_[obs,np.array([0,0,0,1],dtype=np.float32)].astype(np.float32))
    env=make_env(config);records=[]
    options=[dict(scenario='possession',possession_mode='stationary' if i%2==0 else 'drifting') for i in range(suite['episodes'])]
    try:evaluate(agent,env,range(suite['seed_start'],suite['seed_start']+suite['episodes']),options_schedule=options,episode_records=records)
    finally:env.close()
    metrics=summarize(records)
    metrics['by_possession_mode']={mode:summarize([r for r,opt in zip(records,options) if opt['possession_mode']==mode])
                                   for mode in ('stationary','drifting') if any(opt['possession_mode']==mode for opt in options)}
    write(Path(output)/'possession.json',dict(label=label,checkpoint_sha256=model['sha256'],suite=suite,
        purpose='single-paddle retained ability; absent opponent placeholder for D; never policy selection',metrics=metrics,episodes=records))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['reserve','smoke','match','collect','worker'])
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--label')
    p.add_argument('--episodes',type=int,default=100)
    p.add_argument('--seed-start',type=int,default=1000000)
    p.add_argument('--index',type=int)
    a=p.parse_args()
    if a.episodes<1 or a.seed_start<0:p.error('Invalid episode count or seed')
    if a.action=='reserve':reserve(a.bundle,a.output)
    elif a.action=='smoke':smoke(a.bundle,a.output,a.seed_start)
    elif a.action=='collect':collect(a.output)
    elif a.action=='worker':
        labels=['new_d4w128_return']+[f'match_{c}_seed{s}' for c in 'ABCD' for s in (101,102,103)]+['idle']
        if a.index is None or not 0<=a.index<len(labels):p.error('--index must be 0..13')
        label=labels[a.index]
        suites=read(a.bundle/'seed_reservations.json')['suites']
        run_match(a.bundle,a.output/label,label,suites['diagnostic_match'])
        if label!='idle':possession(a.bundle,a.output/label,label,suites['diagnostic_possession'])
    else:
        if not a.label:p.error('--label is required')
        run_match(a.bundle,a.output,a.label,dict(seed_start=a.seed_start,episodes=a.episodes))


if __name__=='__main__':main()

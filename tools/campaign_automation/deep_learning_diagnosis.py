"""Summarize existing frozen experiments and replay development checkpoints."""
import csv
import json
from pathlib import Path
import sys


METRICS = ('success_rate','mean_return','goal_scored_rate','goal_conceded_rate',
           'timeout_rate','contact_rate','successful_return_rate','win_rate',
           'loss_rate','draw_rate','scoreless_draw_rate','mean_score_difference',
           'command_rejection_rate','by_initial_server','by_scenario')


def main():
    import torch
    torch.set_num_threads(1)
    from decision_making.cluster.experiments import read,write,checksum
    from decision_making.cluster.pool import schedule
    from decision_making.rl.evaluate import load_agent,evaluate
    from decision_making.rl.train_ppo import make_env
    base, home, output = map(Path, sys.argv[1:4])
    output.mkdir(parents=True,exist_ok=True)
    report={'campaigns':[], 'development_replays':[]}
    for path in sorted((home/'state').glob('*/config.json')):
        reg=read(path);state=read(path.parent/'state.json');root=Path(reg['root'])
        item=dict(name=reg['name'],mode=state['mode'],stage=state.get('stage'),reason=state.get('reason'),stages={})
        for stage in ['parents','return-search','return-confirm','pool','test','match-confirm','match-pool','match-test']:
            f=root/stage/'collected.json'
            if not f.exists():continue
            d=read(f);summary=dict(target_met=d.get('target_met'),candidates=[])
            for c in d.get('candidates',[]):
                metrics=c.get('validation',c.get('metrics',{}))
                row=dict(id=c['id'],seed=c.get('seed'),initialization=c.get('initialization'),
                         metrics={k:metrics[k] for k in METRICS if k in metrics})
                curve=Path(c.get('run_directory','/nonexistent'))/'metrics.csv'
                if curve.exists():
                    rows=list(csv.DictReader(curve.open()));evals=[x for x in rows if x.get('success_rate')]
                    row['learning_curve']=dict(path=str(curve),evaluations=evals)
                summary['candidates'].append(row)
            # Failed pools export no candidates; retain their validation evidence.
            summary['evaluated']=[]
            for f in (root/stage).glob('task_*/attempt_0000/result.json'):
                for c in read(f).get('evaluation',{}).get('candidates',[]):
                    summary['evaluated'].append(dict(id=c['id'],metrics={k:c['validation'][k] for k in METRICS if k in c['validation']}))
            item['stages'][stage]=summary
        report['campaigns'].append(item)
    write(output/'diagnosis.json',report)
    for depth in [3,4]:
        name='xy_velocity_v2_d%d_w128_corrected_20261117'%depth
        repo=base/name;root=repo/'decision_making/runs'/(name+'_campaign')
        pool=read(root/'pool/collected.json')['candidates']
        selected=max(pool,key=lambda c:c['validation']['mean_return'])
        matches=read(root/'match-confirm/collected.json')['candidates']
        match=max(matches,key=lambda c:c['score'])
        for candidate in [selected,match]:
            assert checksum(candidate['checkpoint'])==candidate['checkpoint_sha256']
            agent,config=load_agent(Path(candidate['checkpoint']))
            config['execution']['evaluation_workers']=1
            env=make_env(config);records=[];observations=[]
            episodes=schedule(dict(seed_start=10000,episodes=8),config)
            try:
                metrics=evaluate(agent,env,[e['seed'] for e in episodes],options_schedule=[{k:v for k,v in e.items() if k!='seed'} for e in episodes],episode_records=records,
                                 observation_callback=lambda o:observations.append(o.copy()))
            finally:env.close()
            import numpy as np
            label=name+'_'+candidate['id'].replace(':','_')
            np.savez_compressed(output/(label+'_observations.npz'),observations=np.asarray(observations,dtype=np.float32))
            report['development_replays'].append(dict(campaign=name,candidate=candidate['id'],checkpoint_sha256=candidate['checkpoint_sha256'],
                      metrics=metrics,episodes=records,observation_file=label+'_observations.npz',note='Eight development episodes; diagnostic only, not qualification.'))
            write(output/'diagnosis.json',report)


if __name__=='__main__':main()

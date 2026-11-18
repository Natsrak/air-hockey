"""Fixed 2x2 comparison; local execution or reviewable Slurm scripts, no submission.

Every stage has twelve paired lineages. Only that lineage's fixed validation gate
can advance it. Failed/missing lineages remain visible; no search or replacement.
"""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import shlex
import time
import numpy as np
from .experiments import read, write, checksum, code_fingerprint
from .feasible_learning import qualify, collect

STAGES=('interception','return','match')


def create(output, *, smoke=False):
    from .hardware_curriculum import build_campaign
    from .match_campaign import resolve_match
    from decision_making.rl.curriculum import preset
    from decision_making.rl.train_ppo import _resolve_config
    from .policy_diagnostics import reserved_ranges
    output=Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    c=build_campaign([[.059864,.603076],[.060245,.634445]],.002,with_matches=True)
    for stage in STAGES[:2]:
        cfg=c[stage]['config'];cfg['interface_version']=5
        cfg['environment_kwargs'].update(action_mode='xy_velocity')
        cfg['environment_kwargs']['limits'].update(max_speed=1.5,max_acceleration=7.,max_acceleration_x=7.,max_acceleration_y=7.)
        cfg['curriculum']=preset(cfg['environment'],cfg['training']['total_steps'])
    resolve_match(c)
    existing=[]
    cache=Path('.campaign-dashboard/artifacts.json')
    if cache.exists():
        import json
        for name,body in read(cache).get('files',{}).items():
            if name.endswith('.json'):
                try:existing.extend(reserved_ranges(json.loads(body)))
                except (ValueError,TypeError):pass
    for path in Path('decision_making/runs').rglob('seed_reservations.json'):
        existing.extend(reserved_ranges(read(path)))
    base=3000000
    while any(base < hi and lo < base+800000 for lo,hi in existing):
        base+=1000000
    suites={name:dict(seed_start=base+i*100000,episodes=n) for i,(name,n) in enumerate(
        [('teacher_development',300),('demonstrations',1000),('dagger_1',1000),('dagger_2',1000),
         ('clone_validation',300),('development',100),('validation',300),('test',600)])}
    tasks=[]
    for stage in STAGES:
        cfg=copy.deepcopy(c[stage]['config'])
        cfg['network']=dict(hidden_sizes=[128]*4,initial_std=.1)
        cfg['execution']=dict(rollout_workers=1 if smoke else 4,evaluation_workers=1 if smoke else 8)
        cfg['early_stopping']['enabled']=False
        cfg['training'].update(total_steps=32 if smoke else 1000000,
            evaluation_seed_start=suites['development']['seed_start'],
            evaluation_episodes=2 if smoke else 100,evaluate_every_updates=49,checkpoint_every_updates=49)
        # Deliberately leave the preset curriculum reference budget unchanged.
        if smoke:
            cfg['ppo'].update(rollout_steps=16,batch_size=8,update_epochs=1)
            cfg['training'].update(evaluate_every_updates=1,checkpoint_every_updates=1)
            cfg['environment_kwargs']['episode_seconds']=.04
        for condition,supervised,rate in [('A',False,0.),('B',False,.1),('C',True,0.),('D',True,.1)]:
            for seed in (101,102,103):
                config=copy.deepcopy(cfg);config['seed']=seed
                config['environment_kwargs']['rejection_penalty_per_second']=rate
                tasks.append(dict(stage=stage,condition=condition,seed=seed,supervised=supervised,
                                  config=_resolve_config(config)))
        write(output/f'{stage}.json',_resolve_config(cfg))
    write(output/'seed_reservations.json',dict(suites=suites,audited_ranges=len(existing),
        note='Audited locally captured schedules only; no cluster access. Ranges shared across tasks intentionally.'))
    write(output/'experiment.json',dict(format_version=1,code_fingerprint=code_fingerprint(),smoke_only=smoke,
        tasks=tasks,suites=suites,transitions_per_stage=384 if smoke else 12000000,
        maximum_transitions=1152 if smoke else 36000000,
        advancement=dict(interception=c['interception']['selection'],
                         **{'return':c['return']['selection'],'match':c['match']['selection']})))
    # Scripts use the current interpreter via an explicit environment variable;
    # no login host, SSH/upload, submission, or hardware control is embedded.
    for command,array in [('qualify','0-1'),('collect','0-1')]+[(s,'0-11') for s in STAGES]+[('conditional-test','0-11'),('report','0')]:
        args=['--output','${FEASIBLE_EXPERIMENT}','--command',command,'--index','${SLURM_ARRAY_TASK_ID}']
        line=' '.join('"'+a+'"' if a.startswith('${') else shlex.quote(a) for a in args)
        script='\n'.join(['#!/bin/bash',f'#SBATCH --array={array}', '#SBATCH --cpus-per-task=8',
            '#SBATCH --mem=8G','#SBATCH --partition=compsci','#SBATCH --time=1-00:00:00','set -euo pipefail',
            ': "${FEASIBLE_PYTHON:?Set FEASIBLE_PYTHON to the Python executable}"',
            ': "${FEASIBLE_REPO:?Set FEASIBLE_REPO to the isolated checkout}"',
            ': "${FEASIBLE_EXPERIMENT:?Set FEASIBLE_EXPERIMENT to the experiment directory}"',
            'cd "$FEASIBLE_REPO"',
            f'"$FEASIBLE_PYTHON" -m decision_making.cluster.feasible_comparison {line}',''])
        (output/f'{command}.slurm').write_text(script)
    submission = '\n'.join([
        '#!/bin/bash', 'set -euo pipefail',
        ': "${FEASIBLE_EXPERIMENT:?Set experiment path}"',
        ': "${FEASIBLE_REPO:?Set isolated checkout path}"',
        ': "${FEASIBLE_PYTHON:?Set Python executable}"',
        'export FEASIBLE_EXPERIMENT FEASIBLE_REPO FEASIBLE_PYTHON',
        '# Atomic claim: ambiguous submissions are never automatically retried.',
        'mkdir "$FEASIBLE_EXPERIMENT/submission"',
        'previous=""',
        'for stage in qualify collect interception return match conditional-test report; do',
        '  args=(--parsable --export=ALL)',
        '  if [[ -n "$previous" ]]; then args+=("--dependency=afterok:$previous"); fi',
        '  printf "%s\\n" "$stage" >> "$FEASIBLE_EXPERIMENT/submission/intent.txt"',
        '  response=$(sbatch "${args[@]}" "$FEASIBLE_EXPERIMENT/$stage.slurm")',
        '  previous=${response%%;*}',
        '  [[ "$previous" =~ ^[0-9]+$ ]] || { echo "Unrecognized submission: $response" >&2; exit 2; }',
        '  printf "%s %s\\n" "$stage" "$previous" | tee -a "$FEASIBLE_EXPERIMENT/submission/jobs.txt"',
        'done', ''])
    (output/'submit_new.sh').write_text(submission)
    return output


def frozen(output):
    e=read(Path(output)/'experiment.json')
    if e['code_fingerprint'] != code_fingerprint():
        raise ValueError('Frozen comparison source changed; create a new experiment')
    return e


def path_for(output,stage,task):
    return Path(output)/stage/f"{task['condition']}_seed{task['seed']}"


def qualifies(stage, metrics, rules):
    if stage=='interception':
        return metrics['success_rate'] >= rules['min_success_rate']
    if stage=='return':
        return metrics['mean_return'] >= rules['min_return'] and metrics['goal_conceded_rate'] <= rules['max_conceded_rate']
    return metrics['win_rate'] >= rules['min_win_rate']


def train_task(output,stage,index):
    from decision_making.rl.train_ppo import train, make_env
    from decision_making.rl.evaluate import load_agent,evaluate
    from decision_making.rl.transfer import transfer_checkpoint
    from decision_making.rl.supervised import initialize
    output=Path(output).resolve();e=frozen(output)
    tasks=[t for t in e['tasks'] if t['stage']==stage]
    if not 0 <= index < 12:
        raise ValueError('index must be 0..11')
    task=tasks[index];root=path_for(output,stage,task)
    if root.exists():
        raise FileExistsError(root)
    config=task['config'];parent=None
    if stage!='interception':
        previous=STAGES[STAGES.index(stage)-1]
        record=read(path_for(output,previous,task)/'result.json')
        if not record['qualified']:
            write(root/'result.json',dict(status='not_advanced',qualified=False,reason='Parent failed qualification',task=task))
            return
        parent=Path(record['checkpoint'])
        if checksum(parent) != record['checkpoint_sha256']:
            raise ValueError('Lineage parent changed')
    root.mkdir(parents=True,exist_ok=False)
    initialized=None;started=time.monotonic()
    if task['supervised'] and stage!='match':
        report=initialize(config,output/'demonstrations'/stage,root/'supervised',parent=parent,
                          seed_base=e['suites']['dagger_1']['seed_start'])
        if not report['passed']:
            write(root/'result.json',dict(status='clone_failed',qualified=False,task=task,supervised=report))
            return
        initialized=root/'supervised/initialized.pt'
    elif parent is not None:
        initialized=transfer_checkpoint(parent,config,root/'transfer',reset_exploration=True)
    run=train(config,resume=initialized,output_root=root/'runs')
    checkpoint=run/'checkpoints/latest.pt'
    agent,_=load_agent(checkpoint)
    common=copy.deepcopy(config)
    common['environment_kwargs']['rejection_penalty_per_second']=0.
    common['execution']['evaluation_workers']=1
    env=make_env(common);records=[]
    suite=e['suites']['validation'];count=2 if e['smoke_only'] else suite['episodes']
    try:
        metrics=evaluate(agent,env,range(suite['seed_start'],suite['seed_start']+count),episode_records=records)
    finally:env.close()
    frozen(output) # fail if source changed while the job was running
    passed=qualifies(stage,metrics,e['advancement'][stage]) and not e['smoke_only']
    write(root/'result.json',dict(status='completed',task=task,qualified=passed,
        checkpoint=str(checkpoint),checkpoint_sha256=checksum(checkpoint),metrics=metrics,
        episodes=records,elapsed_seconds=time.monotonic()-started,
        ppo_transitions=config['training']['total_steps'],
        note='Supervised collection/optimization is outside PPO transition budgets.'))


def final_test(output,stage,index):
    """Consume final-test seeds only for a fixed, qualified validation result."""
    from decision_making.rl.evaluate import load_agent,evaluate
    from decision_making.rl.train_ppo import make_env
    output=Path(output);e=frozen(output)
    tasks=[t for t in e['tasks'] if t['stage']==stage]
    if not 0 <= index < len(tasks):
        raise ValueError('index must be 0..11')
    task=tasks[index];root=path_for(output,stage,task)
    result=read(root/'result.json')
    if not result['qualified'] or e['smoke_only']:
        raise ValueError('Validation failed; final-test seeds remain unused')
    destination=root/'final_test.json'
    if destination.exists():raise FileExistsError(destination)
    if checksum(result['checkpoint']) != result['checkpoint_sha256']:
        raise ValueError('Validated checkpoint changed')
    agent,config=load_agent(result['checkpoint'])
    config['environment_kwargs']['rejection_penalty_per_second']=0.
    config['execution']['evaluation_workers']=1
    env=make_env(config);suite=e['suites']['test'];records=[]
    try:
        metrics=evaluate(agent,env,range(suite['seed_start'],suite['seed_start']+suite['episodes']),episode_records=records)
    finally:env.close()
    write(destination,dict(validation_sha256=checksum(root/'result.json'),
        checkpoint_sha256=result['checkpoint_sha256'],metrics=metrics,episodes=records))


def report(output):
    output=Path(output);e=frozen(output);rows=[]
    for task in e['tasks']:
        path=path_for(output,task['stage'],task)/'result.json'
        row=read(path) if path.exists() else dict(status='pending',qualified=False,task=task)
        final=path.parent/'final_test.json'
        if final.exists():row['final_test']=read(final)
        rows.append(row)
    pairs=[]
    for stage in STAGES:
        for seed in (101,102,103):
            group={r['task']['condition']:r for r in rows if r['task']['stage']==stage and r['task']['seed']==seed}
            for a,b in [('A','B'),('A','C'),('C','D'),('B','D')]:
                if all(group[k]['status']=='completed' for k in (a,b)):
                    ma,mb=group[a]['metrics'],group[b]['metrics']
                    pairs.append(dict(stage=stage,seed=seed,comparison=f'{b}-{a}',
                        differences={k:mb[k]-ma[k] for k in ma.keys() & mb.keys() if isinstance(ma[k],(int,float))}))
    result=dict(smoke_only=e['smoke_only'],lineages=rows,paired_differences=pairs,
                note='Failed and pending seed lineages are retained. Three seeds do not establish population certainty.')
    write(output/'report.json',result)
    return result


def main(argv=None):
    import torch
    torch.set_num_threads(1)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--command',choices=['create','qualify','collect','report','test','conditional-test']+list(STAGES),required=True)
    p.add_argument('--stage',choices=STAGES,default='match')
    p.add_argument('--index',type=int,default=0);p.add_argument('--smoke',action='store_true')
    args=p.parse_args(argv)
    if args.command=='create':create(args.output,smoke=args.smoke);return
    e=frozen(args.output)
    if args.command in ('qualify','collect'):
        if args.index not in (0,1):raise ValueError('Teacher task index must be 0 or 1')
        stage=STAGES[args.index];cfg=read(args.output/f'{stage}.json')
        if args.command=='qualify':
            q=qualify(cfg,args.output/'teachers'/stage,seed_start=e['suites']['teacher_development']['seed_start'],
                      episodes=2 if e['smoke_only'] else 300,smoke=e['smoke_only'])
            if not q['passed'] and not e['smoke_only']:raise SystemExit(2)
        else:
            if e['smoke_only']:raise ValueError('Smoke teachers never authorize supervision')
            collect(cfg,args.output/'teachers'/stage/'qualification.json',args.output/'demonstrations'/stage,
                    seed_start=e['suites']['demonstrations']['seed_start'])
    elif args.command=='conditional-test':
        tasks=[t for t in e['tasks'] if t['stage']=='match']
        if not 0 <= args.index < 12:raise ValueError('index must be 0..11')
        result=read(path_for(args.output,'match',tasks[args.index])/'result.json')
        if result['qualified'] and not e['smoke_only']:final_test(args.output,'match',args.index)
    elif args.command=='test':final_test(args.output,args.stage,args.index)
    elif args.command=='report':report(args.output)
    else:train_task(args.output,args.command,args.index)


if __name__=='__main__':main()

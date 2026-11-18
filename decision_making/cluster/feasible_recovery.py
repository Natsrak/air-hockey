"""Recover the November 17 CSV-startup failure in a fresh checkout only.

Completed A/B actors and qualified C/D initializations are read, never changed.
The source audit allows exactly the CSV logging fix plus this recovery module.
"""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import tarfile
import time
from .experiments import read, write, checksum, code_fingerprint
from .feasible_comparison import create, frozen, path_for, qualifies

ORIGINAL_FINGERPRINT='c37b4de0938f20a11c246286a58e89fb803781b7d2da4d9b449a59b0f7726145'
ORIGINAL_ARCHIVE_SHA256='92efbe08dbfc39e42d44d8827db395c0b87b9e174f1a8de35a7e7ea4da855052'
FIXED_TRAIN_SHA256='ec0069fb4c55a76de279be5c22a99d17dee31146a091abb08605c93ff761d34c'


def audit_source(original_checkout):
    """Prove all environment, reward, teacher and learner math is unchanged."""
    root=Path(__file__).resolve().parents[2]
    archive=Path(original_checkout)/'source_and_experiment.tar.gz'
    if checksum(archive)!=ORIGINAL_ARCHIVE_SHA256:
        raise ValueError('Original frozen archive changed')
    baseline={}
    with tarfile.open(archive) as source:
        for member in source.getmembers():
            p=Path(member.name)
            if (member.isfile() and len(p.parts)>2 and p.parts[1] in ('rl','physics','hardware','cluster')
                    and p.suffix in ('.py','.xml','.json','.stl') and 'testable_models' not in p.parts):
                baseline[str(p)]=source.extractfile(member).read()
    current={str(p.relative_to(root)):p for folder in ('rl','physics','hardware','cluster')
             for p in (root/'decision_making'/folder).rglob('*') if p.is_file()
             and p.suffix in ('.py','.xml','.json','.stl') and 'testable_models' not in p.parts}
    added=set(current)-set(baseline)
    changed={name for name in baseline if name in current and current[name].read_bytes()!=baseline[name]}
    if (set(baseline)-set(current) or added!={'decision_making/cluster/feasible_recovery.py'}
            or changed!={'decision_making/rl/train_ppo.py'}
            or checksum(root/'decision_making/rl/train_ppo.py')!=FIXED_TRAIN_SHA256):
        raise ValueError('Recovery permits only the audited CSV fix and recovery module')
    return dict(original_archive_sha256=checksum(archive),changed=sorted(changed),added=sorted(added),
                new_fingerprint=code_fingerprint())


def inspect_initialization(path, task):
    import torch
    from decision_making.rl.train_ppo import require_approved_initialization
    state=torch.load(path,map_location='cpu',weights_only=False)
    require_approved_initialization(state)
    p=state['transfer_provenance']
    if (state['config']!=task['config'] or state['environment_steps']!=0 or state['update_count']!=0
            or state['agent']['optimizer']['state'] or p.get('kind')!='supervised_actor_initialization'
            or not p.get('passed') or p['code_fingerprint']!=ORIGINAL_FINGERPRINT
            or read(Path(path).parent/'supervised.json')!=p):
        raise ValueError('Initialization is not the original qualified zero-step actor')
    gates=read(Path(p['datasets'][0]['path'])/'dataset.json')
    q=read(gates['qualification'])
    if (p['clone']['metrics']['rejection_rate']>q['gates']['clone_max_rejection']
            or p['clone']['metrics']['success_rate'] < p['teacher']['metrics']['success_rate']-q['gates']['clone_success_tolerance']):
        raise ValueError('Saved clone did not meet its original gate')
    return dict(path=str(Path(path).resolve()),sha256=checksum(path),
                supervised_report_sha256=checksum(Path(path).parent/'supervised.json'))


def prepare(original, output):
    original=Path(original).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError(output)
    source=read(original/'experiment.json')
    if source['smoke_only'] or source['code_fingerprint']!=ORIGINAL_FINGERPRINT:
        raise ValueError('Not the original November 17 production comparison')
    audit=audit_source(original.parents[2])
    tasks=[t for t in source['tasks'] if t['stage']=='interception']
    completed=[];initializations={}
    # Validate every reusable artifact before creating the recovery directory.
    for i,task in enumerate(tasks):
        folder=path_for(original,'interception',task)
        if i<6:
            result=read(folder/'result.json')
            if (result['status']!='completed' or result['task']!=task
                    or checksum(result['checkpoint'])!=result['checkpoint_sha256']
                    or result['ppo_transitions']!=1000000):
                raise ValueError('Completed baseline artifact changed')
            completed.append((task,result,checksum(folder/'result.json')))
        else:
            initializations[str(i)]=inspect_initialization(folder/'supervised/initialized.pt',task)
    create(output)
    experiment=copy.deepcopy(source)
    experiment['code_fingerprint']=code_fingerprint()
    experiment['recovery']=dict(original=str(original),original_manifest_sha256=checksum(original/'experiment.json'),
        audit=audit,initializations=initializations,reason='CSV initialization metrics schema; no PPO updates completed in C/D')
    write(output/'experiment.json',experiment)
    reservations=read(original/'seed_reservations.json')
    reservations['continuation_of']=str(original)
    write(output/'seed_reservations.json',reservations)
    for stage in ('interception','return','match'):
        write(output/f'{stage}.json',read(original/f'{stage}.json'))
    for task,result,sha in completed:
        result=copy.deepcopy(result)
        result['reused_result_sha256']=sha
        write(path_for(output,'interception',task)/'result.json',result)
    script=(output/'interception.slurm').read_text().replace('--array=0-11','--array=6-11')
    script=script.replace('decision_making.cluster.feasible_comparison','decision_making.cluster.feasible_recovery')
    (output/'recover-interception.slurm').write_text(script)
    # Qualification/collection for return are regenerated under the new source
    # fingerprint. Original data stay intact; no historical gate is relabeled.
    submit='\n'.join([
        '#!/bin/bash','set -euo pipefail',
        ': "${FEASIBLE_EXPERIMENT:?}"', ': "${FEASIBLE_REPO:?}"', ': "${FEASIBLE_PYTHON:?}"',
        'export FEASIBLE_EXPERIMENT FEASIBLE_REPO FEASIBLE_PYTHON',
        'mkdir "$FEASIBLE_EXPERIMENT/submission"',
        'submit() {',
        '  local stage=$1; shift',
        '  printf "%s\\n" "$stage" >> "$FEASIBLE_EXPERIMENT/submission/intent.txt"',
        '  local response',
        '  response=$(sbatch --parsable --export=ALL "$@" "$FEASIBLE_EXPERIMENT/$stage.slurm")',
        '  local id=${response%%;*}',
        '  [[ "$id" =~ ^[0-9]+$ ]] || exit 2',
        '  printf "%s %s\\n" "$stage" "$id" >> "$FEASIBLE_EXPERIMENT/submission/jobs.txt"',
        '  echo "$id"', '}',
        'recover=$(submit recover-interception)',
        'qualify=$(submit qualify --array=1)',
        'collect=$(submit collect --array=1 --dependency="afterok:$qualify")',
        'returns=$(submit return --dependency="afterok:$recover:$collect")',
        'matches=$(submit match --dependency="afterok:$returns")',
        'tests=$(submit conditional-test --dependency="afterok:$matches")',
        'submit report --dependency="afterok:$tests"',
        'cat "$FEASIBLE_EXPERIMENT/submission/jobs.txt"',''])
    (output/'submit_recovery.sh').write_text(submit)
    return experiment


def run(output,index):
    from decision_making.rl.train_ppo import train,make_env
    from decision_making.rl.evaluate import load_agent,evaluate
    output=Path(output).resolve();e=frozen(output)
    if not 6<=index<12:raise ValueError('Recovery runs only the six interrupted C/D actors')
    if checksum(Path(e['recovery']['original'])/'experiment.json')!=e['recovery']['original_manifest_sha256']:
        raise ValueError('Original experiment changed')
    task=[t for t in e['tasks'] if t['stage']=='interception'][index]
    init=e['recovery']['initializations'][str(index)]
    if inspect_initialization(init['path'],task)!=init:
        raise ValueError('Recovery initialization changed')
    root=path_for(output,'interception',task)
    root.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    run_dir=train(task['config'],resume=Path(init['path']),output_root=root/'runs')
    checkpoint=run_dir/'checkpoints/latest.pt';agent,_=load_agent(checkpoint)
    common=copy.deepcopy(task['config']);common['environment_kwargs']['rejection_penalty_per_second']=0.
    common['execution']['evaluation_workers']=1
    env=make_env(common);records=[];suite=e['suites']['validation']
    try:
        metrics=evaluate(agent,env,range(suite['seed_start'],suite['seed_start']+suite['episodes']),episode_records=records)
    finally:env.close()
    frozen(output)
    write(root/'result.json',dict(status='completed',task=task,
        qualified=qualifies('interception',metrics,e['advancement']['interception']),
        checkpoint=str(checkpoint),checkpoint_sha256=checksum(checkpoint),metrics=metrics,episodes=records,
        ppo_transitions=task['config']['training']['total_steps'],elapsed_seconds=time.monotonic()-started,
        recovered_initialization=init))


def main():
    import torch
    torch.set_num_threads(1)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--command',choices=['prepare','interception'],required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--original',type=Path)
    p.add_argument('--index',type=int)
    args=p.parse_args()
    if args.command=='prepare':
        if args.original is None:p.error('--original is required for prepare')
        prepare(args.original,args.output)
    else:run(args.output,args.index)


if __name__=='__main__':main()

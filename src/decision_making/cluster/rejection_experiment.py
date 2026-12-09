# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Gated, paired rejection-penalty comparison in a fresh isolated checkout."""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import statistics

from .experiments import checksum,code_fingerprint,initialization,read,write,run_experiment
from .model_bundle import local_checkpoint


def diagnosis_gate(diagnostics):
    """Confirm at least 9 of 12 match policies collapsed into near-total command rejection."""
    reports=[read(p) for p in Path(diagnostics).glob('*/report.json')]
    expected={f'match_{c}_seed{s}' for c in 'ABCD' for s in (101,102,103)}|{'new_d4w128_return','idle'}
    if {r['label'] for r in reports}!=expected:raise ValueError('Diagnosis requires all 14 policies/baselines')  # missing workers
    # Every report must pass its invariant checks on a full 100-match suite
    for r in reports:
        if not r['counters_verified'] or (r['label']!='idle' and not r['replay_parity_verified']):  # idle has no replay check
            raise ValueError('Diagnostic invariants failed')
        if r['suite']['episodes']!=100:raise ValueError('Production diagnosis requires 100 matches per policy')  # smoke run
    # All policies must share one seed suite
    if len({(r['suite']['seed_start'],r['suite']['episodes']) for r in reports})!=1:
        raise ValueError('Diagnostic suites differ')
    actors=[r for r in reports if r['label'].startswith('match_')]
    collapsed=[r['label'] for r in actors if r['metrics']['command_rejection_rate']>=.945]
    return dict(confirmed=len(collapsed)>=9,collapsed=collapsed,required=9,total=12,
        evidence={r['label']:dict(sha256=r.get('checkpoint_sha256'),metrics=r['metrics']) for r in reports},
        note='Confirms observed rejection collapse, not a causal explanation; implementation parity checked separately.')


def create(bundle,diagnostics,output,*,steps=1000000,smoke=False):
    """Freeze six paired fine-tune tasks (no penalty vs 0.01 rejection penalty, three seeds) from the return parent."""
    from decision_making.rl.train_ppo import _resolve_config
    bundle,output=Path(bundle).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError(output)  # never overwrite an experiment
    gate=dict(confirmed=True,smoke_only=True) if smoke else diagnosis_gate(diagnostics)
    # Only run the experiment if the diagnosis confirmed the collapse
    if not gate['confirmed']:
        raise ValueError('Diagnosis does not confirm widespread rejection collapse; revise hypothesis')
    if not smoke and steps!=1000000:raise ValueError('Frozen production budget is one million per job')  # fixed budget
    manifest=read(bundle/'manifest.json')
    parent=next(m for m in manifest['models'] if m['label']=='new_d4w128_return')
    source=local_checkpoint(bundle,parent)
    if checksum(source)!=parent['sha256']:raise ValueError('Parent checksum mismatch')  # bundle file changed
    template=copy.deepcopy(next(m for m in manifest['models'] if m['label']=='match_A_seed101')['resolved_config'])
    template.pop('curriculum',None)
    template.setdefault('execution',{}).update(rollout_workers=4,evaluation_workers=8)
    suites=read(bundle/'seed_reservations.json')['suites']
    tasks=[]
    # One task per condition and training seed
    for condition,penalty in [('baseline',0.),('penalty',.01)]:
        for seed in (101,102,103):  # paired seeds across conditions
            c=copy.deepcopy(template);c['seed']=seed
            c['environment_kwargs']['rejection_penalty_per_second']=penalty
            # Cadence is constrained to rollout boundaries: 49*2048=100352.
            every=max(1,round(100000/c['ppo']['rollout_steps']))
            c['training'].update(total_steps=steps,evaluate_every_updates=every,checkpoint_every_updates=every,
                evaluation_seed_start=suites['development']['seed_start'],evaluation_episodes=100)
            c['early_stopping']['enabled']=False
            # Smoke runs shrink rollouts, evaluation and episodes to seconds of work
            if smoke:
                c['ppo'].update(rollout_steps=16,batch_size=8,update_epochs=1)
                c['training'].update(evaluate_every_updates=1,checkpoint_every_updates=1,evaluation_episodes=2)
                c['environment_kwargs']['episode_seconds']=.04
                c['execution'].update(rollout_workers=1,evaluation_workers=1)
            tasks.append(dict(condition=condition,seed=seed,config=_resolve_config(c),initialization=initialization(source)))
    write(output/'experiment.json',dict(format_version=1,smoke_only=smoke,code_fingerprint=code_fingerprint(),
        bundle=str(bundle),parent_sha256=parent['sha256'],steps_per_job=steps,total_transitions=steps*6,
        suites={k:v for k,v in suites.items() if k in ('development','validation','test')},
        tasks=tasks,diagnosis=gate))


def frozen(output):
    """Load the experiment, refusing if the code or any parent checkpoint changed since create."""
    experiment=read(Path(output)/'experiment.json')
    if experiment['code_fingerprint']!=code_fingerprint():raise ValueError('Frozen source changed')  # code edited
    # Each task's parent checkpoint must be unchanged
    for task in experiment['tasks']:
        if checksum(task['initialization']['source'])!=task['initialization']['source_sha256']:
            raise ValueError('Frozen parent changed')
    return experiment


def train_task(output,index):
    """Train one frozen task and write its candidate record."""
    output=Path(output).resolve();e=frozen(output);task=e['tasks'][index]
    result=run_experiment(task['config'],task['initialization'],output/f'train_{index:02d}')
    result.update(id=f'{task["condition"]}:{task["seed"]}',condition=task['condition'])
    write(output/f'train_{index:02d}'/'candidate.json',result)


def evaluate_task(output,index,split):
    """Evaluate one trained task on the validation or test suite with the penalty removed."""
    from .pool import evaluate_candidates
    output=Path(output).resolve();e=frozen(output)
    # The test suite opens only after validation passed on unchanged artifacts
    if split=='test':
        gate=read(output/'validation_gate.json')
        if not gate['passed']:raise ValueError('Validation did not pass; test suite remains unused')  # keep test unseen
        # Bind the decision to exactly the frozen validation artifacts.
        if gate['validation_hashes']!={str(i):checksum(output/f'validation_{i:02d}'/'evaluation.json') for i in range(6)}:
            raise ValueError('Validation artifacts changed after decision')
    candidate=read(output/f'train_{index:02d}'/'candidate.json')
    config=copy.deepcopy(candidate['config'])
    # Compare objective task outcomes in the same unshaped environment.
    config['environment_kwargs']['rejection_penalty_per_second']=0.
    suite=copy.deepcopy(e['suites'][split])
    if e['smoke_only']:suite['episodes']=2  # smoke runs play two episodes
    evaluate_candidates([candidate],config,suite,output/f'{split}_{index:02d}',probes=False,
                        bootstrap_samples=10 if e['smoke_only'] else 1000)


def decide(output):
    """Apply the validation gate: penalty runs must beat baseline on wins, goals and rejection."""
    output=Path(output).resolve();e=frozen(output)
    rows=[]
    # Gather each task's validation metrics
    for i,t in enumerate(e['tasks']):
        report=read(output/f'validation_{i:02d}'/'evaluation.json')
        m=report['candidates'][0]['validation']
        rows.append(dict(condition=t['condition'],seed=t['seed'],metrics=m))
    average=lambda condition,key:statistics.mean(r['metrics'][key] for r in rows if r['condition']==condition)
    delta={key:average('penalty',key)-average('baseline',key)
           for key in ('win_rate','goal_scored_rate','mean_score_difference','command_rejection_rate','mean_path_length_m','mean_contact_count')}
    paired=sum(next(r for r in rows if r['condition']=='penalty' and r['seed']==s)['metrics']['mean_score_difference']>
               next(r for r in rows if r['condition']=='baseline' and r['seed']==s)['metrics']['mean_score_difference'] for s in (101,102,103))
    criteria=dict(win_rate=delta['win_rate']>=.05,goals=delta['goal_scored_rate']>=.05,
                  paired_goal_difference=paired>=2,rejection=delta['command_rejection_rate']<=-.20,
                  meaningful_movement=average('penalty','mean_path_length_m')>0.1 and average('penalty','mean_contact_count')>0)
    gate=dict(passed=all(criteria.values()),criteria=criteria,deltas=delta,improved_pairs=paired,rows=rows,
        qualification_threshold=.5,smoke_only=e['smoke_only'],
        validation_hashes={str(i):checksum(output/f'validation_{i:02d}'/'evaluation.json') for i in range(6)})
    write(output/'validation_gate.json',gate)
    return gate


def report(output):
    """Write the comparison as CSV, JSON and a Markdown table across splits and tasks."""
    output=Path(output);e=frozen(output);gate=read(output/'validation_gate.json')
    rows=[]
    # Collect every evaluation that ran, per split and task
    for split in ('validation','test'):
        for i,t in enumerate(e['tasks']):  # one row per task
            path=output/f'{split}_{i:02d}'/'evaluation.json'
            if not path.exists():continue  # test stays unrun if validation failed
            candidate=read(path)['candidates'][0]
            rows.append(dict(split=split,condition=t['condition'],seed=t['seed'],metrics=candidate['validation']))
    import csv
    flattened=[dict(split=r['split'],condition=r['condition'],seed=r['seed'],**{k:v for k,v in r['metrics'].items() if isinstance(v,(int,float))}) for r in rows]
    keys=list(dict.fromkeys(k for row in flattened for k in row))
    with (output/'comparison.csv').open('w') as stream:
        writer=csv.DictWriter(stream,keys);writer.writeheader();writer.writerows(flattened)
    write(output/'comparison.json',dict(gate=gate,rows=rows,
        note='All training seeds retained. Episode bootstrap intervals do not estimate training-seed variability.'))
    lines=['# Rejection penalty comparison','',f'Validation progression gate: {gate["passed"]}. Match qualification remains 50% wins.',
        '','| Split | Condition | Seed | Wins | Goals/match | Goal difference | Rejection |','|---|---|---:|---:|---:|---:|---:|']
    # One Markdown table row per evaluation
    for r in rows:
        m=r['metrics'];lines.append(f'| {r["split"]} | {r["condition"]} | {r["seed"]} | {m["win_rate"]:.3f} | '
            f'{m["goal_scored_rate"]:.3f} | {m["mean_score_difference"]:.3f} | {m["command_rejection_rate"]:.3f} |')
    lines+=['','If validation fails, final-test seeds remain unused; redesign offensive learning separately.']
    (output/'comparison.md').write_text('\n'.join(lines)+'\n')


def main():
    """Dispatch create, per-task train/validation/test (Slurm array index), decide or report."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['create','train','validation','test','decide','report'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bundle',type=Path)
    p.add_argument('--diagnostics',type=Path)
    p.add_argument('--index',type=int)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    # Dispatch on the requested action
    if a.action=='create':
        if a.bundle is None or (a.diagnostics is None and not a.smoke):p.error('create needs --bundle and --diagnostics')  # smoke skips diagnostics
        create(a.bundle,a.diagnostics,a.output,steps=32 if a.smoke else 1000000,smoke=a.smoke)
    elif a.action=='decide':print(decide(a.output))
    elif a.action=='report':report(a.output)
    else:
        if a.index is None or not 0<=a.index<6:p.error('--index must be 0..5')  # six frozen tasks
        if a.action=='train':train_task(a.output,a.index)  # otherwise evaluate on that split
        else:evaluate_task(a.output,a.index,a.action)


# Run as a script
if __name__=='__main__':main()

"""Fixed comparisons using the standard campaign task/attempt lifecycle.

This module defines configurations, task plans and collection only. Submission,
execution, retries, status and advancement belong to campaign.py and its controller.
Historical experiment.json directories are read-only dashboard inputs.
"""
from __future__ import annotations
import argparse
import copy
from pathlib import Path

from .experiments import (read, write, checksum, digest, code_fingerprint,
                          initialization, checkpoint_state)

STAGES = ('baseline-evaluation', 'interception-confirm', 'validation')
PREPARATION_STAGES = ('teacher-qualification', 'demonstrations', 'supervised-initialization')


from decision_making.rl.evaluate import evaluation_context


def resolve(c):
    from decision_making.rl.train_ppo import _resolve_config, require_approved_initialization
    from .pool import validate_interface, schedule
    c = copy.deepcopy(c)
    w = c['workflow']
    c['shared_config'] = shared = _resolve_config(c['shared_config'])
    c['evaluation_config'] = common = _resolve_config(c['evaluation_config'])
    # Comparisons may remove reward shaping, never silently change the task.
    expected = copy.deepcopy(shared)
    expected['environment_kwargs']['rejection_penalty_per_second'] = 0.
    if common != _resolve_config(expected):
        raise ValueError('Comparison evaluation must match shared config with rejection cost zero')
    validate_interface(shared, common)
    seeds = c['confirmation_seeds']
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError('Paired seeds must be distinct NumPy seeds')
    conditions = w['conditions']
    if not conditions or len({x['name'] for x in conditions}) != len(conditions):
        raise ValueError('Condition names must be nonempty and unique')
    allowed = w['allowed_differences']
    if not isinstance(allowed, list) or len(set(allowed)) != len(allowed) or any(
            p in ('seed', 'training.total_steps', 'curriculum.reference_steps') or not p for p in allowed):
        raise ValueError('Invalid allowed condition differences')
    if any(not (p.startswith('ppo.') or p=='network.initial_std' or p=='environment_kwargs.rejection_penalty_per_second') for p in allowed):
        raise ValueError('Physical/interface/task differences are not permitted in a fixed comparison')
    for condition in conditions:
        if not condition['name'] or set(condition['overrides']) - set(allowed):
            raise ValueError('Undeclared condition difference')
        condition_config(c, condition, seeds[0])
    for key in ('probe_limit','bootstrap_samples'):
        if type(c['evaluation'].get(key)) is not int or c['evaluation'][key]<1:
            raise ValueError('Invalid evaluation settings')
    suites = [c['evaluation'][name] for name in ('development', 'validation', 'test')]
    ranges = []
    for suite in suites:
        schedule(suite, common)
        a, b = suite['seed_start'], suite['seed_start']+suite['episodes']
        if not 0 <= a < b <= 2**32:raise ValueError('Evaluation seeds exceed NumPy range')
        if any(max(a,x) < min(b,y) for x,y in ranges):
            raise ValueError('Evaluation suites overlap')
        ranges.append((a,b))
    if (shared['training']['evaluation_seed_start'], shared['training']['evaluation_episodes']) != (
            suites[0]['seed_start'], suites[0]['episodes']):
        raise ValueError('Training monitoring must use the common development suite')
    sources = w.get('initializations', {})
    if set(sources) != set(map(str, seeds)):
        raise ValueError('Exactly one paired initialization is required per seed')
    for seed in seeds:
        init = sources[str(seed)]
        if init['mode']=='prepared':
            if init.get('stage')!='supervised-initialization' or init['stage'] not in w.get('preparation',{}):
                raise ValueError('Prepared actor requires a supervised-initialization stage')
            planned=[t for t in w['preparation'][init['stage']] if t['config']['seed']==seed]
            if len(planned)!=1:raise ValueError('Exactly one prepared actor is required per seed')
            validate_interface(_resolve_config(planned[0]['config']),shared)
            continue
        if init['mode'] != 'transfer':
            raise ValueError('Fixed comparison uses verified actor transfer with fresh PPO state')
        state = checkpoint_state(init['source'], init['source_sha256'])
        require_approved_initialization(state)
        saved = _resolve_config(state['config'], checkpoint=True)
        validate_interface(saved, shared)
        if saved['network']['hidden_sizes'] != shared['network']['hidden_sizes']:
            raise ValueError('Initialization architecture differs from shared architecture')
        if saved.get('curriculum') != shared.get('curriculum'):
            raise ValueError('Preserve the initialization curriculum reference and phases')
    for key in ('cpus', 'mem_gb'):
        if type(c['slurm'][key]) is not int or c['slurm'][key] < 1:
            raise ValueError('Invalid Slurm resources')
    if type(c['slurm']['concurrency']) is not int or c['slurm']['concurrency'] < 0:
        raise ValueError('Invalid Slurm concurrency')
    for key in ('min_success_rate','max_rejection_rate','max_success_drop'):
        value = w['qualification'][key]
        if type(value) not in (int,float) or not __import__('math').isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Invalid qualification threshold')
    prep = w.get('preparation', {})
    if set(prep) - set(PREPARATION_STAGES) or any(not isinstance(v,list) or not v for v in prep.values()):
        raise ValueError('Invalid preparation stages')
    kinds=dict(zip(PREPARATION_STAGES,PREPARATION_STAGES))
    for stage,planned in prep.items():
        for t in planned:
            if t['kind']!=kinds[stage]:raise ValueError('Preparation task kind must match its stage')
            t['config']=_resolve_config(t['config'])
    w['stages'] = [s for s in PREPARATION_STAGES if s in prep] + list(STAGES)
    c['code_fingerprint'] = code_fingerprint()
    c['comparison_contract'] = dict(shared_config_sha256=digest(shared),
        evaluation_suite_id=digest(evaluation_context(common)),
        allowed_differences=allowed, conditions=conditions,
        paired_sources={s: x.get('source_sha256', 'prepared:'+x.get('stage','')) for s,x in sources.items()},
        evaluation_suites=c['evaluation'])
    return c


def condition_config(c, condition, seed):
    from decision_making.rl.train_ppo import _resolve_config
    config = copy.deepcopy(c['shared_config'])
    for path, value in condition['overrides'].items():
        if path not in c['workflow']['allowed_differences']:
            raise ValueError('Undeclared condition difference: '+path)
        target = config
        parts = path.split('.')
        for key in parts[:-1]:
            if key not in target or not isinstance(target[key],dict):
                raise ValueError('Unknown condition field: '+path)
            target = target[key]
        if parts[-1] not in target:
            raise ValueError('Unknown condition field: '+path)
        target[parts[-1]] = value
    config['seed'] = seed
    return _resolve_config(config)


def paired_initializations(c, root):
    from .campaign import stage_result
    result={}
    for seed,source in c['workflow']['initializations'].items():
        if source['mode']=='prepared':
            collected=stage_result(root,source['stage'])
            matches=[a for a in collected['artifacts'] if a['seed']==int(seed)]
            if not collected.get('target_met') or len(matches)!=1:
                raise ValueError('Qualified prepared actor required')
            source=initialization(matches[0]['checkpoint'],reset_exploration=True)
            if source['source_sha256']!=matches[0]['checkpoint_sha256']:
                raise ValueError('Prepared actor changed')
        if checksum(source['source'])!=source['source_sha256']:
            raise ValueError('Paired initialization changed')
        result[seed]=source
    return result


def source_candidates(c, root):
    sources=paired_initializations(c,root)
    return [dict(id=f'initial:seed{seed}', seed=seed, role='initial_reference',
        checkpoint=sources[str(seed)]['source'], checkpoint_sha256=sources[str(seed)]['source_sha256'])
        for seed in c['confirmation_seeds']]


def tasks(c, root, stage):
    from .campaign import stage_result
    w = c['workflow']
    if stage not in w['stages']:
        raise ValueError('Stage is not part of this campaign')
    position = w['stages'].index(stage)
    if position:
        previous = stage_result(root,w['stages'][position-1])
        if previous.get('target_met') is False:
            raise ValueError('Prerequisite qualification unmet; no downstream jobs')
    if stage in PREPARATION_STAGES:
        return copy.deepcopy(w['preparation'][stage])
    if stage == 'baseline-evaluation':
        return [dict(kind='evaluate', candidates=source_candidates(c, root), config=c['evaluation_config'],
                     suite=c['evaluation']['development'], probes=False)]
    if stage == 'interception-confirm':
        return [dict(kind='train', config=condition_config(c,condition,seed),
                     condition=condition['name'], seed=seed, role='PPO_training',
                     initialization=paired_initializations(c,root)[str(seed)],
                     evaluation_config=c['evaluation_config'])
                for condition in w['conditions'] for seed in c['confirmation_seeds']]
    if stage == 'validation':
        candidates=stage_result(root,'interception-confirm')['candidates']
        return [dict(kind='evaluate', candidates=candidates+source_candidates(c, root), config=c['evaluation_config'],
                     suite=c['evaluation']['validation'], probes=False)]
    raise ValueError('Unknown comparison stage')


def qualifies(metrics, baseline, rules):
    return (metrics['success_rate'] >= rules['min_success_rate']
            and metrics['command_rejection_rate'] <= rules['max_rejection_rate']
            and metrics['success_rate'] >= baseline['success_rate']-rules['max_success_drop'])


def collect(c, root, stage, outputs):
    from .campaign import training_collection
    rules=c['workflow']['qualification']
    if stage in PREPARATION_STAGES:
        return dict(format_version=1,stage=stage,artifacts=[o.get('artifacts',{}) for o in outputs],
                    target_met=all(o.get('target_met',True) for o in outputs))
    if stage=='interception-confirm':
        return training_collection(stage,[x for o in outputs for x in o['candidates']])
    evaluation=outputs[0]['evaluation']
    candidates=copy.deepcopy(evaluation['candidates'])
    references={p['seed']:p['validation'] for p in candidates if p.get('role')=='initial_reference'}
    checked=[]
    for p in candidates:
        if stage=='baseline-evaluation' or p.get('role')!='initial_reference':
            p['qualified']=qualifies(p['validation'],references[p['seed']],rules)
            checked.append(p)
        else:
            p['qualified']=False
    met=all(p['qualified'] for p in checked) if stage=='baseline-evaluation' else any(p['qualified'] for p in checked)
    if c['workflow'].get('smoke_only',False):
        met = stage=='baseline-evaluation' # smoke can exercise PPO, never qualify final models
        for p in checked:
            p['qualified']=False
    identity_config=copy.deepcopy(c['evaluation_config'])
    suite=c['evaluation']['development' if stage=='baseline-evaluation' else 'validation']
    identity_config['training'].update(evaluation_seed_start=suite['seed_start'],evaluation_episodes=suite['episodes'])
    result=dict(format_version=1,stage=stage,candidates=candidates,evaluation=evaluation,
                suite_id=digest(evaluation_context(identity_config)), target_met=met,
                reason=None if met else 'Qualification unmet; thresholds unchanged')
    if stage=='validation':
        import shutil
        destination=root/stage/'export';destination.mkdir(exist_ok=True)
        inventory=[]
        for p in candidates:
            source=Path(p['checkpoint'])
            if checksum(source)!=p['checkpoint_sha256']:raise ValueError('Actor changed before export')
            target=destination/(p['id'].replace(':','_')+'.pt')
            if target.exists():
                if checksum(target)!=p['checkpoint_sha256']:raise ValueError('Frozen export changed')
            else:shutil.copyfile(source,target)
            inventory.append(dict(p,checkpoint=str(target)))
        write(destination/'pool.json',dict(selected=inventory,qualification='Per-policy qualified flag; simulation review only'))
        summary={}
        for condition in c['workflow']['conditions']:
            group=[p for p in checked if p.get('condition')==condition['name']]
            summary[condition['name']]=dict(seeds=[p['seed'] for p in group],
                qualified_seeds=[p['seed'] for p in group if p['qualified']],
                mean_metrics={k:sum(p['validation'][k] for p in group)/len(group) for k in
                    ('success_rate','command_rejection_rate','mean_return')})
        reference_name=c['workflow']['conditions'][0]['name']
        controls={p['seed']:p['validation'] for p in checked if p.get('condition')==reference_name}
        paired=[dict(condition=p['condition'],seed=p['seed'],reference=reference_name,
            differences={k:p['validation'][k]-controls[p['seed']][k] for k in
                ('success_rate','command_rejection_rate','mean_return')}) for p in checked]
        write(root/'comparison.json',dict(contract=c['comparison_contract'],candidates=candidates,
              condition_summary=summary,paired_differences=paired,
              target_met=met, all_seeds_retained=True, final_test_consumed=False))
    return result


def create(output, *, initializations, shared_config, seed_start, smoke=False):
    """Materialize a penalty-sweep config, without preparing or submitting jobs."""
    from decision_making.rl.train_ppo import _resolve_config
    output=Path(output).resolve()
    if output.exists():raise FileExistsError(output)
    shared=copy.deepcopy(shared_config)
    shared['training'].update(total_steps=32 if smoke else 102400,evaluate_every_updates=1,
        checkpoint_every_updates=1,evaluation_seed_start=seed_start,evaluation_episodes=2 if smoke else 100)
    shared['early_stopping']['enabled']=False
    shared['environment_kwargs']['rejection_penalty_per_second']=0.
    shared['training']['diagnostics']=True
    if smoke:
        shared['ppo'].update(rollout_steps=16,batch_size=8,update_epochs=1)
        shared['execution']=dict(rollout_workers=1,evaluation_workers=1)
    shared=_resolve_config(shared)
    if not smoke:
        if (shared['environment']!='interception_2d' or shared['interface_version']!=5
                or shared['network']!=dict(hidden_sizes=[128]*4,initial_std=.1)
                or shared.get('curriculum',{}).get('reference_steps')!=1000000):
            raise ValueError('Production recipe requires the original 4x128 four-action curriculum')
        for seed,path in initializations.items():
            state=checkpoint_state(path)
            p=state.get('transfer_provenance',{})
            if (state['environment_steps']!=0 or state['update_count']!=0 or not p.get('passed')
                    or p.get('kind')!='supervised_actor_initialization'):
                raise ValueError('Production recipe requires qualified zero-step supervised actors')
    c=dict(format_version=2,device='cpu',search_seed=0,confirmation_seeds=[101,102,103],
        shared_config=shared,evaluation_config=copy.deepcopy(shared),
        evaluation={name:dict(seed_start=seed_start+offset,episodes=2 if smoke else count)
            for name,offset,count in [('development',0,100),('validation',10000,300),('test',20000,600)]},
        slurm=dict(partition='compsci',cpus=8,mem_gb=8,time='1-00:00:00',concurrency=0,account=None,gres=None),
        workflow=dict(type='fixed-comparison',smoke_only=smoke,
            conditions=[dict(name=f'penalty_{str(rate).replace(".","_")}',
                overrides={'environment_kwargs.rejection_penalty_per_second':rate}) for rate in (0.,.1,.5,1.)],
            allowed_differences=['environment_kwargs.rejection_penalty_per_second'],
            initializations={str(s):initialization(path,reset_exploration=True) for s,path in initializations.items()},
            qualification=dict(min_success_rate=.8,max_rejection_rate=.05,max_success_drop=.05)))
    c['evaluation'].update(probe_limit=1024,bootstrap_samples=10 if smoke else 1000)
    resolved=resolve(c)
    output.mkdir(parents=True)
    write(output/'campaign.json',resolved)
    write(output/'comparison_contract.json',resolved['comparison_contract'])
    return output


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True,help='shared training configuration')
    p.add_argument('--initializations',type=Path,required=True,help='JSON mapping paired seed to saved actor')
    p.add_argument('--seed-start',type=int,required=True)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args(argv)
    from decision_making.rl.train_ppo import load_config
    create(a.output,initializations=read(a.initializations),shared_config=load_config(a.config),seed_start=a.seed_start,smoke=a.smoke)
    print('Use campaign prepare/run-task/collect and the existing controller for this campaign.')


if __name__=='__main__':main()

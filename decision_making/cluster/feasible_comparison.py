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
    if c.get('workflow', {}).get('comparison_kind') == 'action-interface':
        return resolve_action_comparison(c)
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
    if c['workflow'].get('comparison_kind') == 'action-interface':
        return action_tasks(c, root, stage)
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
    if c['workflow'].get('comparison_kind') == 'action-interface':
        return collect_action_comparison(c, root, stage, outputs)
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
    p.add_argument('--comparison-kind', choices=['penalty', 'action-interface'], default='penalty')
    p.add_argument('--config',type=Path,help='shared training configuration')
    p.add_argument('--initializations',type=Path,help='JSON mapping paired seed to saved actor')
    p.add_argument('--seed-start',type=int,required=True)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args(argv)
    from decision_making.rl.train_ppo import load_config
    if a.comparison_kind == 'action-interface':
        create_action_comparison(a.output, seed_start=a.seed_start, smoke=a.smoke)
    else:
        if a.initializations is None or a.config is None:
            p.error('Penalty comparison requires --config and --initializations')
        create(a.output,initializations=read(a.initializations),shared_config=load_config(a.config),seed_start=a.seed_start,smoke=a.smoke)
    print('Use campaign prepare/run-task/collect and the existing controller for this campaign.')




# The action comparison is deliberately separate from the historical penalty
# contract. Its recipe is fixed; interface overrides are never accepted.
ACTION_STAGES = ('interception-confirm', 'interception-evaluation', 'return-confirm',
                 'validation', 'match-probe')
ACTION_CONDITIONS = ('xy', 'xy_velocity')
ACTION_SUITES = ('interception-development', 'return-development',
                 'interception-evaluation', 'validation', 'match-probe',
                 'return-preparation', 'match-preparation', 'test')


def action_config(c, condition, stage, seed=0, *, evaluation=False):
    from decision_making.rl.train_ppo import load_config, _resolve_config
    if condition not in ACTION_CONDITIONS or stage not in ('interception', 'return', 'match'):
        raise ValueError('Unknown native action condition/stage')
    config = load_config(Path(__file__).resolve().parents[1]/'rl/configs'/f'{stage}_2d.json')
    config.pop('curriculum', None)
    config['seed'] = seed
    config['interface_version'] = 5 if condition == 'xy_velocity' else 3 if stage == 'interception' else 4
    smoke = c['workflow'].get('smoke_only', False)
    config['network'] = dict(hidden_sizes=[4, 4] if smoke else [128]*4, initial_std=.1)
    config['environment_kwargs'] = dict(frame_skip=10, episode_seconds=(.04 if smoke else
        3. if stage == 'interception' else 10. if stage == 'return' else 30.),
        workspace=dict(bounds_m=[[.059864, .603076], [.060245, .634445]], margin_m=.002),
        action_mode=condition, rejection_penalty_per_second=0. if evaluation else .5,
        limits=dict(max_speed=1.5, max_acceleration=7., max_acceleration_x=7., max_acceleration_y=7.))
    if stage == 'match':
        config['environment_kwargs'].update(opponent_speed=1.5, opponent_acceleration=7.)
    else:
        config['environment_kwargs'].update(shot_mixture=dict(direct=.4, left_bank=.3, right_bank=.3),
            shot_speed_range=[.6, 1.4], launch_y_range=[.75, 1.15],
            scenario_mixture=({'ordinary':4/7, 'fast':3/7} if stage == 'interception' else
                dict(ordinary=.4, fast=.3, possession=.2, recovery=.1)),
            possession_stationary_probability=.5, randomize_mallet=True)
        if stage == 'return':
            config['environment_kwargs']['return_bonus'] = .25
    suite = c['evaluation'][stage+'-development' if stage != 'match' else 'match-probe']
    config['training'].update(total_steps=16 if smoke else 1000000,
        evaluate_every_updates=1 if smoke else 10, checkpoint_every_updates=1 if smoke else 10,
        evaluation_seed_start=suite['seed_start'], evaluation_episodes=suite['episodes'], diagnostics=True)
    config['early_stopping']['enabled'] = False
    if smoke:
        config['ppo'].update(rollout_steps=8, batch_size=8, update_epochs=1)
        config['execution'] = dict(rollout_workers=1, evaluation_workers=1)
    return _resolve_config(config)


def action_task_context(config, suite):
    native = copy.deepcopy(config)
    native['training'].update(evaluation_seed_start=suite['seed_start'], evaluation_episodes=suite['episodes'])
    context = copy.deepcopy(evaluation_context(native))
    # Only the two declared action fields may be excluded. Observation semantics,
    # environment parameters and the full reset/serving schedule remain hashed.
    context.pop('interface_version')
    context['environment_kwargs'].pop('action_mode')
    context['source_fingerprint'] = code_fingerprint()
    return context


def tensor_digest(state):
    import hashlib
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        array = value.detach().cpu().numpy()
        h.update(key.encode()); h.update(str(array.shape).encode()); h.update(array.tobytes())
    return h.hexdigest()


def matched_components(a, b):
    import torch
    left, right = a['agent']['network'], b['agent']['network']
    actor_keys = [k for k in left if k.startswith('actor.')]
    head = actor_keys[-2:]
    if any(not torch.equal(left[k], right[k][:2] if k in head else right[k]) for k in left if k != 'log_std'):
        raise ValueError('Paired random actor/critic components differ')
    if any(torch.count_nonzero(right[k][2:]) for k in head):
        raise ValueError('Additional random velocity outputs must be zero')
    for state in (a, b):
        if state['environment_steps'] or state['update_count'] or state['agent']['optimizer']['state']:
            raise ValueError('Random checkpoints must have zero counters and empty optimizers')
        if not torch.allclose(state['agent']['network']['log_std'].exp(), torch.tensor(.1)):
            raise ValueError('Random exploration must be 0.1')
    common = {k:v for k,v in left.items() if k != 'log_std'}
    return dict(matched_components_sha256=tensor_digest(common),
                velocity_head_sha256=tensor_digest({k:right[k][2:] for k in head}),
                actor_parameters={name:sum(v.numel() for k,v in state['agent']['network'].items()
                    if k.startswith('actor.')) for name,state in zip(ACTION_CONDITIONS,(a,b))},
                total_parameters={name:sum(v.numel() for v in state['agent']['network'].values())
                    for name,state in zip(ACTION_CONDITIONS,(a,b))})


def resolve_action_comparison(c):
    from decision_making.cluster.pool import schedule
    from decision_making.rl.train_ppo import _resolve_config, make_env
    from decision_making.rl.transfer import planned_xy_interface
    c = copy.deepcopy(c)
    w = c['workflow']
    if (w['conditions'] != list(ACTION_CONDITIONS) or w.get('allowed_differences') !=
            ['interface_version', 'environment_kwargs.action_mode']):
        raise ValueError('Only the declared native interface pair is permitted')
    if c['confirmation_seeds'] != [101, 102, 103]:
        raise ValueError('Action comparison requires all three paired seeds')
    if set(c['evaluation']) != set(ACTION_SUITES) | {'probe_limit', 'bootstrap_samples'}:
        raise ValueError('Missing or undeclared action comparison schedules')
    ranges = []
    for name in ACTION_SUITES:
        suite = c['evaluation'][name]
        schedule(suite)
        a, b = suite['seed_start'], suite['seed_start']+suite['episodes']
        expected = 100 if name.endswith('development') else 600 if name == 'test' else 300
        if suite['episodes'] != (6 if w.get('smoke_only') else expected):
            raise ValueError('Action comparison episode budget changed')
        if b > 2**32 or any(max(a,x) < min(b,y) for x,y in ranges):
            raise ValueError('Action comparison schedules overlap or exceed NumPy seeds')
        ranges.append((a,b))
    native, shared = {}, {}
    for stage in ('interception', 'return', 'match'):
        native[stage] = {}
        for condition in ACTION_CONDITIONS:
            expected = action_config(c, condition, stage)
            if _resolve_config(c['stage_configs'][stage][condition]) != expected:
                raise ValueError('Undeclared physical/task/PPO/interface configuration difference')
            config = action_config(c, condition, stage, evaluation=True)
            env = make_env(config)
            try:
                fields, actions = planned_xy_interface(config, env)
                native[stage][condition] = dict(interface_version=config['interface_version'],
                    observations=[f.name for f in fields], actions=[vars(a) for a in actions],
                    timestep=env.physics.model.opt.timestep)
                if env.physics.model.opt.timestep != .002:
                    raise ValueError('Comparison physics timestep must be 0.002 seconds')
                hidden = config['network']['hidden_sizes']
                actor_sizes, critic_sizes = [len(fields), *hidden, len(actions)], [len(fields), *hidden, 1]
                actor_count = sum((a+1)*b for a,b in zip(actor_sizes,actor_sizes[1:]))
                critic_count = sum((a+1)*b for a,b in zip(critic_sizes,critic_sizes[1:]))
                native[stage][condition]['parameter_counts'] = dict(actor=actor_count, critic=critic_count,
                    exploration=len(actions), total=actor_count+critic_count+len(actions))
                if len(fields) != (8 if stage == 'interception' else 12):
                    raise ValueError('Unexpected observation semantics')
            finally:
                env.close()
        if native[stage]['xy']['observations'] != native[stage]['xy_velocity']['observations']:
            raise ValueError('Paired observation semantics differ')
        suites = (['interception-development','interception-evaluation'] if stage == 'interception' else
                  ['return-development','validation'] if stage == 'return' else ['match-probe'])
        for name in suites:
            contexts = [action_task_context(action_config(c, mode, stage, evaluation=True), c['evaluation'][name])
                        for mode in ACTION_CONDITIONS]
            if contexts[0] != contexts[1]:
                raise ValueError('Paired task schedules differ')
            shared[name] = digest(contexts[0])
    pairs = {}
    if set(w['initializations']) != set(map(str, c['confirmation_seeds'])):
        raise ValueError('Missing paired random seeds')
    for seed in c['confirmation_seeds']:
        sources = w['initializations'][str(seed)]
        if set(sources) != set(ACTION_CONDITIONS):
            raise ValueError('Missing native random initialization')
        states = []
        for condition in ACTION_CONDITIONS:
            init = sources[condition]
            if init['mode'] != 'matched-random':
                raise ValueError('Action comparison starts from random native actors')
            state = checkpoint_state(init['source'], init['source_sha256'])
            if state.get('transfer_provenance') or state['config'] != action_config(c, condition, 'interception', seed):
                raise ValueError('Random initialization config/lineage changed')
            states.append(state)
        pairs[str(seed)] = matched_components(*states)
    if w['qualification'] != dict(min_success_rate=.4, min_return=0., max_conceded_rate=.25,
                                 max_rejection_rate=.05, max_success_drop=.05):
        raise ValueError('Action comparison qualification changed')
    for key in ('cpus', 'mem_gb'):
        if type(c['slurm'][key]) is not int or c['slurm'][key] < 1:
            raise ValueError('Invalid Slurm resources')
    if type(c['slurm']['concurrency']) is not int or c['slurm']['concurrency'] < 0:
        raise ValueError('Invalid Slurm concurrency')
    for key in ('probe_limit', 'bootstrap_samples'):
        if type(c['evaluation'][key]) is not int or c['evaluation'][key] < 1:
            raise ValueError('Invalid evaluation settings')
    w['stages'] = list(ACTION_STAGES)
    c['comparison_contract'] = dict(kind='action-interface', native_interfaces=native,
        task_suite_ids=shared, matched_initialization=pairs,
        initializations=copy.deepcopy(w['initializations']), evaluation_suites=c['evaluation'],
        stage_configs_sha256=digest(c['stage_configs']), all_seeds_required=True,
        qualification=w['qualification'], critic_seeds={str(s):700000+s for s in c['confirmation_seeds']},
        code_fingerprint=code_fingerprint())
    c['code_fingerprint'] = code_fingerprint()
    return c


def create_action_comparison(output, *, seed_start, smoke=False):
    """Prepare native zero-step inputs; orchestration stays in campaign.py."""
    import torch
    from decision_making.rl.ppo_agent import PPOAgent
    from decision_making.rl.train_ppo import save_checkpoint
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    c = dict(format_version=2, device='cpu', search_seed=0, confirmation_seeds=[101,102,103],
        evaluation={name:dict(seed_start=seed_start+i*10000,
            episodes=6 if smoke else 100 if name.endswith('development') else 600 if name=='test' else 300)
            for i,name in enumerate(ACTION_SUITES)},
        slurm=dict(partition='compsci', cpus=8, mem_gb=8, time='1-00:00:00', concurrency=0, account=None, gres=None),
        workflow=dict(type='fixed-comparison', comparison_kind='action-interface', smoke_only=smoke,
            conditions=list(ACTION_CONDITIONS), allowed_differences=['interface_version','environment_kwargs.action_mode'],
            initializations={}, qualification=dict(min_success_rate=.4,min_return=0.,max_conceded_rate=.25,
                max_rejection_rate=.05,max_success_drop=.05)))
    c['evaluation'].update(probe_limit=1024, bootstrap_samples=10 if smoke else 1000)
    c['stage_configs'] = {stage:{mode:action_config(c,mode,stage) for mode in ACTION_CONDITIONS}
                          for stage in ('interception','return','match')}
    for seed in c['confirmation_seeds']:
        configs = [action_config(c,mode,'interception',seed) for mode in ACTION_CONDITIONS]
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            a = PPOAgent(8,2,configs[0]); b = PPOAgent(8,4,configs[1])
            left, right = a.network.actor.state_dict(), b.network.actor.state_dict()
            with torch.no_grad():
                for key in left:
                    if right[key].shape == left[key].shape:
                        right[key].copy_(left[key])
                    else:
                        right[key].zero_(); right[key][:2].copy_(left[key])
            b.network.actor.load_state_dict(right)
            b.network.critic.load_state_dict(a.network.critic.state_dict())
            sources = {}
            for mode,agent,config in zip(ACTION_CONDITIONS,(a,b),configs):
                path = output/'initializations'/f'{mode}_{seed}.pt'
                save_checkpoint(path, agent, config, environment_steps=0, update_count=0, best_success_rate=0.)
                sources[mode] = dict(initialization(path), mode='matched-random')
            c['workflow']['initializations'][str(seed)] = sources
    c = resolve(c)
    write(output/'campaign.json',c)
    write(output/'comparison_contract.json',c['comparison_contract'])
    return output


def action_tasks(c, root, stage):
    from .campaign import stage_result
    if stage not in ACTION_STAGES:
        raise ValueError('Stage is not part of this comparison')
    position = ACTION_STAGES.index(stage)
    if position:
        previous = stage_result(root,ACTION_STAGES[position-1])
        if not previous.get('execution_complete'):
            raise ValueError('Execution prerequisite unmet')
    tasks = []
    for mode in ACTION_CONDITIONS:
        def config(kind, seed=0):
            return action_config(c,mode,kind,seed,evaluation=True)
        if stage in ('interception-confirm','return-confirm'):
            kind = 'interception' if stage == 'interception-confirm' else 'return'
            for seed in c['confirmation_seeds']:
                if kind == 'interception':
                    init = c['workflow']['initializations'][str(seed)][mode]
                else:
                    parents = stage_result(root,'interception-confirm')['candidates']
                    parent = next(p for p in parents if p['seed']==seed and p['condition']==mode)
                    init = dict(initialization(parent['checkpoint'],reset_exploration=True),
                        critic_seed=c['comparison_contract']['critic_seeds'][str(seed)],
                        diagnostic_seed_start=c['evaluation']['return-preparation']['seed_start'],
                        source_candidate_id=parent['id'])
                tasks.append(dict(kind='train', condition=mode, seed=seed, role='fixed_budget_training',
                    config=action_config(c,mode,kind,seed), initialization=init, evaluation_config=config(kind,seed)))
        else:
            source_stage = 'interception-confirm' if stage == 'interception-evaluation' else 'return-confirm'
            candidates = [copy.deepcopy(p) for p in stage_result(root,source_stage)['candidates'] if p['condition']==mode]
            if stage == 'match-probe':
                candidates = [dict(id=p['id'], condition=mode, seed=p['seed'], role='frozen_match_probe',
                    checkpoint=p['checkpoint'], checkpoint_sha256=p['checkpoint_sha256']) for p in candidates]
            if stage == 'validation':
                for p in candidates[:]:
                    path = Path(p['run_directory']).parents[1]/'initialization/initialized.pt'
                    candidates.append(dict(id='pre-return:'+p['id'], condition=mode, seed=p['seed'],
                        role='pre_return_reference', checkpoint=str(path), checkpoint_sha256=checksum(path)))
            kind = 'interception' if stage == 'interception-evaluation' else 'match' if stage == 'match-probe' else 'return'
            tasks.append(dict(kind='evaluate', condition=mode, candidates=candidates, config=config(kind),
                suite=c['evaluation'][stage], probes=False, evaluation_proxy=stage=='match-probe',
                diagnostic_seed_start=c['evaluation']['match-preparation']['seed_start']))
    return tasks


def evaluation_proxies(task, root):
    """Native return->match adapters create evaluation-only actors, never PPO jobs."""
    from decision_making.rl.transfer import transfer_checkpoint
    task = copy.deepcopy(task)
    for p in task['candidates']:
        if checksum(p['checkpoint']) != p['checkpoint_sha256']:
            raise ValueError('Probe source changed')
        original, original_hash = p['checkpoint'], p['checkpoint_sha256']
        config = copy.deepcopy(task['config']); config['seed'] = p['seed']
        checkpoint = transfer_checkpoint(original, config, root/p['id'].replace(':','_'),
            diagnostic_seed_start=task['diagnostic_seed_start'])
        if read(checkpoint.parent/'transfer.json')['source_sha256'] != original_hash:
            raise ValueError('Probe source changed during native adaptation')
        p.update(checkpoint=str(checkpoint), checkpoint_sha256=checksum(checkpoint),
            probe_source_checkpoint=original, probe_source_sha256=original_hash, evaluation_only=True)
    return task


def collect_action_comparison(c, root, stage, outputs):
    from .campaign import stage_result
    candidates = [copy.deepcopy(p) for o in outputs for p in o.get('candidates',o.get('evaluation',{}).get('candidates',[]))]
    expected = 12 if stage == 'validation' else 6
    if len(candidates) != expected or len({p['id'] for p in candidates}) != expected:
        raise ValueError('All paired lineages must be collected exactly once')
    for mode in ACTION_CONDITIONS:
        for seed in c['confirmation_seeds']:
            group = [p for p in candidates if p['condition']==mode and p['seed']==seed]
            if len(group) != (2 if stage=='validation' else 1):
                raise ValueError('Missing paired lineage')
    result = dict(format_version=1, stage=stage, candidates=candidates, execution_complete=True,
                  qualification_status='not assessed', target_met=True,
                  advancement_basis='execution prerequisites; no performance selection')
    if stage.endswith('confirm'):
        for p in candidates:
            kind = 'interception' if stage.startswith('interception') else 'return'
            name = kind+'-development'
            p['task_suite_id'] = c['comparison_contract']['task_suite_ids'][name]
    else:
        result['evaluations'] = [o['evaluation'] for o in outputs]
        for p in candidates:
            p['task_suite_id'] = c['comparison_contract']['task_suite_ids'][stage]
        if stage == 'interception-evaluation':
            for p in candidates:
                p['interception_qualification'] = dict(passed=p['validation']['success_rate'] >= .8,
                    diagnostic_only=True, advancement='all seeds retained')
        if stage == 'validation':
            references = {(p['condition'],p['seed']):p['validation'] for p in candidates if p.get('role')=='pre_return_reference'}
            rules = c['workflow']['qualification']
            for p in candidates:
                if p.get('role') == 'pre_return_reference':
                    continue
                v, base = p['validation'], references[p['condition'],p['seed']]
                p['experimental_eligible'] = bool(not c['workflow']['smoke_only'] and
                    v['successful_return_rate'] >= rules['min_success_rate'] and v['mean_return'] >= rules['min_return'] and
                    v['goal_conceded_rate'] <= rules['max_conceded_rate'] and
                    v['command_rejection_rate'] <= rules['max_rejection_rate'] and
                    v['successful_return_rate'] >= base['successful_return_rate']-rules['max_success_drop'])
            result['qualification_status'] = 'recorded; apply after match probe'
        if stage == 'match-probe':
            validation = copy.deepcopy(stage_result(root,'validation')['candidates'])
            finals = [p for p in validation if p.get('role')!='pre_return_reference']
            for p in finals:
                p['qualified'] = p['experimental_eligible']
                p['match_probe'] = next(q for q in candidates if q['id']==p['id'])
            result['target_met'] = any(p['qualified'] for p in finals)
            result['qualification_status'] = 'experimental eligibility; simulation only'
            # Export every final native return actor. Proxies are diagnostics only.
            import shutil
            destination = root/stage/'export'; destination.mkdir(parents=True,exist_ok=True)
            for p in finals:
                target = destination/(p['id'].replace(':','_')+'.pt')
                if checksum(p['checkpoint']) != p['checkpoint_sha256']:
                    raise ValueError('Final actor changed before export')
                if target.exists() and checksum(target) != p['checkpoint_sha256']:
                    raise ValueError('Frozen export changed')
                if not target.exists():
                    shutil.copyfile(p['checkpoint'],target)
                p['checkpoint'] = str(target)
                p['export_note'] = 'Native v4 .pt; NumPy export unsupported' if p['condition']=='xy' else 'Native v5'
            write(destination/'pool.json',dict(selected=finals,qualification=result['qualification_status']))
            import numpy as np
            metrics = ('successful_return_rate','goal_scored_rate','goal_conceded_rate','mean_return',
                       'timeout_rate','command_rejection_rate','mean_path_length_m','mean_stationary_seconds','mean_contact_count')
            paired = []
            for seed in c['confirmation_seeds']:
                a,b = [next(p for p in finals if p['condition']==mode and p['seed']==seed) for mode in ACTION_CONDITIONS]
                paired.append(dict(seed=seed, direction='xy_velocity minus xy',
                    return_differences={k:b['validation'][k]-a['validation'][k] for k in metrics
                        if k in a['validation'] and k in b['validation']},
                    match_differences={k:b['match_probe']['validation'][k]-a['match_probe']['validation'][k]
                        for k in ('win_rate','loss_rate','draw_rate','mean_score_difference')}))
            summary = {}
            for mode in ACTION_CONDITIONS:
                group = [p for p in finals if p['condition']==mode]
                summary[mode] = {k:dict(per_seed=[p['validation'][k] for p in group],
                    mean=float(np.mean([p['validation'][k] for p in group])),
                    seed_std=float(np.std([p['validation'][k] for p in group],ddof=1)))
                    for k in metrics if all(k in p['validation'] for p in group)}
                summary[mode]['match'] = {k:dict(per_seed=[p['match_probe']['validation'][k] for p in group],
                    mean=float(np.mean([p['match_probe']['validation'][k] for p in group])),
                    seed_std=float(np.std([p['match_probe']['validation'][k] for p in group],ddof=1)))
                    for k in ('win_rate','loss_rate','draw_rate','mean_score_difference')}
            write(root/'comparison.json',dict(contract=c['comparison_contract'], candidates=finals,
                pre_return_references=[p for p in validation if p.get('role')=='pre_return_reference'],
                condition_summary=summary, paired_differences=paired, target_met=result['target_met'],
                all_seeds_retained=True, final_test_consumed=False,
                uncertainty='Seed variation reported separately; episode bootstrap intervals remain in each validation record'))
    return result


if __name__=='__main__':main()

# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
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
        return resolve_action_resweep(c) if c['workflow'].get('search') else resolve_action_comparison(c)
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
        return resweep_tasks(c, root, stage) if c['workflow'].get('search') else action_tasks(c, root, stage)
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
        return collect_action_resweep(c, root, stage, outputs) if c['workflow'].get('search') else collect_action_comparison(c, root, stage, outputs)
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
    p.add_argument('--search',action='store_true',help='Paired interception and return re-sweeps (action-interface only)')
    a=p.parse_args(argv)
    from decision_making.rl.train_ppo import load_config
    if a.comparison_kind == 'action-interface':
        if a.search:
            create_action_resweep(a.output, seed_start=a.seed_start, smoke=a.smoke)
        else:
            create_action_comparison(a.output, seed_start=a.seed_start, smoke=a.smoke)
    else:
        if a.search:
            p.error('--search requires --comparison-kind action-interface')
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
        action_mode=condition, rejection_penalty_per_second=0. if evaluation else .5)
    profile = c['workflow'].get('motion_profile')
    if profile not in (None, 'tuned-11-11-7'):
        raise ValueError('Unknown action comparison motion profile')
    from dataclasses import asdict
    from decision_making.physics.gantry_motion import MotionLimits
    config['environment_kwargs']['limits'] = {k:v for k,v in asdict(MotionLimits()).items() if k.startswith('max_')}
    if profile is None and not c['workflow'].get('search'):
        # Frozen v1 fixed comparisons predate the canonical tuned motion limits.
        config['environment_kwargs']['limits'].update(max_acceleration=7., max_acceleration_x=7., max_acceleration_y=7.)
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


def matched_components(a, b, *, initial_std=.1):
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
        if not torch.allclose(state['agent']['network']['log_std'].exp(), torch.tensor(initial_std)):
            raise ValueError('Random exploration differs from its declared initialization')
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
            motion_profile='tuned-11-11-7',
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
        if task.get('native_architecture'):
            config['network'] = copy.deepcopy(checkpoint_state(original, original_hash)['config']['network'])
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
            export_action_actors(root/stage/'export',finals,result['qualification_status'])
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


# Opt-in stage-wise search. Existing fixed manifests retain their original recipe.
RESWEEP_STAGES = ('interception-search', 'interception-evaluation', 'return-search',
                 'selection', 'interception-confirm', 'parents', 'return-confirm', 'validation', 'match-probe')
RESWEEP_SUITES = ('interception-development', 'return-development', 'interception-ranking',
                 'return-ranking', 'parents', 'validation', 'match-probe',
                 'return-preparation', 'match-preparation', 'test')
RESWEEP_SPACE = {
    'ppo.learning_rate': dict(type='float', low=1e-5, high=3e-3, log=True),
    'ppo.gamma': dict(type='categorical', choices=[.97, .99, .995]),
    'ppo.gae_lambda': dict(type='float', low=.9, high=.99),
    'ppo.clip_epsilon': dict(type='float', low=.1, high=.3),
    'ppo.rollout_steps': dict(type='categorical', choices=[1024, 2048, 4096]),
    'ppo.batch_size': dict(type='categorical', choices=[32, 64, 128]),
    'ppo.update_epochs': dict(type='categorical', choices=[3, 5, 10]),
    'network.initial_std': dict(type='categorical', choices=[.05, .1, .2, .4, __import__('math').exp(-.5), .8])}
RETURN_RULES = dict(min_success_rate=.4, min_return=0., max_conceded_rate=.25,
                    max_rejection_rate=.05, max_success_drop=.05)


def resweep_spec(smoke=False):
    """Same frozen proposal table for both interfaces, independent of job order."""
    import optuna
    from .sweep import sample_config
    from decision_making.rl.train_ppo import load_config
    base = load_config(Path(__file__).resolve().parents[1]/'rl/configs/interception_2d.json')
    base['network']['initial_std'] = .1
    anchors = []
    for name, std in [('current', .1), ('current-wide-exploration', __import__('math').exp(-.5)),
                      ('historical-position-ppo', __import__('math').exp(-.5))]:
        cfg = copy.deepcopy(base); cfg['network']['initial_std'] = std
        if name == 'historical-position-ppo':
            cfg['ppo'].update(learning_rate=.000976990190371873, gae_lambda=.9398179045471956,
                clip_epsilon=.2753404979622641, rollout_steps=4096, batch_size=32)
        anchors.append((name,cfg))
    def table(architectures, per_architecture, seed, prefix):
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=seed))
        result = []
        for architecture in architectures:
            for index in range(per_architecture):
                if index < len(anchors):
                    label,cfg = anchors[index]; cfg=copy.deepcopy(cfg)
                else:
                    label='sampled';cfg=sample_config(study.ask(),base,RESWEEP_SPACE)
                cfg['network']['hidden_sizes'] = architecture
                if smoke:
                    cfg['ppo'].update(rollout_steps=8,batch_size=8,update_epochs=1)
                result.append(dict(id=f'{prefix}{len(result):02d}', anchor=label,
                                   ppo=cfg['ppo'], network=cfg['network']))
        return result
    return dict(version=1, sampler_seed=20261118, tuning_seeds=[201] if smoke else [201,202,203],
        policies={'interception':'search','return':'search','match':'frozen-probe'},
        space=copy.deepcopy(RESWEEP_SPACE),
        interception=table([[4,4]] if smoke else [[32,32],[64,64],[128,128],[128]*4],
                           2 if smoke else 12,20261118,'i'),
        return_recipes=table([[4,4]] if smoke else [[128]*4],2 if smoke else 48,20261119,'r'),
        parent_top_k=2, anchor_provenance=dict(source='downloaded_interception/pool.json, selected parent PPO configuration',
            inheritance='hyperparameters only; no actor weights or physical limits'))


def resweep_config(c, mode, kind, seed=0, *, recipe=None, parent=None, evaluation=False):
    from decision_making.rl.train_ppo import _resolve_config
    cfg = action_config(c,mode,kind,seed,evaluation=evaluation)
    if recipe:
        cfg['ppo'] = copy.deepcopy(recipe['ppo'])
        cfg['network'] = copy.deepcopy(recipe['network'])
        if parent:
            cfg['network']['hidden_sizes'] = list(parent['network']['hidden_sizes'])
    return _resolve_config(cfg)


def materialize_pair(c, root, recipe, seed, phase):
    """Prepared native random inputs, also used for fresh confirmation refits."""
    import torch
    from decision_making.rl.ppo_agent import PPOAgent
    from decision_making.rl.train_ppo import save_checkpoint
    configs = [resweep_config(c,m,'interception',seed,recipe=recipe) for m in ACTION_CONDITIONS]
    paths = [Path(root)/'initializations'/phase/f'{recipe["id"]}_{seed}_{m}.pt' for m in ACTION_CONDITIONS]
    if any(p.exists() for p in paths) and not all(p.exists() for p in paths):
        raise ValueError('Incomplete paired initialization; do not overwrite prepared inputs')
    if not all(p.exists() for p in paths):
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            a,b = [PPOAgent(8,n,cfg) for n,cfg in zip((2,4),configs)]
            left,right = a.network.actor.state_dict(),b.network.actor.state_dict()
            with torch.no_grad():
                for key in left:
                    if left[key].shape == right[key].shape:right[key].copy_(left[key])
                    else:right[key].zero_();right[key][:2].copy_(left[key])
            b.network.actor.load_state_dict(right)
            b.network.critic.load_state_dict(a.network.critic.state_dict())
            for path,agent,cfg in zip(paths,(a,b),configs):
                save_checkpoint(path,agent,cfg,environment_steps=0,update_count=0,best_success_rate=0.)
    states = [checkpoint_state(p) for p in paths]
    if any(s['config'] != cfg or s.get('transfer_provenance') for s,cfg in zip(states,configs)):
        raise ValueError('Prepared random configuration or lineage changed')
    proof = matched_components(*states,initial_std=recipe['network']['initial_std'])
    return {mode:dict(initialization(path),mode='matched-random') for mode,path in zip(ACTION_CONDITIONS,paths)},proof


def resolve_action_resweep(c):
    from .pool import schedule
    from decision_making.rl.train_ppo import _resolve_config,make_env
    from decision_making.rl.transfer import planned_xy_interface
    c=copy.deepcopy(c);w=c['workflow'];smoke=w.get('smoke_only',False)
    if w['search'] != resweep_spec(smoke):raise ValueError('Undeclared search policy or proposal table')
    if (w['conditions'] != list(ACTION_CONDITIONS) or w.get('motion_profile')!='tuned-11-11-7'
            or w['allowed_differences'] != ['interface_version','environment_kwargs.action_mode']
            or w['qualification'] != RETURN_RULES):
        raise ValueError('Undeclared action comparison contract')
    if c['confirmation_seeds'] != ([401] if smoke else [401,402,403,404,405]):
        raise ValueError('Confirmation seeds must be fresh and complete')
    if c.get('search_seed') != 20261118 or c.get('parallel_trials'):
        raise ValueError('Use the frozen paired search table, not a second trial expansion')
    if set(c['evaluation']) != set(RESWEEP_SUITES)|{'probe_limit','bootstrap_samples'}:
        raise ValueError('Missing or undeclared search schedules')
    ranges=[]
    for name in RESWEEP_SUITES:
        suite=c['evaluation'][name];schedule(suite)
        expected=100 if name.endswith('development') else 600 if name=='test' else 300
        if suite['episodes'] != (6 if smoke else expected):raise ValueError('Changed evaluation budget')
        a,b=suite['seed_start'],suite['seed_start']+suite['episodes']
        if b>2**32 or any(max(a,x)<min(b,y) for x,y in ranges):raise ValueError('Evaluation schedules overlap')
        ranges.append((a,b))
    for key in ('cpus','mem_gb'):
        if type(c['slurm'][key]) is not int or c['slurm'][key]<1:raise ValueError('Invalid Slurm resources')
    if type(c['slurm']['concurrency']) is not int or c['slurm']['concurrency']<0:raise ValueError('Invalid concurrency')
    for key in ('probe_limit','bootstrap_samples'):
        if type(c['evaluation'][key]) is not int or c['evaluation'][key]<1:raise ValueError('Invalid evaluation setting')
    native={};identities={}
    for kind in ('interception','return','match'):
        native[kind]={}
        for mode in ACTION_CONDITIONS:
            cfg=resweep_config(c,mode,kind)
            if _resolve_config(c['stage_configs'][kind][mode])!=cfg:raise ValueError('Undeclared physical/task/PPO difference')
            env=make_env(cfg)
            try:
                fields,actions=planned_xy_interface(cfg,env)
                if env.physics.model.opt.timestep != .002 or len(fields)!=(8 if kind=='interception' else 12):
                    raise ValueError('Unexpected physics or observations')
                native[kind][mode]=dict(interface_version=cfg['interface_version'],observations=[f.name for f in fields],
                    actions=[vars(a) for a in actions],limits=cfg['environment_kwargs']['limits'],timestep=.002)
            finally:env.close()
        if native[kind]['xy']['observations']!=native[kind]['xy_velocity']['observations']:raise ValueError('Observation mismatch')
    for name in RESWEEP_SUITES:
        kind=('interception' if name in ('interception-development','interception-ranking','parents') else
              'match' if name in ('match-probe','match-preparation') else 'return')
        contexts=[action_task_context(resweep_config(c,m,kind,evaluation=True),c['evaluation'][name]) for m in ACTION_CONDITIONS]
        if contexts[0]!=contexts[1]:raise ValueError('Paired task schedules differ')
        identities[name]=digest(contexts[0])
    recipes=w['search']['interception'];sources=w['initializations'];proofs={}
    if set(sources)!={r['id'] for r in recipes}:raise ValueError('Missing random input recipes')
    for recipe in recipes:
        groups=sources[recipe['id']]
        if set(groups)!=set(map(str,w['search']['tuning_seeds'])):raise ValueError('Missing tuning seeds')
        for seed in w['search']['tuning_seeds']:
            pair=groups[str(seed)]
            if set(pair)!=set(ACTION_CONDITIONS):raise ValueError('Missing native random input')
            states=[]
            for mode in ACTION_CONDITIONS:
                init=pair[mode]
                if init['mode']!='matched-random':raise ValueError('Search must start from native random inputs')
                state=checkpoint_state(init['source'],init['source_sha256'])
                if state.get('transfer_provenance') or state['config']!=resweep_config(c,mode,'interception',seed,recipe=recipe):
                    raise ValueError('Random input configuration or lineage changed')
                states.append(state)
            proofs[f'{recipe["id"]}:{seed}']=matched_components(*states,initial_std=recipe['network']['initial_std'])
    w['stages']=list(RESWEEP_STAGES)
    steps=16 if smoke else 1000000
    tuning=len(w['search']['tuning_seeds']);n=len(recipes);r=len(w['search']['return_recipes'])
    c['code_fingerprint']=code_fingerprint()
    c['comparison_contract']=dict(kind='action-interface',search_version=1,code_fingerprint=c['code_fingerprint'],
        native_interfaces=native,task_suite_ids=identities,evaluation_suites=c['evaluation'],
        search_sha256=digest(w['search']),stage_configs_sha256=digest(c['stage_configs']),
        matched_initialization=proofs,all_seeds_required=True,qualification=RETURN_RULES,
        critic_seeds={str(s):700000+s for s in w['search']['tuning_seeds']+c['confirmation_seeds']},
        budgets=dict(interception_search=2*n*tuning*steps,return_search_max=2*min(4,n)*r*tuning*steps,
            confirmation_max=8*len(c['confirmation_seeds'])*steps),
        architecture_parameter_counts=resweep_parameter_counts(w['search']['interception']),
        comparison_views=['independently_tuned','matched_configuration'],
        historical_note='Earlier 7/7 acceleration campaign uses different dynamics; not a matched tuning control.')
    return c


def resweep_parameter_counts(recipes):
    result={}
    for recipe in recipes:
        hidden=recipe['network']['hidden_sizes'];key='x'.join(map(str,hidden))
        counts={}
        for kind,inputs in [('interception',8),('return',12),('match',12)]:
            counts[kind]={}
            for mode,outputs in zip(ACTION_CONDITIONS,(2,4)):
                actor=[inputs,*hidden,outputs];critic=[inputs,*hidden,1]
                a=sum((x+1)*y for x,y in zip(actor,actor[1:]))
                v=sum((x+1)*y for x,y in zip(critic,critic[1:]))
                counts[kind][mode]=dict(actor=a,critic=v,exploration=outputs,total=a+v+outputs)
        result[key]=counts
    return result


def create_action_resweep(output, *, seed_start, smoke=False):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError(output)
    c=dict(format_version=2,device='cpu',search_seed=20261118,
        confirmation_seeds=[401] if smoke else [401,402,403,404,405],
        evaluation={name:dict(seed_start=seed_start+i*10000,episodes=6 if smoke else
            100 if name.endswith('development') else 600 if name=='test' else 300)
            for i,name in enumerate(RESWEEP_SUITES)},
        slurm=dict(partition='compsci',cpus=2,mem_gb=8,time='1-00:00:00',concurrency=0,account=None,gres=None),
        workflow=dict(type='fixed-comparison',comparison_kind='action-interface',motion_profile='tuned-11-11-7',
            smoke_only=smoke,conditions=list(ACTION_CONDITIONS),qualification=copy.deepcopy(RETURN_RULES),
            allowed_differences=['interface_version','environment_kwargs.action_mode'],search=resweep_spec(smoke),initializations={}))
    c['evaluation'].update(probe_limit=1024,bootstrap_samples=10 if smoke else 1000)
    c['stage_configs']={kind:{mode:resweep_config(c,mode,kind) for mode in ACTION_CONDITIONS}
                        for kind in ('interception','return','match')}
    for recipe in c['workflow']['search']['interception']:
        groups={}
        for seed in c['workflow']['search']['tuning_seeds']:
            groups[str(seed)]=materialize_pair(c,output,recipe,seed,'tuning')[0]
        c['workflow']['initializations'][recipe['id']]=groups
    c=resolve(c);write(output/'campaign.json',c);write(output/'comparison_contract.json',c['comparison_contract'])
    return output


def resweep_tasks(c,root,stage):
    from .campaign import stage_result
    w=c['workflow'];search=w['search']
    if stage not in RESWEEP_STAGES:raise ValueError('Unknown search stage')
    index=RESWEEP_STAGES.index(stage)
    if index and not stage_result(root,RESWEEP_STAGES[index-1]).get('execution_complete'):
        raise ValueError('Execution prerequisite unmet')
    parents={r['id']:r for r in search['interception']}
    returns={r['id']:r for r in search['return_recipes']}
    def train(mode,kind,seed,recipe,init,**metadata):
        parent=parents[metadata['parent_recipe_id']] if kind=='return' else None
        return dict(kind='train',condition=mode,seed=seed,initialization=init,
            config=resweep_config(c,mode,kind,seed,recipe=recipe,parent=parent),
            evaluation_config=resweep_config(c,mode,kind,seed,recipe=recipe,parent=parent,evaluation=True),**metadata)
    def transfer(parent):
        return dict(initialization(parent['checkpoint'],reset_exploration=True),
            critic_seed=c['comparison_contract']['critic_seeds'][str(parent['seed'])],
            diagnostic_seed_start=c['evaluation']['return-preparation']['seed_start'],source_candidate_id=parent['id'])
    if stage=='interception-search':
        return [dict(train(mode,'interception',seed,recipe,w['initializations'][recipe['id']][str(seed)][mode],
                    recipe_id=recipe['id'],role='search',seed_role='tuning'),
                    trial_index=i*len(search['tuning_seeds'])+j,search_branch=ACTION_CONDITIONS.index(mode))
                for mode in ACTION_CONDITIONS for i,recipe in enumerate(search['interception'])
                for j,seed in enumerate(search['tuning_seeds'])]
    if stage=='return-search':
        previous=stage_result(root,'interception-evaluation'); tasks=[]
        for branch,parent_id in enumerate(previous['parent_recipes']):
            for mode in ACTION_CONDITIONS:
                for i,recipe in enumerate(search['return_recipes']):
                    for j,seed in enumerate(search['tuning_seeds']):
                        parent=next(p for p in previous['candidates'] if (p['condition'],p['recipe_id'],p['seed'])==(mode,parent_id,seed))
                        tasks.append(dict(train(mode,'return',seed,recipe,transfer(parent),parent_recipe_id=parent_id,
                            recipe_id=recipe['id'],pipeline_id=parent_id+'-'+recipe['id'],role='search',seed_role='tuning'),
                            trial_index=i*len(search['tuning_seeds'])+j,search_branch=2*branch+ACTION_CONDITIONS.index(mode)))
        return tasks
    if stage in ('interception-confirm','return-confirm'):
        selected=stage_result(root,'selection')['selected_pipelines'];tasks=[]
        if stage=='interception-confirm':
            keys=sorted({(s['condition'],s['parent_recipe_id']) for s in selected})
            for mode,parent_id in keys:
                for seed in c['confirmation_seeds']:
                    pair,_=materialize_pair(c,root,parents[parent_id],seed,'confirmation')
                    views=sorted({v for p in selected if (p['condition'],p['parent_recipe_id'])==(mode,parent_id) for v in p['comparison_views']})
                    tasks.append(train(mode,'interception',seed,parents[parent_id],pair[mode],recipe_id=parent_id,
                        role='fresh_confirmation',seed_role='confirmation',comparison_views=views))
        else:
            confirmed=stage_result(root,'parents')['candidates']
            for selection in selected:
                for seed in c['confirmation_seeds']:
                    mode,parent_id=selection['condition'],selection['parent_recipe_id']
                    parent=next(p for p in confirmed if (p['condition'],p['recipe_id'],p['seed'])==(mode,parent_id,seed))
                    tasks.append(train(mode,'return',seed,returns[selection['return_recipe_id']],transfer(parent),
                        parent_recipe_id=parent_id,recipe_id=selection['return_recipe_id'],pipeline_id=selection['pipeline_id'],
                        comparison_views=selection['comparison_views'],role='fresh_confirmation',seed_role='confirmation'))
        return tasks
    source_stage={'interception-evaluation':'interception-search','selection':'return-search',
                  'parents':'interception-confirm','validation':'return-confirm','match-probe':'return-confirm'}[stage]
    kind='interception' if stage in ('interception-evaluation','parents') else 'match' if stage=='match-probe' else 'return'
    suite_name={'interception-evaluation':'interception-ranking','selection':'return-ranking'}.get(stage,stage)
    tasks=[]
    for p in stage_result(root,source_stage)['candidates']:
        candidate=copy.deepcopy(p);mode=p['condition'];candidates=[candidate]
        if stage=='validation':
            path=Path(p['run_directory']).parents[1]/'initialization/initialized.pt'
            reference=dict(candidate,id='pre-return:'+p['id'],role='pre_return_reference',checkpoint=str(path),checkpoint_sha256=checksum(path))
            candidates.append(reference)
        if stage=='match-probe':
            # Keep identities/provenance, but avoid mislabeling return metrics as match scores.
            candidate.pop('validation',None)
        tasks.append(dict(kind='evaluate',condition=mode,candidates=candidates,
            config=resweep_config(c,mode,kind,evaluation=True),suite=c['evaluation'][suite_name],probes=False,
            evaluation_proxy=stage=='match-probe',native_architecture=True,
            diagnostic_seed_start=c['evaluation']['match-preparation']['seed_start']))
    return tasks


def rank_seed_groups(candidates,seeds, *, interception=False):
    """Configuration scores include every declared seed, never the best seed."""
    import numpy as np
    groups={}
    for p in candidates:
        key=(p['condition'],p['recipe_id'] if interception else p['pipeline_id'])
        groups.setdefault(key,[]).append(p)
    ranked={mode:[] for mode in ACTION_CONDITIONS}
    for (mode,identifier),group in groups.items():
        if len(group)!=len(seeds) or sorted(p['seed'] for p in group)!=sorted(seeds):
            raise ValueError('Ranking requires a complete, unique seed group')
        keys=('success_rate','command_rejection_rate','mean_return') if interception else (
              'mean_return','successful_return_rate','goal_conceded_rate','command_rejection_rate')
        means={k:float(np.mean([p['validation'][k] for p in group])) for k in keys}
        order=((-means['success_rate'],means['command_rejection_rate'],-means['mean_return'],identifier) if interception else
            (-means['mean_return'],-means['successful_return_rate'],means['goal_conceded_rate'],means['command_rejection_rate'],identifier))
        ranked[mode].append(dict(id=identifier,mean_metrics=means,order=order))
    for mode in ranked:ranked[mode].sort(key=lambda r:r['order'])
    return ranked


def select_pipelines(ranked):
    maps={mode:{r['id']:r for r in ranked[mode]} for mode in ACTION_CONDITIONS}
    if not all(maps.values()) or set(maps['xy'])!=set(maps['xy_velocity']):raise ValueError('Paired pipeline coverage differs')
    def common_key(identifier):
        values=[maps[m][identifier]['mean_metrics'] for m in ACTION_CONDITIONS]
        return (-sum(v['mean_return'] for v in values)/2,-min(v['mean_return'] for v in values),
                sum(v['command_rejection_rate'] for v in values),identifier)
    common=min(maps['xy'],key=common_key);selected={}
    for mode in ACTION_CONDITIONS:
        for view,identifier in [('independently_tuned',ranked[mode][0]['id']),('matched_configuration',common)]:
            key=(mode,identifier)
            parent,recipe=identifier.split('-')
            selected.setdefault(key,dict(condition=mode,pipeline_id=identifier,parent_recipe_id=parent,
                return_recipe_id=recipe,comparison_views=[]))['comparison_views'].append(view)
    return list(selected.values())


def collect_action_resweep(c,root,stage,outputs):
    from .campaign import training_collection,stage_result
    candidates=[copy.deepcopy(p) for o in outputs for p in o.get('candidates',o.get('evaluation',{}).get('candidates',[]))]
    manifest=read(root/stage/'tasks.json')['tasks']
    if len(outputs)!=len(manifest):raise ValueError('Incomplete task collection')
    expected_ids=([f'{stage}:{i}' for i in range(len(manifest))] if stage in
        ('interception-search','return-search','interception-confirm','return-confirm') else
        [p['id'] for task in manifest for p in task['candidates']])
    if len(candidates)!=len(expected_ids) or sorted(p['id'] for p in candidates)!=sorted(expected_ids) or len(set(expected_ids))!=len(expected_ids):
        raise ValueError('Every declared lineage must be collected exactly once')
    result=dict(format_version=2,stage=stage,candidates=candidates,execution_complete=True,target_met=True,
        qualification_status='not assessed',advancement_basis='execution prerequisites; configuration ranking only')
    training=manifest[0]['kind']=='train'
    if training:
        result.update(training_collection(stage,candidates))
        name=('interception' if stage.startswith('interception') else 'return')+'-development'
    else:
        # Full per-task reports remain in attempts. Collected identity evidence
        # shares identical configs/schedules rather than repeating 300 resets
        # and candidate metadata thousands of times in a large search.
        evidence={}
        for output in outputs:
            evaluation=output['evaluation']
            identity=dict(config=evaluation['config'],suite=evaluation['suite'])
            summary=evidence.setdefault(digest(identity),dict(identity,candidates=[]))
            summary['candidates'].extend(dict(id=p['id']) for p in evaluation['candidates'])
        result['evaluations']=list(evidence.values())
        name={'interception-evaluation':'interception-ranking','selection':'return-ranking'}.get(stage,stage)
    for p in candidates:p['task_suite_id']=c['comparison_contract']['task_suite_ids'][name]
    if stage=='interception-evaluation':
        result['ranking']=rank_seed_groups(candidates,c['workflow']['search']['tuning_seeds'],interception=True)
        result['parent_recipes']=sorted({p['id'] for ranking in result['ranking'].values() for p in ranking[:c['workflow']['search']['parent_top_k']]})
    if stage=='selection':
        result['ranking']=rank_seed_groups(candidates,c['workflow']['search']['tuning_seeds'])
        result['selected_pipelines']=select_pipelines(result['ranking'])
        result['selection_sha256']=digest(result['selected_pipelines'])
    if stage=='parents':
        for p in candidates:p['interception_qualification']=dict(passed=p['validation']['success_rate']>=.8,diagnostic_only=True)
    if stage=='validation':
        references={(p['condition'],p['pipeline_id'],p['seed']):p['validation'] for p in candidates if p['role']=='pre_return_reference'}
        for p in candidates:
            if p['role']=='pre_return_reference':continue
            p['experimental_eligible']=bool(not c['workflow']['smoke_only'] and return_eligible(
                p['validation'],references[p['condition'],p['pipeline_id'],p['seed']],c['workflow']['qualification']))
        result['qualification_status']='recorded; apply after match probe'
    if stage=='match-probe':
        validation=stage_result(root,'validation')['candidates']
        finals=[copy.deepcopy(p) for p in validation if p['role']!='pre_return_reference']
        for p in finals:
            p['qualified']=p['experimental_eligible'];p['match_probe']=next(q for q in candidates if q['id']==p['id'])
        result['target_met']=any(p['qualified'] for p in finals)
        result['qualification_status']='experimental eligibility; simulation only'
        export_action_actors(root/stage/'export',finals,result['qualification_status'])
        views={view:summarize_action_view([p for p in finals if view in p['comparison_views']],c['confirmation_seeds'])
               for view in c['comparison_contract']['comparison_views']}
        write(root/'comparison.json',dict(contract=c['comparison_contract'],candidates=finals,
            pre_return_references=[p for p in validation if p['role']=='pre_return_reference'],
            selection=stage_result(root,'selection')['selected_pipelines'],comparison_views=views,
            target_met=result['target_met'],all_seeds_retained=True,final_test_consumed=False,
            uncertainty='Seed variation and paired differences are separate from per-actor episode bootstrap intervals.'))
    return result


def return_eligible(v,base,rules):
    return (v['successful_return_rate']>=rules['min_success_rate'] and v['mean_return']>=rules['min_return'] and
        v['goal_conceded_rate']<=rules['max_conceded_rate'] and v['command_rejection_rate']<=rules['max_rejection_rate'] and
        v['successful_return_rate']>=base['successful_return_rate']-rules['max_success_drop'])


def export_action_actors(destination,finals,qualification):
    import shutil
    destination.mkdir(parents=True,exist_ok=True)
    for p in finals:
        target=destination/(p['id'].replace(':','_')+'.pt')
        if checksum(p['checkpoint'])!=p['checkpoint_sha256']:raise ValueError('Final actor changed before export')
        if target.exists() and checksum(target)!=p['checkpoint_sha256']:raise ValueError('Frozen export changed')
        if not target.exists():shutil.copyfile(p['checkpoint'],target)
        p['checkpoint']=str(target)
        p['export_note']='Native v4 .pt; NumPy export unsupported' if p['condition']=='xy' else 'Native v5'
    write(destination/'pool.json',dict(selected=finals,qualification=qualification))


def summarize_action_view(finals,seeds):
    import numpy as np
    metrics=('successful_return_rate','goal_scored_rate','goal_conceded_rate','mean_return','timeout_rate',
             'command_rejection_rate','mean_path_length_m','mean_stationary_seconds','mean_contact_count')
    match_metrics=('win_rate','loss_rate','draw_rate','mean_score_difference')
    def stats(values):return dict(per_seed=values,mean=float(np.mean(values)),seed_std=float(np.std(values,ddof=1)) if len(values)>1 else 0.)
    summary={};paired=[]
    for mode in ACTION_CONDITIONS:
        group=sorted([p for p in finals if p['condition']==mode],key=lambda p:p['seed'])
        if [p['seed'] for p in group]!=list(seeds):raise ValueError('Incomplete confirmation view')
        summary[mode]={k:stats([p['validation'][k] for p in group]) for k in metrics}
        summary[mode]['match']={k:stats([p['match_probe']['validation'][k] for p in group]) for k in match_metrics}
    for seed in seeds:
        a,b=[next(p for p in finals if p['condition']==mode and p['seed']==seed) for mode in ACTION_CONDITIONS]
        paired.append(dict(seed=seed,direction='xy_velocity minus xy',
            return_differences={k:b['validation'][k]-a['validation'][k] for k in metrics},
            match_differences={k:b['match_probe']['validation'][k]-a['match_probe']['validation'][k] for k in match_metrics}))
    return dict(condition_summary=summary,paired_differences=paired)


if __name__=='__main__':main()

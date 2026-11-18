"""Canonical comparison execution, contracts, history and legacy compatibility."""
import copy
import csv
import json
from pathlib import Path
from unittest.mock import patch
import pytest
import torch

from decision_making.cluster import campaign
from decision_making.cluster import feasible_comparison as comparison
from decision_making.cluster.experiments import read,write,digest,checksum
from decision_making.rl.train_ppo import load_config,_resolve_config,save_checkpoint,train
from decision_making.rl.ppo_agent import PPOAgent
from decision_making.rl.curriculum import preset


def fixture(tmp_path, *, smoke=True):
    c=load_config(Path('decision_making/rl/configs/interception_2d.json'))
    c['interface_version']=5
    c['environment_kwargs'].update(action_mode='xy_velocity',episode_seconds=.021,
        scenario_mixture={'ordinary':1.},shot_mixture={'direct':.4,'left_bank':.3,'right_bank':.3})
    c['network']=dict(hidden_sizes=[4,4] if smoke else [128]*4,initial_std=.1)
    c['curriculum']=preset('interception_2d',1000000)
    c=_resolve_config(c)
    sources={}
    for seed in (101,102,103):
        source=tmp_path/f'initial_{seed}.pt';sc=copy.deepcopy(c);sc['seed']=seed
        torch.manual_seed(seed)
        agent=PPOAgent(8,4,sc)
        # Rich synthetic qualification report catches the previous CSV failure.
        provenance=dict(kind='supervised_actor_initialization',passed=True,source_environment_steps=0,
            parent_transfer=None,evaluation=dict(transferred_policy=dict(success_rate=.93,
                episodes=300,commands=10000,failure_rate=.02,rejection_rate=.01)))
        save_checkpoint(source,agent,sc,environment_steps=0,update_count=0,best_success_rate=.93,transfer_provenance=provenance)
        sources[seed]=source
    root=comparison.create(tmp_path/'comparison',initializations=sources,shared_config=c,seed_start=40000000,smoke=smoke)
    return root,read(root/'campaign.json'),sources


def test_penalty_recipe_uses_only_canonical_artifacts(tmp_path):
    root,c,sources=fixture(tmp_path,smoke=False)
    assert c['workflow']['stages']==list(comparison.STAGES)
    assert not list(root.glob('*.slurm')) and not list(root.glob('submit*.sh'))
    assert not (root/'experiment.json').exists()
    assert [x['overrides']['environment_kwargs.rejection_penalty_per_second'] for x in c['workflow']['conditions']]==[0,.1,.5,1]
    assert c['shared_config']['training']['total_steps']==102400
    assert c['shared_config']['curriculum']['reference_steps']==1000000
    assert all(c['workflow']['initializations'][str(s)]['source_sha256']==checksum(p) for s,p in sources.items())
    task=campaign.prepare(None,root,'baseline-evaluation')
    assert task['tasks'][0]['kind']=='evaluate'
    assert 'campaign.sbatch' in campaign.submission_command(root,'baseline-evaluation',1,c)
    with pytest.raises(ValueError,match='prerequisite'):
        campaign.prepare(None,root,'interception-confirm')


def test_comparison_rejects_inconsistent_tasks_and_sources(tmp_path):
    root,c,sources=fixture(tmp_path)
    broken=copy.deepcopy(c);broken['workflow']['conditions'][1]['overrides']['ppo.learning_rate']=.002
    with pytest.raises(ValueError,match='Undeclared'):comparison.resolve(broken)
    broken=copy.deepcopy(c);broken['workflow']['allowed_differences'].append('environment_kwargs.limits.max_speed')
    with pytest.raises(ValueError,match='Physical'):comparison.resolve(broken)
    broken=copy.deepcopy(c);broken['evaluation_config']['environment_kwargs']['episode_seconds']=2.
    with pytest.raises(ValueError,match='evaluation must match'):comparison.resolve(broken)
    broken=copy.deepcopy(c);broken['evaluation']['validation']=broken['evaluation']['development']
    with pytest.raises(ValueError,match='overlap'):comparison.resolve(broken)
    sources[101].write_bytes(b'changed')
    with pytest.raises(ValueError,match='checksum'):comparison.resolve(c)


def test_unqualified_baseline_blocks_training_without_replacing_seeds(tmp_path):
    root,c,_=fixture(tmp_path)
    c['workflow']['smoke_only']=False
    write(root/'campaign.json',comparison.resolve(c))
    campaign.prepare(None,root,'baseline-evaluation')
    campaign.run_task(root,'baseline-evaluation',0)
    result=campaign.collect(root,'baseline-evaluation')
    assert not result['target_met'] and len(result['candidates'])==3
    with pytest.raises(ValueError,match='qualification unmet'):campaign.prepare(None,root,'interception-confirm')
    assert not (root/'interception-confirm/tasks.json').exists()
    with pytest.raises(ValueError,match='cannot be rerun'):campaign.run_task(root,'baseline-evaluation',0)


def test_canonical_comparison_through_dashboard_and_model_bundle(tmp_path):
    root,c,_=fixture(tmp_path)
    # A small paired campaign exercises the real orchestration and subprocesses.
    c['confirmation_seeds']=[101];c['workflow']['initializations']={'101':c['workflow']['initializations']['101']}
    c['workflow']['conditions']=c['workflow']['conditions'][:2]
    c=comparison.resolve(c);write(root/'campaign.json',c)
    for stage in c['workflow']['stages']:
        tasks=campaign.prepare(None,root,stage)['tasks']
        for index in range(len(tasks)):
            campaign.run_task(root,stage,index)
        campaign.collect(root,stage)
    result=read(root/'comparison.json')
    assert result['all_seeds_retained'] and not result['final_test_consumed'] and not result['target_met']
    assert len(result['candidates'])==3
    training=campaign.stage_result(root,'interception-confirm')['candidates']
    assert len({x['initialization']['source_sha256'] for x in training})==1
    assert len({x['evaluation_suite_id'] for x in training})==1
    for actor in training:
        run=Path(actor['run_directory'])
        with (run/'metrics.csv').open() as stream:rows=list(csv.DictReader(stream))
        assert rows[0]['environment_steps']=='0'
        # The 93% qualification score is not substituted for the actual baseline.
        assert float(rows[0]['success_rate']) != .93
        assert 'raw_std_max' in rows[-1]
        state=torch.load(actor['checkpoint'],weights_only=False)
        assert state['evaluation_context']==read(run/'evaluation_context.json')
        assert state['transfer_provenance']['parent_transfer']['kind']=='supervised_actor_initialization'
    from tools.campaign_dashboard.collect import collect
    from tools.campaign_dashboard.model import normalize
    with patch('tools.campaign_dashboard.collect.subprocess.run') as scheduler:
        scheduler.return_value.returncode=0;scheduler.return_value.stdout='{"jobs":[]}'
        bundle=collect(dict(search_directories=[str(root)]))
    snapshot=normalize(bundle)
    viewed=snapshot['campaigns'][0]
    assert viewed['status']=='blocked' and viewed['source_format']=='campaign'
    assert len(viewed['runs'])==2 and len({r['suite_id'] for r in viewed['runs']})==1
    assert {r['condition'] for r in viewed['runs']}=={t['name'] for t in c['workflow']['conditions']}
    assert all('unqualified' in m['qualification'] for m in viewed['models'])
    from decision_making.cluster.model_bundle import create as create_bundle,local_checkpoint,prepare
    file=tmp_path/'snapshot.json';write(file,snapshot)
    download=tmp_path/'bundle';create_bundle(file,download,campaigns=['*'])
    manifest=read(download/'manifest.json')
    for model in manifest['models']:
        target=local_checkpoint(download,model);target.parent.mkdir(exist_ok=True)
        target.write_bytes(Path(model['remote_checkpoint']).read_bytes())
    prepared=prepare(download,tmp_path/'testable_models')
    assert all(m.get('hardware_artifact') for m in prepared['models'])
    assert not list(root.glob('test*'))


def test_resume_cannot_switch_the_recorded_evaluation_suite(tmp_path):
    root,c,sources=fixture(tmp_path)
    from decision_making.rl.transfer import transfer_checkpoint
    config=c['shared_config'];common=c['evaluation_config']
    checkpoint=transfer_checkpoint(sources[101],config,tmp_path/'transfer',evaluation_episodes=2)
    run=train(config,resume=checkpoint,output_root=tmp_path/'runs',evaluation_config=common)
    changed=copy.deepcopy(common);changed['training']['evaluation_seed_start']+=1000
    with pytest.raises(ValueError,match='evaluation suite changed'):
        train(config,resume=run/'checkpoints/latest.pt',output_root=tmp_path/'invalid',evaluation_config=changed)
    assert not (tmp_path/'invalid').exists()


def test_historical_recovery_cli_is_retired_without_mutation():
    from decision_making.cluster.feasible_recovery import main
    with pytest.raises(SystemExit,match='Historical recovery runner retired'):main()


def test_teacher_failure_is_collected_as_qualification_not_execution_failure(tmp_path):
    root,c,_=fixture(tmp_path)
    c['workflow']['preparation']={'teacher-qualification':[dict(kind='teacher-qualification',
        config=c['shared_config'],seed_start=45000000,episodes=2,smoke=True)]}
    write(root/'campaign.json',comparison.resolve(c))
    campaign.prepare(None,root,'teacher-qualification')
    campaign.run_task(root,'teacher-qualification',0)
    assert campaign.task_status(root,'teacher-qualification',0)['state']=='complete'
    result=campaign.collect(root,'teacher-qualification')
    assert not result['target_met']
    with pytest.raises(ValueError,match='qualification unmet'):campaign.prepare(None,root,'baseline-evaluation')


def test_failed_task_requires_explicit_retry_and_keeps_both_attempts(tmp_path,monkeypatch):
    root,c,_=fixture(tmp_path)
    campaign.prepare(None,root,'baseline-evaluation');campaign.run_task(root,'baseline-evaluation',0)
    campaign.collect(root,'baseline-evaluation');campaign.prepare(None,root,'interception-confirm')
    def fail(*a,**k):raise RuntimeError('simulated startup failure')
    monkeypatch.setattr(campaign,'run_experiment',fail)
    with pytest.raises(RuntimeError):campaign.run_task(root,'interception-confirm',0)
    with pytest.raises(ValueError,match='retry explicitly'):campaign.run_task(root,'interception-confirm',0)
    monkeypatch.setattr(campaign,'run_experiment',lambda *a,**k:dict(metrics={'success_rate':.9}))
    campaign.run_task(root,'interception-confirm',0,retry=True)
    attempts=campaign.attempts(root,'interception-confirm',0)
    assert [read(a/'status.json')['state'] for a in attempts]==['failed','complete']
    assert (attempts[0]/'traceback.txt').exists()


def test_controller_and_campaign_share_source_fingerprint_rules(tmp_path):
    from tools.campaign_automation.controller import fingerprint
    from decision_making.cluster.experiments import code_fingerprint,REPO
    assert fingerprint(REPO)==code_fingerprint()
    for folder in ('cluster','rl','physics','hardware'):
        (tmp_path/'decision_making'/folder).mkdir(parents=True)
    source=tmp_path/'decision_making/rl/code.py';source.write_text('source')
    before=fingerprint(tmp_path)
    staged=tmp_path/'decision_making/hardware/testable_models/model';staged.mkdir(parents=True)
    (staged/'benchmark.json').write_text('{"generated":true}')
    assert fingerprint(tmp_path)==before
    source.write_text('changed source')
    assert fingerprint(tmp_path)!=before


@pytest.fixture
def action_comparison(tmp_path):
    root = comparison.create_action_comparison(tmp_path/'action',seed_start=80000000,smoke=True)
    return root, read(root/'campaign.json')


def test_action_recipe_and_matched_native_initialization(action_comparison):
    root,c = action_comparison
    assert c['workflow']['stages'] == list(comparison.ACTION_STAGES)
    for seed in (101,102,103):
        states = [torch.load(c['workflow']['initializations'][str(seed)][mode]['source'],weights_only=False)
                  for mode in comparison.ACTION_CONDITIONS]
        assert comparison.matched_components(*states) == c['comparison_contract']['matched_initialization'][str(seed)]
    production = copy.deepcopy(c);production['workflow']['smoke_only']=False
    for kind,version in [('interception',3),('return',4),('match',4)]:
        for mode in comparison.ACTION_CONDITIONS:
            config = comparison.action_config(production,mode,kind)
            assert config['interface_version'] == (5 if mode=='xy_velocity' else version)
            assert config['network'] == dict(hidden_sizes=[128]*4,initial_std=.1)
            assert config['training']['total_steps'] == 1000000
            assert not config['early_stopping']['enabled'] and 'curriculum' not in config
            assert config['training']['checkpoint_every_updates']==10
            assert config['environment_kwargs']['limits']['max_acceleration']==7.
            if kind != 'match':
                assert config['environment_kwargs']['possession_stationary_probability']==.5
    assert comparison.action_config(production,'xy','interception')['environment_kwargs']['scenario_mixture']=={'ordinary':4/7,'fast':3/7}


@pytest.mark.parametrize('change',['physics','ppo','schedule','action','observations','seed','head','optimizer'])
def test_action_contract_rejects_undeclared_changes(action_comparison,change):
    root,c=action_comparison
    if change=='physics':c['stage_configs']['return']['xy_velocity']['environment_kwargs']['limits']['max_acceleration']=8.
    elif change=='ppo':c['stage_configs']['return']['xy']['ppo']['learning_rate']=.004
    elif change=='schedule':c['evaluation']['validation']=c['evaluation']['return-development']
    elif change=='action':c['stage_configs']['return']['xy']['interface_version']=5
    elif change=='observations':c['stage_configs']['return']['xy']['observation_schema']='opponent_position_v1'
    elif change=='seed':c['confirmation_seeds']=[101,102]
    else:
        init=c['workflow']['initializations']['101']['xy_velocity'];path=Path(init['source'])
        state=torch.load(path,weights_only=False)
        if change=='head':state['agent']['network']['actor.4.bias'][2]=1.
        else:state['agent']['optimizer']['state']={0:{'step':1}}
        torch.save(state,path);init['source_sha256']=checksum(path)
    with pytest.raises(ValueError):comparison.resolve(c)


@pytest.mark.parametrize('kind,options',[
    ('interception',{'scenario':'ordinary','shot_type':'left_bank'}),
    ('interception',{'scenario':'fast','fast_band':2,'shot_type':'right_bank'}),
    ('return',{'scenario':'possession','possession_mode':'stationary'}),
    ('return',{'scenario':'possession','possession_mode':'drifting'}),
    ('return',{'scenario':'recovery'})])
def test_native_action_physical_reset_parity(action_comparison,kind,options):
    import numpy as np
    from decision_making.rl.train_ppo import make_env
    _,c=action_comparison
    envs=[make_env(comparison.action_config(c,mode,kind)) for mode in comparison.ACTION_CONDITIONS]
    try:
        observations=[e.reset(seed=102,options=options)[0] for e in envs]
        np.testing.assert_allclose(*observations,rtol=0,atol=1e-12)
        assert envs[0].physics.model.opt.timestep==envs[1].physics.model.opt.timestep==.002
        assert envs[0].action_space.shape==(2,) and envs[1].action_space.shape==(4,)
        for _ in range(3):
            left=envs[0].step(np.array([.1,-.2]))
            right=envs[1].step(np.array([.1,-.2,0.,0.]))
            np.testing.assert_allclose(left[0],right[0],atol=1e-10,rtol=0)
            assert left[1:4]==right[1:4]
            if left[2] or left[3]:break
    finally:
        for e in envs:e.close()


def test_native_transfers_match_critics_preserve_outputs_and_reject_cross_action(action_comparison,tmp_path):
    import numpy as np
    from decision_making.rl.transfer import transfer_checkpoint
    from decision_making.rl.evaluate import load_agent
    root,c=action_comparison
    states=[]
    for mode in comparison.ACTION_CONDITIONS:
        source=Path(c['workflow']['initializations']['101'][mode]['source'])
        config=comparison.action_config(c,mode,'return',101)
        path=transfer_checkpoint(source,config,tmp_path/mode,reset_exploration=True,
            critic_seed=700101,diagnostic_seed_start=80050000)
        state=torch.load(path,weights_only=False);states.append(state)
        assert state['environment_steps']==state['update_count']==0 and not state['agent']['optimizer']['state']
        assert state['transfer_provenance']['evaluation']['seed_start']==80050000
        a,_=load_agent(source);b,_=load_agent(path)
        x=np.arange(8,dtype=np.float32)/10
        np.testing.assert_allclose(a.predict(x),b.predict(np.r_[x,[1.,0.,7.,9.]].astype(np.float32)),atol=1e-7)
        torch.testing.assert_close(state['agent']['network']['log_std'].exp(),torch.full((2 if mode=='xy' else 4,),.1))
    assert comparison.tensor_digest({k:v for k,v in states[0]['agent']['network'].items() if k.startswith('critic.')})==comparison.tensor_digest({k:v for k,v in states[1]['agent']['network'].items() if k.startswith('critic.')})
    with pytest.raises(ValueError,match='Action'):
        transfer_checkpoint(Path(c['workflow']['initializations']['101']['xy_velocity']['source']),
            comparison.action_config(c,'xy','return',101),tmp_path/'cross')


def test_full_action_comparison_uses_canonical_lifecycle(action_comparison,tmp_path):
    root,c=action_comparison
    for stage in comparison.ACTION_STAGES:
        tasks=campaign.prepare(None,root,stage)['tasks']
        for i in range(len(tasks)):campaign.run_task(root,stage,i)
        collected=campaign.collect(root,stage)
        assert collected['execution_complete']
        if stage != 'match-probe':assert collected['target_met']
    report=read(root/'comparison.json')
    assert not report['target_met'] and report['all_seeds_retained'] and not report['final_test_consumed']
    assert len(report['candidates'])==6 and len(report['pre_return_references'])==6
    for stage in ('interception-confirm','return-confirm'):
        trained=campaign.stage_result(root,stage)['candidates']
        assert len(trained)==6 and len({p['task_suite_id'] for p in trained})==1
        assert len({p['evaluation_suite_id'] for p in trained})==2
        for p in trained:
            with (Path(p['run_directory'])/'metrics.csv').open() as f:rows=list(csv.DictReader(f))
            assert [int(r['environment_steps']) for r in rows]==[0,8,16]
            for row in rows[1:]:
                assert float(row['mean_episode_return']) == pytest.approx(
                    float(row['training_mean_task_reward_total'])+float(row['training_mean_rejection_penalty_total']))
            assert (Path(p['run_directory'])/'training_episodes.jsonl').exists()
    for p in report['candidates']:
        assert p['match_probe']['evaluation_only'] and not p['qualified']
        assert 'rejection_reasons' in p['validation']
        assert 'rejection_reasons' in p['match_probe']['validation']
        assert 'match' in report['condition_summary'][p['condition']]
        assert p['match_probe']['probe_source_sha256']==p['checkpoint_sha256']
        state=torch.load(p['checkpoint'],weights_only=False)
        assert state['environment_steps']==16
        assert state['transfer_provenance']['source_environment_steps']==16
        assert state['config']['environment']=='return_2d'
    from tools.campaign_dashboard.collect import collect
    from tools.campaign_dashboard.model import normalize,verified_task_suite
    with patch('tools.campaign_dashboard.collect.subprocess.run') as scheduler:
        scheduler.return_value.returncode=0;scheduler.return_value.stdout='{"jobs":[]}'
        snapshot=normalize(collect(dict(search_directories=[str(root)])))
    view=snapshot['campaigns'][0]
    assert len(view['runs'])==12 and len(view['models'])==6
    assert all('unqualified' in p['qualification'] for p in view['models'])
    assert len({p['suite_id'] for p in view['runs']})==2
    for stage in view['stages'][:-1]:assert stage['qualification_status']!='qualified'
    context=comparison.evaluation_context(comparison.action_config(c,'xy','return',evaluation=True))
    assert verified_task_suite(c,context,'xy')
    context['environment_kwargs']['frame_skip']=11
    assert verified_task_suite(c,context,'xy') is None
    from decision_making.cluster.model_bundle import create as create_bundle,local_checkpoint,prepare
    file=tmp_path/'snapshot.json';write(file,snapshot)
    download=tmp_path/'bundle';create_bundle(file,download,campaigns=['*'])
    for m in read(download/'manifest.json')['models']:
        target=local_checkpoint(download,m);target.parent.mkdir(exist_ok=True)
        target.write_bytes(Path(m['remote_checkpoint']).read_bytes())
    prepared=prepare(download,tmp_path/'testable_models')
    assert sum(bool(m.get('hardware_artifact')) for m in prepared['models'])==3
    assert sum(m.get('hardware_status')=='unsupported_export_interface_4' for m in prepared['models'])==3


def test_parallel_training_preserves_separate_rejection_cost(action_comparison,tmp_path):
    _,c=action_comparison
    config=comparison.action_config(c,'xy_velocity','interception',101)
    config['execution']['rollout_workers']=2
    agent=PPOAgent(8,4,config)
    with torch.no_grad():
        # Requests at the workspace edge with outward velocity fail braking.
        agent.network.actor[-1].weight.zero_();agent.network.actor[-1].bias.fill_(10.)
    source=tmp_path/'rejected.pt'
    save_checkpoint(source,agent,config,environment_steps=0,update_count=0,best_success_rate=0.)
    run=train(config,resume=source,output_root=tmp_path/'runs',
        evaluation_config=comparison.action_config(c,'xy_velocity','interception',101,evaluation=True))
    with (run/'metrics.csv').open() as f:rows=list(csv.DictReader(f))
    assert float(rows[-1]['training_mean_rejection_penalty_total'])<0.
    assert float(rows[-1]['mean_episode_return'])==pytest.approx(
        float(rows[-1]['training_mean_task_reward_total'])+float(rows[-1]['training_mean_rejection_penalty_total']))
    episodes=[episode for line in (run/'training_episodes.jsonl').read_text().splitlines()
              for episode in json.loads(line)['episodes']]
    assert episodes and all(p['rejection_reasons'] for p in episodes)

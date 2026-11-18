"""Physical/accounting contracts and fail-closed supervised workflow tests."""
import copy
import pickle
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
import torch

from decision_making.rl.train_ppo import load_config,_resolve_config,make_env
from decision_making.rl.ppo_agent import PPOAgent
from decision_making.rl.constrained_teacher import ConstrainedTeacher
from decision_making.cluster import feasible_learning as workflow


def config(task='interception_2d',rate=0.):
    c=load_config(Path('decision_making/rl/configs')/(task+'.json'))
    c['interface_version']=5
    c['environment_kwargs'].update(action_mode='xy_velocity',episode_seconds=.021,
        rejection_penalty_per_second=rate,scenario_mixture={'ordinary':1.})
    return _resolve_config(c)


@pytest.mark.parametrize('task',['interception_2d','return_2d'])
@pytest.mark.parametrize('action',[np.ones(4),np.array([0,0,0,0.])])
def test_cost_and_zero_legacy_physics(task,action):
    a,b=make_env(config(task)),make_env(config(task,.1))
    try:
        oa,_=a.reset(seed=4);ob,_=b.reset(seed=4)
        np.testing.assert_array_equal(oa,ob)
        while True:
            before=float(b.physics.data.time)
            oa,ra,ta,tra,ia=a.step(action);ob,rb,tb,trb,ib=b.step(action)
            np.testing.assert_array_equal(oa,ob)
            assert ia['state']==ib['state'] and (ta,tra)==(tb,trb)
            expected=0 if ib['policy_command_accepted'] else -.1*(b.physics.data.time-before)
            assert rb-ra==pytest.approx(expected)
            assert ib['task_reward']==ra
            assert ib['rejection_penalty_total']==pytest.approx(-.1*b.physics.data.time if not ib['policy_command_accepted'] else 0)
            if tb or trb:break
        assert b.physics.data.time < b.dt*b.frame_skip*2
    finally:a.close();b.close()


@pytest.mark.parametrize('task',['interception_2d','return_2d'])
def test_shortened_contact_goal_cost(task):
    e=make_env(config(task,.1))
    try:
        e.reset(seed=3)
        with patch.object(e,'_contact',return_value=True), patch.object(e.physics,'check_goal',return_value='opponent'):
            _,r,_,_,info=e.step(np.ones(4))
        assert info['task_reward']==1
        assert info['rejection_penalty']==pytest.approx(-.1*e.dt)
        assert r==pytest.approx(1-.1*e.dt)
    finally:e.close()


def test_autonomous_recovery_never_charged():
    c=config(rate=.1);c['environment_kwargs'].update(scenario_mixture=None,continuous=True)
    e=make_env(c)
    try:
        e.reset(seed=3);e.mode='recover';e.next_shot_at=100.
        with patch.object(e.xy_motion,'command',return_value=False):
            _,r,_,_,info=e.step(np.ones(4))
        assert r==0 and info['rejection_penalty']==0
        assert info['policy_command_accepted'] is None and info['command_count']==0
    finally:e.close()


def test_center_rejection_does_not_charge_accepted_policy():
    c=config(rate=.1);c['environment_kwargs'].update(scenario_mixture=None,continuous=True)
    e=make_env(c)
    try:
        e.reset(seed=3)
        with patch.object(e.xy_motion,'command',side_effect=[True,False]),patch.object(e,'_contact',return_value=True):
            _,r,_,_,info=e.step(np.zeros(4))
        assert r==1 and info['rejection_penalty']==0 and info['policy_command_accepted']
    finally:e.close()


def test_preview_and_teacher_do_not_mutate_planner_or_simulation():
    e=make_env(config())
    try:
        obs,_=e.reset(seed=8)
        before=pickle.dumps(e.xy_motion.__dict__);q=e.physics.data.qpos.copy();v=e.physics.data.qvel.copy();t=e.physics.data.time
        for action in (np.ones(4),np.zeros(4)):
            e.xy_motion.preview(e._action_target(action))
        teacher=ConstrainedTeacher(e);decision=teacher.decide(obs)
        assert decision.available and teacher.feasible(decision.action)
        assert before==pickle.dumps(e.xy_motion.__dict__)
        np.testing.assert_array_equal(e.physics.data.qpos,q);np.testing.assert_array_equal(e.physics.data.qvel,v)
        assert e.physics.data.time==t
        e.step(decision.action)
    finally:e.close()


def test_rejection_preserves_accepted_trajectory():
    e=make_env(config())
    try:
        e.reset(seed=8)
        assert e.xy_motion.command(e._action_target(np.zeros(4)))
        reference=copy.deepcopy(e.xy_motion)
        assert not e.xy_motion.command(e._action_target(np.ones(4)))
        for _ in range(20):
            for actual,expected in zip(e.xy_motion.advance(.01),reference.advance(.01)):
                np.testing.assert_array_equal(actual,expected)
    finally:e.close()


@pytest.mark.parametrize('value',[-1,True,float('nan'),float('inf')])
@pytest.mark.parametrize('task',['interception_2d','return_2d'])
def test_bad_rates(task,value):
    with pytest.raises(ValueError):config(task,value)


def test_episode_splits_are_deterministic_and_disjoint():
    ids=np.repeat(np.arange(1000),3)
    mapping=workflow.split_episodes(ids)
    assert mapping==workflow.split_episodes(ids)
    assert [sum(v==i for v in mapping.values()) for i in range(3)]==[800,100,100]
    assert all(len({mapping[int(v)] for v in ids[ids==episode]})==1 for episode in set(ids))


def test_smoke_qualification_cannot_authorize_supervision(tmp_path):
    report=workflow.qualify(config(),tmp_path/'q',episodes=2,smoke=True)
    assert not report['passed']
    with pytest.raises(ValueError,match='blocked'):
        workflow.collect(config(),tmp_path/'q/qualification.json',tmp_path/'data')
    assert not (tmp_path/'data').exists()


def test_initial_exploration_is_configured_and_trainable():
    c=config();c['network']['initial_std']=.1;c=_resolve_config(c)
    a=PPOAgent(8,4,c)
    np.testing.assert_allclose(a.network.log_std.exp().detach().numpy(),.1,atol=1e-8)
    assert a.network.log_std.requires_grad
    legacy=PPOAgent(8,4,config())
    assert torch.all(legacy.network.log_std==-.5)


def test_actor_fit_leaves_critic_exploration_and_optimizer_fresh():
    from decision_making.rl.supervised import fit_actor
    a=PPOAgent(8,4,config())
    critic=copy.deepcopy(a.network.critic.state_dict());std=a.network.log_std.detach().clone()
    rng=np.random.default_rng(0);x=rng.normal(size=(48,8)).astype(np.float32);y=np.zeros((48,4),dtype=np.float32)
    splits=np.array([0]*32+[1]*8+[2]*8)
    fit_actor(a,x,y,splits,seed=4,epochs=2)
    assert all(torch.equal(critic[k],v) for k,v in a.network.critic.state_dict().items())
    assert torch.equal(std,a.network.log_std) and not a.optimizer.state


def test_fixed_comparison_has_no_search_and_preserves_budgets(tmp_path):
    from decision_making.cluster.feasible_comparison import create,frozen,train_task,final_test
    root=create(tmp_path/'comparison',smoke=True);e=frozen(root)
    assert len(e['tasks'])==36
    for stage in ('interception','return','match'):
        tasks=[t for t in e['tasks'] if t['stage']==stage]
        assert len(tasks)==12
        assert {t['seed'] for t in tasks}=={101,102,103}
        assert {t['config']['curriculum']['reference_steps'] for t in tasks}=={1000000}
        assert all(t['config']['network']==dict(hidden_sizes=[128]*4,initial_std=.1) for t in tasks)
    with pytest.raises(FileNotFoundError):train_task(root,'interception',6)
    assert not list(root.rglob('demonstrations.npz'))
    # Failed teacher must not unlock data collection, including in smoke mode.
    with pytest.raises(FileNotFoundError):final_test(root,'match',0)
    script=(root/'qualify.slurm').read_text()
    assert 'FEASIBLE_REPO' in script and 'ssh ' not in script and 'sbatch ' not in script


def test_supervised_checkpoint_provenance_survives_ppo_transfer_and_export(tmp_path):
    from decision_making.rl.train_ppo import save_checkpoint,train
    from decision_making.rl.transfer import transfer_checkpoint
    from decision_making.hardware.export_policy import export
    from decision_making.hardware.policy import Policy
    c=config();c['network']=dict(hidden_sizes=[128]*4,initial_std=.1)
    c['training'].update(total_steps=16,evaluation_episodes=2,evaluate_every_updates=1,checkpoint_every_updates=1)
    c['ppo'].update(rollout_steps=16,batch_size=8,update_epochs=1)
    c['early_stopping']['enabled']=False
    c=_resolve_config(c)
    a=PPOAgent(8,4,c)
    # Synthetic provenance exercises serialization; no teacher gate is bypassed
    # and no demonstration learning takes place in this test.
    provenance=dict(kind='supervised_actor_initialization',passed=True,
        source_environment_steps=0,parent_transfer=None,
        datasets=[dict(sha256='synthetic-unit-test')],
        evaluation=dict(transferred_policy=dict(success_rate=.9, rejection_rate=.01,
            episodes=300, commands=12000, failure_rate=.02)))
    source=tmp_path/'source.pt'
    save_checkpoint(source,a,c,environment_steps=0,update_count=0,best_success_rate=0.,transfer_provenance=provenance)
    state=torch.load(source,weights_only=False)
    assert state['environment_steps']==state['update_count']==0
    assert not state['agent']['optimizer']['state']
    run=train(c,resume=source,output_root=tmp_path/'ppo')
    trained=torch.load(run/'checkpoints/latest.pt',weights_only=False)
    assert trained['transfer_provenance']==provenance
    import csv
    with (run/'metrics.csv').open() as stream:
        initial=next(csv.DictReader(stream))
    assert float(initial['success_rate'])==.9
    assert float(initial['command_rejection_rate'])==.01
    assert initial['environment_steps']=='0'
    assert 'failure_rate' not in initial
    target=config('return_2d');target['network']=c['network']
    target['training']['evaluation_episodes']=2
    transferred=transfer_checkpoint(run/'checkpoints/latest.pt',target,tmp_path/'transfer',reset_exploration=True,evaluation_episodes=2)
    transferred_state=torch.load(transferred,weights_only=False)
    assert transferred_state['transfer_provenance']['parent_transfer']==provenance
    assert transferred_state['environment_steps']==0 and not transferred_state['agent']['optimizer']['state']
    artifact=tmp_path/'actor.npz';result=export(transferred,artifact)
    assert result['initialization_provenance']['parent_transfer']==provenance
    assert result['maximum_action_error'] <= 2e-6
    policy=Policy(artifact)
    observation=np.zeros(12,dtype=np.float32)
    np.testing.assert_array_equal(policy.predict(observation),policy.predict(observation))


def test_dataset_checks_hashes_observation_contract_and_episode_leakage(tmp_path,monkeypatch):
    from decision_making.rl.supervised import load_dataset
    from decision_making.cluster.experiments import read,write,checksum
    q=tmp_path/'q.json';q.write_text('{}')
    monkeypatch.setattr('decision_making.rl.supervised.require_qualification',lambda *a:{} )
    rows=[]
    for episode in range(10):
        for _ in range(2):
            rows.append((np.zeros(8,dtype=np.float32),np.zeros(4,dtype=np.float32),episode,
                         '{"scenario":"ordinary", "shot_type":"direct"}',True))
    workflow.save_dataset(tmp_path/'data',rows,config(),q,aggregation={'round':1})
    data,meta=load_dataset(tmp_path/'data',config())
    # Corrupting bytes is caught before loading or actor optimization.
    file=tmp_path/'data/demonstrations.npz';original=file.read_bytes();file.write_bytes(original+b'x')
    with pytest.raises(ValueError,match='hash'):load_dataset(tmp_path/'data',config())
    file.write_bytes(original)
    data['episode_ids'][data['splits']==1]=data['episode_ids'][data['splits']==0][0]
    np.savez_compressed(file,**data)
    meta['dataset_sha256']=checksum(file);write(tmp_path/'data/dataset.json',meta)
    with pytest.raises(ValueError,match='leakage'):load_dataset(tmp_path/'data',config())


def test_failed_clone_cannot_be_resumed_transferred_or_exported(tmp_path):
    from decision_making.rl.train_ppo import save_checkpoint,load_checkpoint
    from decision_making.rl.transfer import transfer_checkpoint
    from decision_making.hardware.export_policy import export
    c=config();agent=PPOAgent(8,4,c);source=tmp_path/'failed.pt'
    failed=dict(kind='supervised_actor_initialization',passed=False)
    # Check the ancestry too, not only a top-level initialization.
    provenance=dict(kind='transfer',parent_transfer=failed)
    save_checkpoint(source,agent,c,environment_steps=0,update_count=0,best_success_rate=0.,transfer_provenance=provenance)
    with pytest.raises(ValueError,match='blocked'):load_checkpoint(source,agent,c)
    with pytest.raises(ValueError,match='blocked'):transfer_checkpoint(source,c,tmp_path/'transfer')
    with pytest.raises(ValueError,match='blocked'):export(source,tmp_path/'actor.npz')
    assert not (tmp_path/'transfer').exists() and not (tmp_path/'actor.npz').exists()


def test_interception_teacher_includes_possession_without_changing_ppo_suite():
    c=config();before=copy.deepcopy(c)
    teacher=workflow.teacher_config(c)
    assert teacher['environment_kwargs']['scenario_mixture']['possession']==.2
    assert c==before and c['environment_kwargs']['scenario_mixture']=={'ordinary':1.}


def test_teacher_does_not_read_dynamic_simulator_state():
    e=make_env(config())
    try:
        obs,_=e.reset(seed=8);teacher=ConstrainedTeacher(e)
        with patch.object(e.physics,'get_state',side_effect=AssertionError('privileged state')):
            teacher.decide(obs)
    finally:e.close()


def test_failed_teacher_blocks_optimizer_before_output(tmp_path,monkeypatch):
    from decision_making.rl.supervised import initialize
    from decision_making.cluster.experiments import write
    workflow.qualify(config(),tmp_path/'q',episodes=2,smoke=True)
    dataset=tmp_path/'dataset';dataset.mkdir()
    write(dataset/'dataset.json',dict(qualification=str(tmp_path/'q/qualification.json')))
    monkeypatch.setattr('decision_making.rl.supervised.fit_actor',lambda *a,**k:pytest.fail('Optimizer must not run'))
    with pytest.raises(ValueError,match='blocked'):initialize(config(),dataset,tmp_path/'model')
    assert not (tmp_path/'model').exists()


def test_submission_script_dependencies_and_duplicate_guard(tmp_path):
    import os,subprocess,shutil
    from decision_making.cluster.feasible_comparison import create
    root=create(tmp_path/'experiment',smoke=True)
    bin_dir=tmp_path/'bin';bin_dir.mkdir()
    # Fake scheduler only: no command can reach Slurm or the cluster.
    sbatch=bin_dir/'sbatch'
    sbatch.write_text('#!/bin/bash\ncount=$(wc -l < "$FAKE_LOG")\nprintf "%s\\n" "$*" >> "$FAKE_LOG"\necho $((100+count))\n')
    sbatch.chmod(0o755)
    log=tmp_path/'calls';log.touch()
    env=os.environ | dict(PATH=str(bin_dir)+':'+os.environ['PATH'],FAKE_LOG=str(log),
        FEASIBLE_EXPERIMENT=str(root),FEASIBLE_REPO=str(Path.cwd()),FEASIBLE_PYTHON='fake-python')
    result=subprocess.run(['bash',str(root/'submit_new.sh')],env=env,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    calls=log.read_text().splitlines()
    assert len(calls)==7 and '--dependency' not in calls[0]
    assert all(f'--dependency=afterok:{99+i}' in call for i,call in enumerate(calls[1:],start=1))
    again=subprocess.run(['bash',str(root/'submit_new.sh')],env=env,capture_output=True,text=True)
    assert again.returncode!=0 and len(log.read_text().splitlines())==7

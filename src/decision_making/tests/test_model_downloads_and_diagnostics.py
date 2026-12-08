# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from decision_making.cluster.experiments import read, write
from decision_making.cluster.model_bundle import create, download, inventory, local_checkpoint, prepare
from decision_making.rl.train_ppo import load_config, make_env, _resolve_config


def snapshot():
    content=b'checkpoint bytes'
    return dict(collected_at='now',campaigns=[dict(id='one',name='future_campaign',config={},models=[
        dict(stage='pool',policy='return:0',checkpoint='/cluster/export.pt',
             sha256=hashlib.sha256(content).hexdigest(),validation={},test=[])])])


def test_staged_models_do_not_change_frozen_training_source(tmp_path,monkeypatch):
    from decision_making.cluster import experiments
    monkeypatch.setattr(experiments,'REPO',tmp_path)
    hardware=tmp_path/'decision_making/hardware';hardware.mkdir(parents=True)
    (hardware/'policy.py').write_text('source')
    before=experiments.code_fingerprint()
    staged=hardware/'testable_models'/'bundle';staged.mkdir(parents=True)
    (staged/'index.json').write_text('{"generated": true}')
    assert experiments.code_fingerprint()==before
    (hardware/'policy.py').write_text('changed source')
    assert experiments.code_fingerprint()!=before


def test_generic_selection_and_resumable_verified_download(tmp_path):
    src=tmp_path/'snapshot.json';write(src,snapshot())
    output=tmp_path/'bundle';create(src,output,campaigns=['future_*'],stages=['pool'])
    m=read(output/'manifest.json')['models'][0]
    assert not Path(m['checkpoint']).is_absolute()
    calls=[]
    def ssh(args,stdout,**kwargs):
        calls.append(args);stdout.write(b'checkpoint bytes')
    with patch('decision_making.cluster.model_bundle.subprocess.run',ssh):
        download(output,'host');download(output,'host')
    assert len(calls)==1
    target=local_checkpoint(output,m);target.write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='hash mismatch'):download(output,'host')
    with pytest.raises(FileExistsError):create(src,output,campaigns=['future_*'])


def test_bad_download_never_promotes_and_paths_cannot_escape(tmp_path):
    src=tmp_path/'snapshot.json';write(src,snapshot());output=tmp_path/'bundle'
    create(src,output,campaigns=['*']);m=read(output/'manifest.json')['models'][0]
    with patch('decision_making.cluster.model_bundle.subprocess.run',lambda args,stdout,**kw:stdout.write(b'bad')):
        with pytest.raises(ValueError,match='hash mismatch'):download(output,'host')
    assert not local_checkpoint(output,m).exists()
    assert not list(output.rglob('*.partial'))
    with pytest.raises(ValueError,match='escapes'):local_checkpoint(output,dict(checkpoint='../outside.pt'))
    with pytest.raises(ValueError,match='No exported'):inventory(snapshot(),['absent'])


def test_prepare_stages_without_touching_promoted_models(tmp_path,monkeypatch):
    source=tmp_path/'snapshot.json';write(source,snapshot());bundle=tmp_path/'download'
    create(source,bundle,campaigns=['*']);m=read(bundle/'manifest.json')['models'][0]
    checkpoint=local_checkpoint(bundle,m);checkpoint.parent.mkdir();checkpoint.write_bytes(b'checkpoint bytes')
    config=dict(interface_version=5,environment='return_2d',network=dict(hidden_sizes=[4,4]))
    monkeypatch.setattr('decision_making.rl.evaluate.load_agent',lambda path:(None,config))
    monkeypatch.setattr('torch.load',lambda *a,**kw:dict(environment_steps=12))
    def export(path,target):
        target.write_bytes(b'exported npz')
        return dict(source_sha256=m['sha256'],maximum_action_error=0.)
    monkeypatch.setattr('decision_making.hardware.export_policy.export',export)
    promoted=tmp_path/'models';promoted.mkdir();(promoted/'existing.npz').write_bytes(b'unchanged')
    staging=tmp_path/'testable_models'/'download'
    result=prepare(bundle,staging)
    assert Path(result['models'][0]['hardware_artifact']).parent==staging
    assert (promoted/'existing.npz').read_bytes()==b'unchanged'
    assert read(staging/'index.json')['models'][0]['hardware_status']=='operator_drill_candidate'
    # Reruns verify/reuse the actor rather than silently replacing it.
    prepare(bundle,staging)
    Path(result['models'][0]['hardware_artifact']).write_bytes(b'changed')
    with pytest.raises(ValueError,match='artifact hash mismatch'):prepare(bundle,staging)


def test_failed_export_remains_visible_and_does_not_write_a_policy(tmp_path,monkeypatch):
    source=tmp_path/'snapshot.json';write(source,snapshot());bundle=tmp_path/'download'
    create(source,bundle,campaigns=['*']);m=read(bundle/'manifest.json')['models'][0]
    checkpoint=local_checkpoint(bundle,m);checkpoint.parent.mkdir();checkpoint.write_bytes(b'checkpoint bytes')
    config=dict(interface_version=5,environment='return_2d',network=dict(hidden_sizes=[4,4]))
    monkeypatch.setattr('decision_making.rl.evaluate.load_agent',lambda path:(None,config))
    monkeypatch.setattr('torch.load',lambda *a,**kw:dict(environment_steps=12))
    def fail(*args):raise ValueError('NumPy/PyTorch mismatch')
    monkeypatch.setattr('decision_making.hardware.export_policy.export',fail)
    result=prepare(bundle,tmp_path/'staged')
    assert result['models'][0]['hardware_status']=='export_failed'
    assert 'hardware_artifact' not in result['models'][0]
    assert not list((tmp_path/'staged').glob('*.npz'))


def velocity_match(penalty=0.):
    c=load_config(Path('decision_making/rl/configs/match_2d.json'))
    c['interface_version']=5
    c['environment_kwargs'].update(action_mode='xy_velocity',episode_seconds=.021,
                                  rejection_penalty_per_second=penalty)
    return _resolve_config(c)


def test_penalty_changes_only_reward_and_counts_actual_elapsed_time():
    a,b=make_env(velocity_match()),make_env(velocity_match(.01))
    try:
        oa,_=a.reset(seed=3);ob,_=b.reset(seed=3)
        np.testing.assert_array_equal(oa,ob)
        action=np.array([1,1,1,1.]) # braking endpoint lies outside workspace
        total=0.
        while True:
            before=b.elapsed
            oa,ra,ta,tra,ia=a.step(action);ob,rb,tb,trb,ib=b.step(action)
            assert not ib['command_accepted']
            np.testing.assert_array_equal(oa,ob)
            assert ia['state']==ib['state']
            assert rb-ra==pytest.approx(-.01*(b.elapsed-before))
            assert sum(ib['rejection_reasons'].values())==ib['rejected_commands']
            total+=rb-ra
            if trb:break
        assert total==pytest.approx(-.01*b.elapsed)
        assert ib['rejection_penalty_total']==pytest.approx(total)
        assert ib['goal_reward_total']==0
        assert ib['path_length_m']<1e-6
    finally:a.close();b.close()


def test_goal_reward_and_penalty_use_shortened_decision():
    e=make_env(velocity_match(.01))
    try:
        e.reset(seed=3)
        with patch.object(e.physics,'check_goal',return_value='opponent'):
            _,r,_,_,info=e.step(np.ones(4))
        assert info['goals_scored']==1 and info['goals_conceded']==0
        assert info['goal_reward']==1
        assert e.elapsed==pytest.approx(e.dt)
        assert r==pytest.approx(1-.01*e.dt)
        assert info['rejection_penalty']==pytest.approx(-.01*e.dt)
    finally:e.close()


@pytest.mark.parametrize('value',[-1,True,float('nan'),float('inf')])
def test_bad_penalty_rejected(value):
    with pytest.raises(ValueError):velocity_match(value)


def test_experiment_gate_preserves_test_seeds_and_detects_changed_parent(tmp_path):
    from decision_making.cluster import rejection_experiment as experiment
    bundle=tmp_path/'bundle';bundle.mkdir()
    parent=bundle/'parent.pt';parent.write_bytes(b'parent')
    cfg=velocity_match()
    write(bundle/'manifest.json',dict(models=[
        dict(label='new_d4w128_return',checkpoint='parent.pt',sha256=hashlib.sha256(b'parent').hexdigest()),
        dict(label='match_A_seed101',resolved_config=cfg)]))
    write(bundle/'seed_reservations.json',dict(suites={name:dict(seed_start=start,episodes=count)
          for name,start,count in [('development',1000000,100),('validation',1010000,300),('test',1020000,600)]}))
    root=tmp_path/'experiment'
    experiment.create(bundle,None,root,steps=32,smoke=True)
    for i in range(6):
        metrics=dict(win_rate=0.,goal_scored_rate=0.,mean_score_difference=-.2,
            command_rejection_rate=.99 if i<3 else .1,mean_path_length_m=.5,mean_contact_count=0.)
        write(root/f'validation_{i:02d}'/'evaluation.json',dict(candidates=[dict(validation=metrics)]))
    gate=experiment.decide(root)
    assert not gate['passed'] # Reducing rejections alone does not pass.
    with pytest.raises(ValueError,match='test suite remains unused'):experiment.evaluate_task(root,0,'test')
    parent.write_bytes(b'changed')
    with pytest.raises(ValueError,match='parent changed'):experiment.frozen(root)


def test_diagnosis_requires_complete_matched_verified_reports(tmp_path):
    from decision_making.cluster.rejection_experiment import diagnosis_gate
    with pytest.raises(ValueError,match='all 14'):diagnosis_gate(tmp_path)
    labels=['new_d4w128_return']+[f'match_{c}_seed{s}' for c in 'ABCD' for s in (101,102,103)]+['idle']
    for label in labels:
        write(tmp_path/label/'report.json',dict(label=label,counters_verified=True,replay_parity_verified=label!='idle',
            suite=dict(episodes=100,seed_start=1000000),metrics=dict(command_rejection_rate=.99)))
    assert diagnosis_gate(tmp_path)['confirmed']
    p=tmp_path/'match_A_seed101'/'report.json';r=read(p);r['counters_verified']=False;write(p,r)
    with pytest.raises(ValueError,match='invariants'):diagnosis_gate(tmp_path)

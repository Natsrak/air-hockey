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

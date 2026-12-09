# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
import copy
import json
from pathlib import Path
import numpy as np
import pytest
from decision_making.rl.curriculum import apply, phase_at, preset, validate
from decision_making.rl.train_ppo import load_config, make_env, train


@pytest.fixture(scope='module')
def configs(tmp_path_factory):
    from decision_making.cluster.velocity_curriculum import generate
    return generate(tmp_path_factory.mktemp('v2')/'config',curriculum=True)


def test_boundaries_validation_and_extension():
    c = preset('interception_2d',100)
    validate(c,'interception_2d')
    assert [phase_at(c,n)[0] for n in (0,9,10,19,20,49,50,100,1000)] == [0,0,1,1,2,2,3,3,3]
    for mutate in (lambda x:x.update(reference_steps=0),lambda x:x['phases'][0].update(end_fraction=0),
                   lambda x:x['phases'][-1].update(end_fraction=.9),lambda x:x['phases'][0].update(mixture={'recovery':1})):
        bad=copy.deepcopy(c);mutate(bad)
        with pytest.raises(ValueError):validate(bad,'interception_2d')


@pytest.mark.parametrize('kind',['interception','return'])
def test_training_only_and_possession_sampling(configs,kind):
    cfg=load_config(configs/(kind+'.json'))
    env,evaluation=make_env(cfg),make_env(cfg)
    try:
        original=copy.deepcopy(evaluation.scenario_mixture)
        apply(env,cfg['curriculum'],0)
        a,info=env.reset(seed=12)
        assert info['shot']['possession_mode']=='stationary'
        assert info['shot']['launch_speed']==0
        b,_=env.reset(seed=12)
        np.testing.assert_array_equal(a,b)
        for seed in range(5):
            _,info=env.reset(seed=seed,options={'scenario':'possession','possession_mode':'drifting'})
            assert .02 <= info['shot']['launch_speed'] <= .35
            state=info['state']
            assert np.hypot(state['puck_x']-state['mallet_x'],state['puck_y']-state['mallet_y']) > env.contact_radius
        apply(env,cfg['curriculum'],600000)
        assert evaluation.scenario_mixture==original
        assert cfg['environment_kwargs']['scenario_mixture']==original
        assert info['curriculum_phase']==0  # Current episode retains its reset phase.
    finally:env.close();evaluation.close()


def test_generator_resources_pilot_and_job_names(configs,tmp_path):
    from decision_making.cluster.experiments import read
    from decision_making.cluster.campaign import task_config,submission_command
    c=read(configs/'campaign.json')
    assert c['slurm']['cpus']==8 and c['slurm']['concurrency']==0
    assert c['pilot_steps']==20480
    assert c['match']['config']['curriculum']['phases'][-1]['opponent_speed_multiplier'] == 1.
    cfg=task_config(c,'interception',20480,0)
    assert cfg['curriculum']['reference_steps']==20480
    assert '--job-name=xy_velocity_v2-pilot' in submission_command(Path('xy_velocity_v2'),'pilot',2,c)
    assert '--array=0-1 ' in submission_command(tmp_path,'pilot',2,c)


@pytest.mark.parametrize('workers',[1,2])
def test_phase_training_resume(configs,tmp_path,workers):
    from decision_making.cluster.experiments import checkpoint_state,resume_configuration
    cfg=load_config(configs/'interception.json')
    cfg['execution']=dict(rollout_workers=workers,evaluation_workers=1)
    cfg['curriculum']['reference_steps']=40
    cfg['training'].update(total_steps=40,evaluation_episodes=2)
    cfg['environment_kwargs']['episode_seconds']=.02
    cfg['ppo'].update(rollout_steps=4,update_epochs=1)
    run=train(cfg,output_root=tmp_path/'first')
    rows=[json.loads(line) for line in (run/'curriculum.jsonl').read_text().splitlines()]
    assert [r['phase'] for r in rows]==[0,1,2,2,2,3,3,3,3,3]
    checkpoint=run/'checkpoints/latest.pt'
    extension=resume_configuration(checkpoint_state(checkpoint),44)
    assert extension['curriculum']['reference_steps']==40
    resumed=train(extension,resume=checkpoint,output_root=tmp_path/'resumed')
    assert json.loads((resumed/'curriculum.jsonl').read_text())['phase']==3


def test_diagnostic_common_env(configs):
    from decision_making.cluster.possession_diagnostic import diagnostic_config
    for kind in ('return','match'):
        cfg=diagnostic_config(load_config(configs/(kind+'.json')))
        assert cfg['environment']=='return_2d' and 'curriculum' not in cfg
        assert cfg['environment_kwargs']['scenario_mixture']=={'possession':1.}


def test_reuse_setup_preserves_resources(configs,tmp_path):
    import os,subprocess
    scripts=tmp_path/'bin';scripts.mkdir()
    log=tmp_path/'remote.log'
    for name in ('ssh','rsync'):
        script=scripts/name
        script.write_text('#!/bin/bash\necho "$@" >> "$MOCK_LOG"\ncat >> "$MOCK_LOG"\n')
        script.chmod(0o755)
    env=dict(os.environ,PATH=str(scripts)+':'+os.environ['PATH'],MOCK_LOG=str(log))
    result=subprocess.run(['bash','decision_making/cluster/setup_hardware.sh','testuser','xy_velocity_v2',str(configs),'--reuse-resources'],
                          input='',text=True,capture_output=True,env=env,check=True)
    assert 'xy_velocity_v2_campaign' in result.stdout
    assert 'match-test' in result.stdout
    remote=log.read_text()
    assert "'reuse'" in remote
    assert 'if [[ "$2" == legacy ]]; then' in remote
    assert 'mkdir -- "$1"' in remote


def test_phase_export_transfer_and_playback(configs,tmp_path):
    from decision_making.rl.transfer import transfer_checkpoint
    from decision_making.hardware.export_policy import export
    from decision_making.visualization.view_policy import main as view
    parent=None
    for kind in ('interception','return','match'):
        cfg=load_config(configs/(kind+'.json'))
        cfg['execution']=dict(rollout_workers=2,evaluation_workers=1)
        cfg['training'].update(total_steps=40,evaluation_episodes=1)
        cfg['environment_kwargs']['episode_seconds']=.02
        cfg['ppo'].update(rollout_steps=4,update_epochs=1)
        if 'curriculum' in cfg:cfg['curriculum']['reference_steps']=40
        initial=transfer_checkpoint(parent,cfg,tmp_path/(kind+'_init'),evaluation_episodes=1) if parent else None
        run=train(cfg,resume=initial,output_root=tmp_path/kind)
        if 'curriculum' in cfg:
            rows=[json.loads(x) for x in (run/'curriculum.jsonl').read_text().splitlines()]
            assert set(r['phase'] for r in rows)==set(range(len(cfg['curriculum']['phases'])))
        parent=run/'checkpoints/latest.pt'
        export(parent,tmp_path/(kind+'.npz'))
        view([str(parent),'--headless','--episodes','1'])


def test_possession_breakdown_and_diagnostic(configs,tmp_path):
    from decision_making.cluster.possession_diagnostic import run
    cfg=load_config(configs/'return.json')
    cfg['execution']=dict(rollout_workers=1,evaluation_workers=2)
    cfg['training'].update(total_steps=4,evaluation_episodes=1)
    cfg['environment_kwargs']['episode_seconds']=.02
    cfg['ppo']['update_epochs']=1
    training=train(cfg,output_root=tmp_path/'train')
    report=run([training/'checkpoints/latest.pt'],tmp_path/'diagnostic.json')
    result=report['results'][0]
    assert len(result['episodes'])==100
    assert sum(r['possession_mode']=='stationary' for r in result['episodes'])==50
    assert set(result['metrics']['by_possession_mode'])=={'stationary','drifting'}

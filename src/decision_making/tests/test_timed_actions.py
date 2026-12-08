# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Version-6 motion, full training/export path, and matched campaign contracts."""
import copy
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np
import pytest
from decision_making.hardware.actions import decode_timed_action
from decision_making.physics.gantry_motion import TimedVelocityGantry2D
from decision_making.cluster.timed_curriculum import generate
from decision_making.rl.train_ppo import load_config, make_env, _resolve_config

FIRMWARE = Path(__file__).resolve().parents[2] / 'refactor' / 'refactor-movement' / 'gantry'


def test_action_contract():
    for a, seconds in [(-1, .02), (0, .51), (1, 1.)]:
        decoded = decode_timed_action([0,0,1,1,a], [[0,1],[0,1]], 1.5, [.02,1.])
        np.testing.assert_allclose(decoded, [.5,.5,.75,.75,seconds])
    for action in ([0]*4, [0,0,0,0,float('nan')]):
        with pytest.raises(ValueError):
            decode_timed_action(action, [[0,1],[0,1]], 1.5, [.02,1.])
    for bounds in ([0,1], [1,.02], [.02,float('inf')], [.02,6]):
        with pytest.raises(ValueError):
            decode_timed_action([0]*5, [[0,1],[0,1]], 1.5, bounds)


def test_timed_motion_and_atomic_rejection():
    m = TimedVelocityGantry2D([[0,1],[0,1]])
    m.reset([.2,.2])
    request = [.5,.5,.3,.2,.8]
    assert m.command(request)
    np.testing.assert_allclose(m.advance(.8), [[.5,.5],[.3,.2]])
    assert m.brake_seconds > 0
    m.advance(1)
    np.testing.assert_allclose(m.state()[1], [0,0])
    assert m.command([.4,.4,0,0,.8])
    m.advance(.1)
    before = copy.deepcopy(m.__dict__)
    for bad in ([.9,.9,0,0,.02], [1,1,1,1,1], [.5,.5,0,0,0]):
        assert not m.command(bad)
        for key in ('target','coefficients','request','arrival_velocity','elapsed','duration','brake_seconds'):
            np.testing.assert_equal(m.__dict__[key], before[key])
    position, velocity = m.state()
    assert m.command([.4,.4,0,0,.8])
    assert m.elapsed == 0
    np.testing.assert_allclose(m.state(), [position, velocity])
    assert m.command([.3,.3])  # internal automatic centering


@pytest.fixture(scope='module')
def configs(tmp_path_factory):
    return generate(tmp_path_factory.mktemp('timed')/'config')


def test_matched_campaigns(configs, tmp_path):
    baseline = generate(tmp_path/'baseline', timed=False)
    a = json.loads((configs/'campaign.json').read_text())
    b = json.loads((baseline/'campaign.json').read_text())
    for stage in ('interception','return','match'):
        cfg = a[stage]['config']
        assert cfg['network']['hidden_sizes'] == [64,64]
        assert a[stage]['space']['network.hidden_sizes']['choices'] == [[64,64]]
        assert cfg['interface_version'] == 6
        cfg['interface_version'] = 5
        cfg['environment_kwargs']['action_mode'] = 'xy_velocity'
        cfg['environment_kwargs'].pop('arrival_time_range_s')
    assert a == b
    assert a['evaluation']['test']['seed_start'] == 50000


def test_config_validation(configs):
    cfg = load_config(configs/'interception.json')
    cfg['interface_version'] = 5
    with pytest.raises(ValueError): _resolve_config(cfg)
    cfg['interface_version'] = 6
    cfg['environment_kwargs']['arrival_time_range_s'] = [1, .1]
    with pytest.raises(ValueError): _resolve_config(cfg)


def test_full_training_transfer_export(configs, tmp_path):
    from decision_making.rl.train_ppo import train
    from decision_making.rl.transfer import transfer_checkpoint
    from decision_making.rl.evaluate import load_agent, evaluate
    from decision_making.hardware.export_policy import export
    from decision_making.hardware.policy import Policy
    previous = None
    for kind in ('interception','return','match'):
        cfg = load_config(configs/(kind+'.json'))
        cfg['execution'] = dict(rollout_workers=1,evaluation_workers=1)
        cfg['training'].update(total_steps=8,evaluation_episodes=1)
        cfg['ppo'].update(rollout_steps=4,update_epochs=1,batch_size=4)
        cfg['environment_kwargs']['episode_seconds'] = .1
        if 'curriculum' in cfg: cfg['curriculum']['reference_steps'] = 8
        initial = transfer_checkpoint(previous,cfg,tmp_path/(kind+'_init'),evaluation_episodes=1) if previous else None
        run = train(cfg,resume=initial,output_root=tmp_path/kind)
        previous = run/'checkpoints/latest.pt'
        import sys
        subprocess.run([sys.executable, '-m', 'decision_making.visualization.view_policy', str(previous), '--headless', '--episodes', '1'], check=True, capture_output=True)
        agent, saved = load_agent(previous)
        env = make_env(saved)
        try:
            assert env.action_space.shape == (5,)
            metrics = evaluate(agent,env,[90000])
            assert metrics['requested_duration_count'] > 0
        finally: env.close()
        output = tmp_path/(kind+'.npz')
        report = export(previous,output)
        assert report['maximum_action_error'] < 2e-6
        policy = Policy(output)
        assert len(policy.target(policy.predict(np.zeros(policy.observation_size)))) == 5
        assert policy.meta['arrival_time_range_s'] == [.02,1.]
        wrong = copy.deepcopy(cfg)
        wrong['interface_version'] = 5
        wrong['environment_kwargs']['action_mode'] = 'xy_velocity'
        wrong['environment_kwargs'].pop('arrival_time_range_s')
        with pytest.raises(ValueError, match='Action names'):
            transfer_checkpoint(previous,wrong,tmp_path/(kind+'_bad'),evaluation_episodes=1)


def test_hardware_timing():
    from decision_making.hardware.controller import Controller
    from decision_making.hardware.workspace import constrain_target
    from decision_making.tests.test_hardware_policy import Client, META, state
    meta = dict(META, interface='interception_2d_velocity_time_v6',action_size=5,
                arrival_time_range_s=[.02,1.],y_min=.06,y_max=.63,
                max_acceleration_x=7.,max_acceleration_y=7.)
    c = Controller(Client(),meta,state(),clock=lambda:10.)
    request = [.4,.3,.2,.1,.5]
    assert c.target(request)
    c._service(10.)
    packet = c.client.ser.writes[-1]
    assert packet['t_ms'] == 500
    assert packet['v_mm_ms'] == pytest.approx(np.hypot(.2,.1))
    c._receive(dict(id=10,status='ACCEPTED',t_ms=500),10.01)
    assert c.target(request)  # a new relative arrival, even with identical values
    c._service(10.02)
    c._receive(dict(id=11,status='ERROR',reason='too_fast'),10.03)
    assert c.reference.target == .4
    assert c.target([.3,.2])  # parking uses automatic time
    c._service(10.04)
    assert c.client.ser.writes[-1]['t_ms'] == 0
    assert constrain_target(request,meta) == request


def test_cpp_timed_parity(tmp_path):
    compiler = shutil.which('c++')
    if not compiler: pytest.skip('C++ compiler unavailable')
    source = tmp_path/'check.cpp'
    source.write_text('''#include "trajectory.h"
#include <cstdio>
int main(){ Limits lim{1500,11000,0,1000,0,1000,11000,11000};
for(float t : {0.02f,0.8f}) {
Trajectory tr; auto r=planMove({200,200},{0,0},{500,500},{300,200},t,lim,&tr);
Vec2 p{},v{}; if(r==PLAN_OK) tr.eval(t,&p,&v);
printf("%d %g %g %g %g\\n",r,p.x,p.y,v.x,v.y); }}
'''.replace('#include <cstdio>', '#include <cstdio>\n#include <initializer_list>'))
    exe = tmp_path/'check'
    subprocess.run([compiler,'-std=c++17','-I'+str(FIRMWARE),str(source),str(FIRMWARE/'trajectory.cpp'),'-o',str(exe)],check=True)
    rows = subprocess.check_output([str(exe)],text=True).splitlines()
    for duration, row in zip((.02,.8), rows):
        status,*values = map(float,row.split())
        m = TimedVelocityGantry2D([[0,1],[0,1]])
        m.reset([.2,.2])
        assert m.command([.5,.5,.3,.2,duration]) == (status == 0)
        if status == 0:
            np.testing.assert_allclose(np.concatenate(m.advance(duration)),np.array(values)/1000,atol=1e-6)


def test_automation_registration(tmp_path):
    import os
    repo = tmp_path/'xy_velocity_time_v1'
    scripts = repo/'decision_making/cluster'
    scripts.mkdir(parents=True)
    helper = scripts/'start_timed_automation.sh'
    shutil.copy('decision_making/cluster/start_timed_automation.sh', helper)
    root = repo/'decision_making/runs/xy_velocity_time_v1_campaign'
    root.mkdir(parents=True)
    (root/'campaign.json').write_text('{}')
    automation = tmp_path/'external_automation'
    automation.mkdir()
    (automation/'controller.py').write_text('import json,sys; print(json.dumps(sys.argv[1:]))')
    result = subprocess.run(['bash', str(helper)], env=dict(os.environ,
        CAMPAIGN_AUTOMATION_DIR=str(automation), CAMPAIGN_EMAIL='test@example.com'),
        capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == ['start','--name','xy_velocity_time_v1',
        '--repo',str(repo),'--root',str(root),'--email','test@example.com']

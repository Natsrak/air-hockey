# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
import copy
import numpy as np
import pytest
from decision_making.hardware.actions import decode_action
from decision_making.physics.gantry_motion import VelocityGantry2D
from decision_making.rl.train_ppo import load_config, make_env
from pathlib import Path

FIRMWARE = Path(__file__).resolve().parents[2] / 'refactor' / 'refactor-movement' / 'gantry'


def test_velocity_scaling_and_braking():
    a = decode_action([0,0,1,1], [[0,1],[0,1]], 1.5)
    np.testing.assert_allclose(a, [.5,.5,.75,.75])
    m = VelocityGantry2D([[0,1],[0,1]])
    m.reset([.2,.2])
    assert m.command([.5,.5,.3,.2])
    duration = m.duration
    np.testing.assert_allclose(m.advance(duration)[0], [.5,.5])
    np.testing.assert_allclose(m.state()[1], [.3,.2])
    end = np.array([.5,.5])+np.array([.3,.2])*m.brake_seconds/2
    np.testing.assert_allclose(m.advance(10)[0], end)
    np.testing.assert_allclose(m.state()[1], 0)
    assert m.command([.5,.5,.3,.2])
    np.testing.assert_allclose(m.state()[0], end)


def test_preemption_and_rejection():
    m = VelocityGantry2D([[0,1],[0,1]])
    m.reset([.2,.2])
    assert m.command([.5,.5,.2,.2])
    m.advance(.05)
    before = m.state()
    assert not m.command([1,1,1,1])
    for a,b in zip(before,m.state()):
        np.testing.assert_allclose(a,b)
    assert m.command([.6,.4,-.1,.1])
    for a,b in zip(before,m.state()):
        np.testing.assert_allclose(a,b)


@pytest.mark.parametrize('kind',['interception','return','match'])
def test_velocity_environments(kind, config_dir):
    cfg = load_config(config_dir/(kind+'.json'))
    env = make_env(cfg)
    try:
        obs,_ = env.reset(seed=3)
        assert env.action_space.shape == (4,)
        obs,r,term,trunc,info = env.step(np.zeros(4))
        assert np.isfinite(obs).all()
    finally:
        env.close()


def test_environment_advantages_do_not_mix():
    from decision_making.rl.rollout_buffer import RolloutBuffer, Transition
    b = RolloutBuffer(4)
    for reward, worker in [(1,0),(10,1),(2,0),(20,1)]:
        b.add(Transition(np.zeros(1),np.zeros(1),reward,0.,0.,0.,False,False,worker))
    b.compute_advantages(1,1)
    np.testing.assert_allclose(b.advantages,[3,30,2,20])


def test_parallel_evaluation_equivalence(config_dir):
    from decision_making.rl.ppo_agent import PPOAgent
    from decision_making.rl.evaluate import evaluate
    cfg = load_config(config_dir/'match.json')
    cfg['environment_kwargs']['episode_seconds'] = .1
    env = make_env(cfg)
    agent = PPOAgent(12,4,cfg)
    try:
        serial_records, parallel_records = [], []
        serial = evaluate(agent,env,[100,101,102],episode_records=serial_records)
        env.training_config['execution']['evaluation_workers'] = 2
        parallel = evaluate(agent,env,[100,101,102],episode_records=parallel_records)
        assert serial == parallel
        assert serial_records == parallel_records
    finally:
        env.close()


@pytest.fixture(scope='module')
def config_dir(tmp_path_factory):
    from decision_making.cluster.velocity_curriculum import generate
    return generate(tmp_path_factory.mktemp('velocity')/'config')


def test_cpp_planner_parity(tmp_path):
    import subprocess
    import shutil
    compiler = shutil.which('c++')
    if not compiler:
        pytest.skip('C++ compiler unavailable')
    source = tmp_path/'check.cpp'
    source.write_text('''#include "trajectory.h"
#include <cstdio>
int main(){ Limits lim{1500,11000,0,1000,0,1000,11000,11000};
Trajectory tr; auto r=planMove({200,200},{0,0},{500,500},{300,200},0,lim,&tr);
Vec2 p,v; tr.eval(tr.endS+1,&p,&v);
printf("%d %.9g %.9g %.9g %.9g",r,tr.arriveS,tr.endS,p.x,p.y); }
''')
    executable = tmp_path/'check'
    subprocess.run([compiler,'-std=c++17','-I'+str(FIRMWARE),str(source),str(FIRMWARE/'trajectory.cpp'),'-o',str(executable)],check=True)
    status,arrival,end,x,y = map(float,subprocess.check_output([str(executable)],text=True).split())
    m = VelocityGantry2D([[0,1],[0,1]])
    m.reset([.2,.2])
    assert m.command([.5,.5,.3,.2]) and status == 0
    assert m.duration == pytest.approx(arrival,abs=.002)
    np.testing.assert_allclose(m.advance(10)[0],[x/1000,y/1000],atol=1e-5)


def test_parallel_rollout_partial_and_export(config_dir, tmp_path):
    from decision_making.rl.train_ppo import train
    from decision_making.hardware.export_policy import export
    from decision_making.hardware.policy import Policy
    cfg = load_config(config_dir/'interception.json')
    cfg['execution'] = dict(rollout_workers=2,evaluation_workers=2)
    cfg['training'].update(total_steps=7,evaluation_episodes=2)
    cfg['environment_kwargs']['episode_seconds'] = .1
    cfg['ppo']['update_epochs'] = 1
    run = train(cfg,output_root=tmp_path/'train')
    output = tmp_path/'policy.npz'
    export(run/'checkpoints/latest.pt',output)
    p = Policy(output)
    assert len(p.target(p.predict(np.zeros(8)))) == 4


def test_trial_expansion_reproducible(config_dir):
    from decision_making.cluster.experiments import read, initialization
    from decision_making.cluster.campaign import expand_trials
    c = read(config_dir/'campaign.json')['interception']
    task = dict(kind='sweep',config=c['config'],space=c['space'],trials=2,initialization=initialization())
    assert expand_trials([task],42) == expand_trials([task],42)
    assert len(expand_trials([task],42)) == 2


def test_curriculum_transfer_and_goal_export(config_dir, tmp_path):
    from decision_making.rl.train_ppo import train
    from decision_making.rl.transfer import transfer_checkpoint
    from decision_making.hardware.export_policy import export
    from decision_making.hardware.policy import Policy
    previous = None
    for kind in ('interception','return','match'):
        cfg = load_config(config_dir/(kind+'.json'))
        cfg['training'].update(total_steps=4,evaluation_episodes=1)
        cfg['environment_kwargs']['episode_seconds'] = .1
        cfg['ppo']['update_epochs'] = 1
        if previous is not None:
            initial = transfer_checkpoint(previous,cfg,tmp_path/(kind+'_init'),evaluation_episodes=1)
        else:
            initial = None
        run = train(cfg,resume=initial,output_root=tmp_path/kind)
        previous = run/'checkpoints/latest.pt'
        output = tmp_path/(kind+'.npz')
        export(previous,output)
        policy = Policy(output)
        observation = policy.observation(np.zeros(4),np.zeros(4),None,0,goal_features=(True,False,1,0))
        assert observation.shape == ((8,) if kind == 'interception' else (12,))
        if kind != 'interception':
            np.testing.assert_array_equal(observation[-4:],[1,0,1,0])


def test_setup_script_modes(tmp_path):
    import os
    import subprocess
    scripts = tmp_path/'bin'
    scripts.mkdir()
    log = tmp_path/'ssh.log'
    for name in ('ssh','rsync'):
        script = scripts/name
        script.write_text('#!/bin/bash\necho "$@" >> "$MOCK_LOG"\ncat >> "$MOCK_LOG"\n')
        script.chmod(0o755)
    env = dict(os.environ,PATH=str(scripts)+':'+os.environ['PATH'],MOCK_LOG=str(log))
    # rsync must not consume setup's input; all commands receive EOF here.
    cfg = tmp_path/'config'
    cfg.mkdir()
    for name in ('campaign','interception','return','interception_smoke','return_smoke'):
        (cfg/(name+'.json')).write_text('{}')
    result = subprocess.run(['bash','decision_making/cluster/setup_hardware.sh','testuser','new_run',str(cfg)],
                            input='',text=True,capture_output=True,env=env,check=True)
    assert 'campaign not frozen' in result.stdout
    assert 'match-test' in result.stdout
    assert 'benchmark_velocity' in result.stdout
    assert 'mkdir -- "$1"' in log.read_text()
    assert 'benchmark' in log.read_text()


def test_velocity_hardware_packet_and_brake_reference():
    from decision_making.hardware.controller import Controller
    from decision_making.tests.test_hardware_policy import Client, META, state
    meta = dict(META, interface='interception_2d_velocity_v5',action_size=4,
                y_min=.06,y_max=.63,max_acceleration_x=7.,max_acceleration_y=7.)
    controller = Controller(Client(),meta,state(),clock=lambda:10.)
    assert controller.target([.4,.3,.2,.1])
    controller._service(10.)
    packet = controller.client.ser.writes[-1]
    assert packet['v_mm_ms'] == pytest.approx(np.hypot(.2,.1))
    assert packet['angle_rad'] == pytest.approx(np.arctan2(.1,.2))
    controller._receive(dict(id=10,status='ACCEPTED',t_ms=500),10.01)
    assert controller.reference.state(10.5)[1] == pytest.approx(.2)
    assert controller.reference.state(20.)[1] == 0
    assert not controller.target([.4,.3,.2,.1])


def test_evaluation_update_cadence(config_dir,tmp_path):
    import csv
    from decision_making.rl.train_ppo import train
    cfg = load_config(config_dir/'interception.json')
    assert cfg['ppo']['rollout_steps'] == 2048
    assert cfg['training']['evaluate_every_updates'] == 10
    cfg['ppo'].update(rollout_steps=2,update_epochs=1)
    cfg['training'].update(total_steps=22,evaluation_episodes=1)
    cfg['environment_kwargs']['episode_seconds'] = .02
    run = train(cfg,output_root=tmp_path)
    rows = list(csv.DictReader((run/'metrics.csv').open()))
    assert [int(r['environment_steps']) for r in rows if r['success_rate']] == [0,20,22]


def test_parallel_evaluation_candidate_architecture(config_dir):
    from decision_making.rl.ppo_agent import PPOAgent
    from decision_making.rl.evaluate import evaluate
    cfg = load_config(config_dir/'match.json')
    cfg['environment_kwargs']['episode_seconds'] = .02
    env = make_env(cfg)
    cfg['network']['hidden_sizes'] = [64,64]
    agent = PPOAgent(12,4,cfg)
    try:
        expected = evaluate(agent,env,[1,2])
        env.training_config['execution']['evaluation_workers'] = 2
        assert evaluate(agent,env,[1,2]) == expected
    finally:
        env.close()


def test_velocity_campaign_has_no_array_throttle(config_dir,tmp_path):
    from decision_making.cluster.campaign import resolve_campaign, submission_command
    from decision_making.cluster.benchmark_velocity import select
    from decision_making.cluster.experiments import read, write
    c = resolve_campaign(config_dir/'campaign.json')
    assert c['slurm']['concurrency'] == 0
    command = submission_command(tmp_path,'pilot',2,c)
    assert '--array=0-1 ' in command and '%0' not in command
    c['slurm']['concurrency'] = 3
    assert '--array=0-8%3' in submission_command(tmp_path,'pilot',9,c)
    # Selection upgrades configuration packages generated before this default.
    old = read(config_dir/'campaign.json')
    old['slurm']['concurrency'] = 1
    package = tmp_path/'package'
    write(package/'campaign.json',old)
    report = tmp_path/'benchmark.json'
    write(report,dict(cpus=8,steps=20480,episodes=10,wall_seconds=100))
    output = tmp_path/'selected.json'
    select(package,[report],output)
    assert read(output)['slurm']['concurrency'] == 0


def test_position_and_zero_velocity_motion_share_preemption_and_rejection():
    from decision_making.physics.gantry_motion import CubicGantry2D
    bounds=[[.06,.60],[.06,.63]]
    a=CubicGantry2D(bounds,1.5,7.,7.,7.)
    b=VelocityGantry2D(bounds,1.5,7.,7.,7.)
    for motion in (a,b):motion.reset([.2,.2])
    # Repeated requests, changing targets while moving, and rejected requests
    # must leave the same accepted physical trajectory in both planners.
    for target in ([.4,.4],[.4,.4],[.3,.35],[2.,2.],[.25,.3]):
        accepted=[a.command(target),b.command([*target,0.,0.])]
        assert accepted[0]==accepted[1]
        for _ in range(4):
            left=a.advance(.02);right=b.advance(.02)
            for x,y in zip(left,right):np.testing.assert_allclose(x,y,atol=1e-12,rtol=0)

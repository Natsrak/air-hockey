# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Scoring, sensing and the matched campaign graph, including real tiny PPO jobs."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from decision_making.rl.train_ppo import load_config, make_env, _resolve_config, save_checkpoint, load_checkpoint
from decision_making.rl.ppo_agent import PPOAgent
from decision_making.rl.curriculum import preset, apply, validate
from decision_making.rl.opponent_observations import OpponentSensor, sensor_config, SCHEMA
from decision_making.rl.transfer import copy_actor, planned_xy_adapter
from decision_making.cluster.experiments import REPO, read, write, checksum, code_fingerprint
from decision_making.cluster import scoring_campaigns as experiment, campaign


def config(kind='match_2d'):
    c=load_config(REPO/f'decision_making/rl/configs/{kind}.json')
    c.pop('curriculum',None)
    c['environment_kwargs']['episode_seconds']=.04
    c['network']['hidden_sizes']=[8,8]
    c['ppo'].update(rollout_steps=4,batch_size=2,update_epochs=1)
    c['training'].update(total_steps=16,evaluation_episodes=2,evaluate_every_updates=1)
    c['early_stopping']['enabled']=False
    c['execution']=dict(rollout_workers=1,evaluation_workers=1)
    if kind=='return_2d':
        c['environment_kwargs']['scenario_mixture']={'possession':1.}
    return c


def test_difficulty_applies_only_at_match_reset():
    c=config(); c['curriculum']=preset('match_2d',100)
    env=make_env(c)
    try:
        apply(env,c['curriculum'],0);env.reset(seed=4)
        assert env.active_opponent_speed==.75
        apply(env,c['curriculum'],25)
        assert env.active_opponent_speed==.75
        env._serve('robot')
        assert env.active_opponent_speed==.75
        env.reset();assert env.active_opponent_speed==1.125
        apply(env,c['curriculum'],500);env.reset()
        assert env.active_opponent_speed==1.5
        assert env.curriculum_phase==2
        other=make_env(c);other.reset(seed=4)
        assert other.active_opponent_speed==1.5 # construction/evaluation never applies training schedule
        other.close()
    finally:env.close()


@pytest.mark.parametrize('value',[0,-1,float('nan'),True])
def test_invalid_difficulty(value):
    c=preset('match_2d',100);c['phases'][0]['opponent_speed_multiplier']=value
    with pytest.raises(ValueError):validate(c,'match_2d')


def test_sensor_holds_age_and_reacquires():
    s=OpponentSensor(dict(position_noise_std_m=0,episode_bias_std_m=0,dropout_start_probability=0),np.random.default_rng(3))
    first=s.observe(0,[.2,1]);assert first[2]==1
    s.gap_until=2.
    x=s.observe(.2,[.5,1.1]);np.testing.assert_allclose(x,[.2,1,0,.2])
    np.testing.assert_array_equal(s.observe(.2,[.7,1.2]),x)
    assert s.observe(1.5,[.7,1.2])[3]==1
    np.testing.assert_allclose(s.observe(2.,[.5,1.1]),[.5,1.1,1,0])
    s.reset_history();s.gap_until=2.
    np.testing.assert_array_equal(s.observe(0,[.2,1]),[0,0,0,1])


def test_sensing_repeatability_serves_and_transfer():
    a=config('return_2d');b=config();b['observation_schema']=SCHEMA
    x,y=make_env(a),make_env(b)
    try:
        obs,_=y.reset(seed=7,options={'server':'robot'})
        assert obs.shape==(16,)
        assert obs[15]==0 or obs[14]==0
        np.testing.assert_array_equal(obs,y._observation())
        np.testing.assert_array_equal(obs,y.reset(seed=7,options={'server':'robot'})[0])
        y.step(np.zeros(2));y._serve('opponent')
        assert y.opponent_sensor.last_seen is None
        src=PPOAgent(12,2,a);dst=PPOAgent(16,2,b)
        interfaces=planned_xy_adapter(a,b,x,y)
        critic={k:v.clone() for k,v in dst.network.critic.state_dict().items()}
        copy_actor(src,dst,*[interfaces[0][0],interfaces[1][0],interfaces[0][1],interfaces[1][1]])
        assert torch.count_nonzero(dst.network.actor[0].weight[:,12:])==0
        inputs=torch.randn(10,16)
        torch.testing.assert_close(src.network.actor(inputs[:,:12]),dst.network.actor(inputs))
        for k,v in critic.items():torch.testing.assert_close(v,dst.network.critic.state_dict()[k])
        torch.testing.assert_close(src.network.log_std,dst.network.log_std)
    finally:x.close();y.close()


def test_sensor_does_not_change_serve_rng():
    a=config();a['environment_kwargs']['vary_serves']=True
    b=copy.deepcopy(a);b['observation_schema']=SCHEMA
    x,y=make_env(a),make_env(b)
    try:
        for seed in [2,None,None]:
            x.reset(seed=seed);y.reset(seed=seed)
            assert x.initial_server==y.initial_server
            assert x.initial_serve_position==y.initial_serve_position
    finally:x.close();y.close()


def test_reward_change_cannot_resume(tmp_path):
    a=config('return_2d');agent=PPOAgent(12,2,a)
    path=tmp_path/'parent.pt'
    save_checkpoint(path,agent,a,environment_steps=0,update_count=0,best_success_rate=0)
    b=copy.deepcopy(a);b['environment_kwargs']['return_bonus']=0
    with pytest.raises(ValueError,match='incompatible'):load_checkpoint(path,agent,b)
    assert make_env(a).return_bonus==.25
    with pytest.raises(ValueError):_resolve_config(dict(a,observation_schema=SCHEMA))


def source_fixture(tmp_path, hidden_sizes=None):
    root=tmp_path/'source';root.mkdir()
    source=config('return_2d')
    if hidden_sizes is not None:source['network']['hidden_sizes']=list(hidden_sizes)
    agent=PPOAgent(12,2,source)
    checkpoint=root/'parent.pt'
    save_checkpoint(checkpoint,agent,source,environment_steps=0,update_count=0,best_success_rate=0)
    parent=dict(id='source:0',seed=0,config=source,checkpoint=str(checkpoint),checkpoint_sha256=checksum(checkpoint),validation=dict(mean_return=.2))
    c=dict(return_=None,match=dict(config=config()),slurm=dict(partition='compsci',cpus=2,mem_gb=8,time='01:00:00',concurrency=1),
           evaluation=dict(development=dict(seed_start=10000,episodes=2),validation=dict(seed_start=20000,episodes=2),test=dict(seed_start=30000,episodes=2),probe_limit=8,bootstrap_samples=10),code_fingerprint=code_fingerprint())
    write(root/'campaign.json',c)
    write(root/'pool/collected.json',dict(candidates=[parent],target_met=True))
    write(root/'test/collected.json',dict(candidates=[parent]))
    return root


@pytest.mark.parametrize('hidden_sizes', [(8,8), (128,128,128,128)])
def test_real_four_campaign_workflow(tmp_path, hidden_sizes):
    source=source_fixture(tmp_path,hidden_sizes)
    frozen=read(source/'campaign.json');frozen['slurm']['nice']=1000;write(source/'campaign.json',frozen)
    roots=experiment.generate(source,tmp_path/'experiments',steps=16,episodes=2)
    assert all(read(r/'campaign.json')['slurm']['nice']==0 for r in roots.values())
    # Downstream can be generated before any scoring artifacts exist.
    with pytest.raises(ValueError,match='prerequisite'):
        experiment.tasks(read(roots['C']/'campaign.json'),roots['C'],'experiment-match')
    for name in 'ABCD':
        root=roots[name];c=read(root/'campaign.json')
        for stage in c['workflow']['stages']:
            tasks=campaign.prepare(None,root,stage)['tasks']
            if stage in ('bridge-train','experiment-match'):
                assert all(t['config']['network']['hidden_sizes']==list(hidden_sizes) for t in tasks)
            for i in range(len(tasks)):campaign.run_task(root,stage,i)
            campaign.collect(root,stage)
    for seed in experiment.SEEDS:
        parents=[]
        for name in 'BCD':
            manifest=read(roots[name]/'experiment-match/tasks.json')
            parents.append(next(t['initialization']['source_sha256'] for t in manifest['tasks'] if t['config']['seed']==seed))
        assert len(set(parents))==1
    rows=experiment.compare(tmp_path/'experiments')
    assert len(rows)==78 # 6 bridge + 4 conditions x 3 variants x 3 seeds x 2 suites
    report=read(roots['D']/'experiment-test/report.json')
    assert set(report['evaluations'])=={'clean','noisy','stress'}


def test_scoring_rewards_keep_bookkeeping_and_goal_penalties():
    from decision_making.rl.return_2d_env import Return2DEnv
    for bonus in (.25,0.):
        env=Return2DEnv(frame_skip=1,return_bonus=bonus)
        try:
            env.reset(seed=1)
            env.contacted=True
            env._spawn_puck((.15,env.return_y-.001),(0.,1.))
            _,reward,done,truncated,info=env.step([0.,0.])
            assert reward==bonus and info['successful_return']
            env._spawn_puck((.15,env.return_y-.001),(0.,1.))
            assert env.step([0.,0.])[1]==0
            # The reward calculation continues to score actual goal events.
            env.physics.check_goal=lambda:'robot'
            assert env.step([0.,0.])[1]==-1
        finally:env.close()


def test_opponent_export_and_parallel_resume(tmp_path):
    from decision_making.rl.train_ppo import train
    from decision_making.rl.evaluate import load_agent
    from decision_making.hardware.export_policy import export
    from decision_making.hardware.policy import Policy
    c=config();c['interface_version']=5
    c['environment_kwargs']['action_mode']='xy_velocity'
    c['observation_schema']=SCHEMA
    c['execution']['rollout_workers']=2
    c['curriculum']=preset('match_2d',16)
    run=train(c,output_root=tmp_path/'train')
    rows=[json.loads(line) for line in (run/'curriculum.jsonl').read_text().splitlines()]
    assert {r['phase'] for r in rows}=={0,1,2}
    assert any(e['opponent_speed']==.75 for r in rows for e in r['episodes'])
    output=tmp_path/'actor.npz'
    export(run/'checkpoints/latest.pt',output)
    actor=Policy(output)
    assert actor.observation_size==16
    assert actor.observation([.2,.5,0,0],[.3,.2,0,0],None,0,opponent=([.3,1.],True,0)).shape==(16,)
    agent,saved=load_agent(run/'checkpoints/latest.pt')
    longer=copy.deepcopy(c);longer['training']['total_steps']=20
    resumed=train(longer,resume=run/'checkpoints/latest.pt',output_root=tmp_path/'resume')
    phases=[json.loads(line)['phase'] for line in (resumed/'curriculum.jsonl').read_text().splitlines()]
    assert phases==[2]
    assert saved['observation_schema']==SCHEMA

# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
import numpy as np
import pytest

from decision_making.rl.match_2d_env import Match2DEnv


@pytest.fixture
def env():
    env = Match2DEnv(action_mode='xy_velocity_time', observation_schema='opponent_position_v1',
                     vary_serves=True, command_interval_ms=80, rejection_penalty_per_second=.5,
                     serve_curriculum=True, opponent_sensor=dict(dropout_start_probability=.2))
    yield env
    env.close()


def test_hold_rejection_retry_release_and_respawn(env, monkeypatch):
    env.reset(seed=1)
    replies = iter([False, True, True, True, True])
    monkeypatch.setattr(env.motion,'command',lambda target: next(replies))
    action = np.zeros(5)
    _, reward, _, _, info = env.step(action)
    assert info['command_reason'] != 'held' and reward < 0
    assert env.step(action)[-1]['command_accepted']
    for _ in range(3):
        _, reward, _, _, info = env.step(action)
        assert info['command_reason'] == 'held' and reward == 0
    info = env.step(action)[-1]
    assert info['command_count'] == 3 and info['rejected_commands'] == 1
    monkeypatch.setattr(env.physics, 'check_goal', lambda: 'robot')
    assert env.step(action)[-1]['command_reason'] == 'held'
    assert env.step(action)[-1]['command_accepted']
    env.reset(seed=1)
    assert env.step(action)[-1]['command_accepted']


def test_short_requested_arrival(env,monkeypatch):
    env.reset(seed=4)
    monkeypatch.setattr(env.motion,'command',lambda target: True)
    # 30 ms lies between decision ticks. First eligible tick is 40 ms.
    action = [0,0,0,0,2*(.030-.020)/.980-1]
    assert [env.step(action)[-1]['command_reason'] for _ in range(3)] == ['accepted','held','accepted']


def test_stationary_serve_sensor_and_collision(env):
    opts = dict(serve_practice=True,defender_side='left')
    obs,_ = env.reset(seed=5, options=opts)
    pos = env.opponent_park
    assert pos[0] < env.center_x and obs.shape == (16,)
    opts.update(puck_position=(pos[0],pos[1]-.10),puck_velocity=(0.,.8))
    env.reset(seed=5, options=opts)
    assert env.opponent_park == pos
    visible = set()
    bounced = False
    while True:
        obs, _, terminal, truncated, info = env.step(np.zeros(5))
        visible.add(obs[-2])
        state = info['state']
        assert np.linalg.norm(np.array([state['opponent_x'],state['opponent_y']])-pos) < .005
        bounced |= state['puck_vy'] < -.05
        if terminal or truncated:
            break
    assert bounced and visible == {0.,1.}
    env.reset(seed=5,options=dict(serve_practice=True,puck_position=(env.center_x, env.length*.7)))
    while True:
        _, _, terminal, truncated, _ = env.step(np.zeros(5))
        if terminal or truncated:
            break
    assert truncated and not terminal and env.elapsed == pytest.approx(5.)
    env.training_step = 500000
    env.reset(seed=5)
    assert not env.practice and env.episode_seconds == 30.


def test_practice_goal_terminates_without_respawn(env,monkeypatch):
    env.reset(seed=2,options=dict(serve_practice=True))
    monkeypatch.setattr(env.physics,'check_goal',lambda: 'opponent')
    _,reward,terminal,truncated,info = env.step(np.zeros(5))
    assert terminal and not truncated and reward > .99 and info['score']['robot'] == 1
    assert info['server'] == 'robot'


def test_timing_gate_pooled_and_across_actors(tmp_path):
    from decision_making.cluster.serve_timing_study import load, select, write
    for ms, incoming, crossings in [(20,(20,20,20),50), (40,(23,23,23),48), (80,(30,20,20),50)]:
        for actor, touches in enumerate(incoming):
            rows = [dict(side='robot',counts=dict(games=50,opening_crossing=crossings)),
                    dict(side='opponent',counts=dict(games=50,opening_opportunity=50,opening_contact=touches))]
            write(tmp_path/'timing'/f'{ms}_{actor}.json',rows)
    select(tmp_path)
    assert load(tmp_path/'timing_selection.json')['interval_ms'] == 40


def test_practice_schedule_counts_and_eval_isolation(env):
    for step, expected in [(0,.75),(250000,.25),(500000,0.)]:
        env.training_step = step
        count = 0
        for seed in range(100):
            env.reset(seed=seed)
            count += env.practice
        assert abs(count/100-expected) < .12
        if expected == 0:
            assert count == 0
    env.training_step = None
    for seed in range(5):
        env.reset(seed=seed)
        assert not env.practice


def test_parallel_study_counts_partial_episodes(tmp_path):
    import json
    from pathlib import Path
    from decision_making.rl.train_ppo import train

    config = json.loads((Path(__file__).parents[1]/'rl/configs/match_2d.json').read_text())
    config.update(interface_version=6, observation_schema='opponent_position_v1', seed=601,
                  execution=dict(rollout_workers=4, evaluation_workers=8))
    config['environment_kwargs'].update(action_mode='xy_velocity_time', vary_serves=True,
                                       serve_curriculum=True, command_interval_ms=20, episode_seconds=.06)
    config['training'].update(total_steps=32, evaluation_episodes=8, evaluate_every_updates=1)
    config['ppo'].update(rollout_steps=32, batch_size=8, update_epochs=1)
    run = train(config,output_root=tmp_path)
    counts = json.loads((run/'summary.json').read_text())['episode_modes']
    assert sum(c['transitions'] for c in counts.values()) == 32
    assert counts['practice']['transitions'] > 0
    assert sum(c['attempts'] for c in counts.values()) >= 4


def test_drill_speed_changes_at_resets_and_keeps_live_difficulty(env):
    env.drill_schedule = dict(branch_step=256000, phase_steps=81920,
                              speeds=[.25, .5, 1.], start_probability=1.)
    env.set_opponent_difficulty(1, .75, .75)
    for step, speed in [(256000,.25), (337919,.25), (337920,.5), (419840,1.)]:
        env.training_step = step
        env.reset(seed=7)
        assert env.practice and env.episode_seconds == 5.
        env.step(np.zeros(5))
        assert env.drill_speed == speed
        assert env.active_opponent_speed == speed * env.full_opponent_speed
        assert env.active_opponent_acceleration == speed * env.full_opponent_acceleration
    env.drill_schedule['start_probability'] = 0.
    env.reset(seed=7)
    assert not env.practice and env.episode_seconds == 30.
    assert env.active_opponent_speed == .75 * env.full_opponent_speed


def test_positive_drill_speed_keeps_initial_observation_and_moves(env):
    opts = dict(serve_practice=True, defender_side='left',
                puck_position=(env.center_x, env.length*.7))
    stationary, initial = env.reset(seed=5, options=opts)
    moving, info = env.reset(seed=5, options=dict(opts, drill_speed=.25))
    np.testing.assert_array_equal(moving, stationary)
    assert initial['state'] == info['state']
    start = info['state']['opponent_x']
    displacement = 0.
    while True:
        _, _, terminal, truncated, info = env.step(np.zeros(5))
        displacement = max(displacement,abs(info['state']['opponent_x']-start))
        if terminal or truncated:
            break
    assert displacement > .005

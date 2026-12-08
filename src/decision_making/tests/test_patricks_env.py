# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from decision_making.rl.curriculum import apply, preset
from decision_making.rl.patricks_env import PatricksEnv, schedule
from decision_making.rl.train_ppo import load_config, make_env

CONFIG = Path(__file__).parents[1] / 'rl/configs/patricks_env.json'
GOAL_X = .3282


def custom(position, velocity, paddle=(.3, .2)):
    return dict(puck_position=position, puck_velocity=velocity, paddle_position=paddle)


def finish(env, action=(0., 0.)):
    total = 0.
    while True:
        _, reward, done, timeout, info = env.step(action)
        total += reward
        if done or timeout:
            return total, done, timeout, info


def test_registry_sensors_curriculum_and_paired_speed_bands():
    config = load_config(CONFIG)
    with closing(make_env(config)) as first, closing(PatricksEnv(defense_mode='enforced')) as second:
        obs, _ = first.reset(seed=7, options=custom((.25, .7), (0., -.5)))
        assert obs.shape == (8,) and obs.dtype == np.float32
        np.testing.assert_allclose(obs, [.25, .7, 0., 0., .3, .2, 0., 0.])
        obs, *_ = first.step((1., 1.))
        assert obs[1] < .7 and obs[3] < 0 and obs[6] > 0 and obs[7] > 0

        evaluation = schedule(64)
        assert sum(row.get('crawl_band') == 'crawl_low' for row in evaluation) == 8
        assert sum(row.get('crawl_band') == 'crawl_high' for row in evaluation) == 8
        for seed, options in enumerate(schedule(8)):
            obs_a, info_a = first.reset(seed=seed, options=options)
            obs_b, info_b = second.reset(seed=seed, options=options)
            np.testing.assert_array_equal(obs_a, obs_b)
            assert info_a['shot'] == info_b['shot']
            assert info_a['initially_feasible'] == info_b['initially_feasible']
            if options.get('crawl_band'):
                speed = info_a['shot']['launch_speed']
                assert (.10 <= speed < .20 if options['crawl_band'] == 'crawl_low' else .20 <= speed < .35)
                while first.incoming_speed is None and not first._finished:
                    first.step((0., -1.))
                assert first.incoming_speed >= .02
        curriculum = preset('patricks_env', 1000)
        for step, index in ((0, 0), (250, 1), (625, 2)):
            assert apply(first, curriculum, step)[0] == index
            _, info = first.reset(seed=8, options={'feed': 'direct'})
            assert info['curriculum_phase'] == index


def test_feasibility_respects_travel_time_and_does_not_mutate_motion():
    with closing(PatricksEnv()) as env:
        env.reset(seed=5, options=custom((.48, .40), (0., 0.)))
        planner = env.xy_motion
        state = env.physics.get_state()
        env.search.ready = True
        env.search.positions = np.array([[.48, .40]])
        env.search.times = np.array([.02])
        assert not env.search.feasible(state)
        env.search.times = np.array([1.0])
        assert env.search.feasible(state)
        np.testing.assert_array_equal(planner.state()[0], [.3, .2])
        np.testing.assert_array_equal(planner.state()[1], [0., 0.])
        assert planner.elapsed == env.physics.data.time == 0
        env.search.positions[:] = [.01, 1.]
        assert not env.search.feasible(state)


@pytest.mark.parametrize(('position', 'velocity', 'outcome', 'expected'), [
    ((GOAL_X, 1.28), (0., .8), 'goal_scored', 2.),
    ((.12, 1.27), (0., .8), 'opponent_back_wall', 1.25),
    ((GOAL_X, .10), (0., -1.), 'goal_conceded', -2.5),
])
def test_terminal_events(position, velocity, outcome, expected):
    with closing(PatricksEnv()) as env:
        env.reset(seed=0, options=custom(position, velocity, paddle=(.5, .24)))
        reward, done, timeout, info = finish(env)
        assert done and not timeout and info['outcome'] == outcome
        assert reward == expected


def test_initial_feasible_miss_survives_policy_movement_and_concession(monkeypatch):
    with closing(PatricksEnv()) as env:
        env.reset(seed=0, options=custom((GOAL_X, .15), (0., -1.), paddle=(.52, .24)))
        env.currently_feasible = True
        monkeypatch.setattr(env.search, 'feasible', lambda _: False)
        reward, done, timeout, info = finish(env, action=(1., 1.))
        assert done and not timeout
        assert info['outcome'] == 'goal_conceded'
        assert info['feasible_misses'] == 1
        assert reward == -3.5


def test_stationary_opener_and_shortened_stall_step(monkeypatch):
    with closing(PatricksEnv()) as env:
        monkeypatch.setattr(env.search, 'feasible', lambda _: False)
        env.reset(seed=0, options=custom((.44, .4), (0., 0.)))
        _, done, timeout, info = finish(env, action=(-1., -1.))
        assert timeout and not done
        assert info['outcome'] == 'timeout' and info['state']['time'] == pytest.approx(10.)

        env.reset(seed=0, options=custom((.44, .4), (.021, 0.)))
        env.physics._set_velocity('puck_x', 0.)
        monkeypatch.setattr(env.xy_motion, 'command', lambda _: False)
        reward, done, timeout, info = finish(env, action=(1., 1.))
        assert done and not timeout and info['outcome'] == 'stall'
        assert info['state']['time'] == pytest.approx(.25)
        assert reward == pytest.approx(-.125)


def test_enforced_fallback_switches_after_robot_wall_rebound(monkeypatch):
    with closing(PatricksEnv(defense_mode='enforced')) as env:
        monkeypatch.setattr(env.search, 'feasible', lambda state: state['puck_vy'] > 0.05)
        env.reset(seed=0, options=custom((.14, .13), (0., -1.), paddle=(.5, .35)))
        saw_fallback = False
        for _ in range(30):
            _, _, done, timeout, info = env.step((.5, .5))
            assert not done and not timeout
            if info['policy_command_accepted'] is None:
                saw_fallback = True
            else:
                assert saw_fallback and info['state']['puck_vy'] > 0
                assert info['feasible_misses'] == 0
                break
        else:
            pytest.fail('Policy control did not resume after the rebound')


def test_goal_takes_precedence_over_back_wall_contact(monkeypatch):
    with closing(PatricksEnv()) as env:
        env.reset(seed=0, options=custom((GOAL_X, 1.28), (0., .8), paddle=(.5, .24)))
        monkeypatch.setattr(env, '_wall_contact',
                            lambda walls, physics: walls is env.far_wall and bool(physics.check_goal()))
        reward, done, timeout, info = finish(env)
        assert done and not timeout
        assert info['outcome'] == 'goal_scored'
        assert reward == 2.

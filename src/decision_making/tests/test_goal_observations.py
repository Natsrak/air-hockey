# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Goal-switch-compatible event/score observations and interface migration."""
import json

import numpy as np
import pytest

from decision_making.hardware.observations import encode_goal_features
from decision_making.rl.air_hockey_env import AirHockeyEnv
from decision_making.rl.return_2d_env import Return2DEnv
from decision_making.rl.train_ppo import DEFAULT_CONFIG, load_config, make_env, create_run_directory


@pytest.mark.parametrize('scored,y,vy', [(True, 1.385, 1.), (False, -.027, -1.)])
def test_return_terminal_goal_and_reset(scored, y, vy):
    env = Return2DEnv(frame_skip=1)
    try:
        obs, _ = env.reset(seed=3)
        np.testing.assert_array_equal(obs[-4:], [0, 0, 0, 0])
        env._spawn_puck((.3282, y), (0., vy))
        obs, reward, done, truncated, info = env.step([0., 0.])
        expected = [int(scored), int(not scored)]
        np.testing.assert_array_equal(obs[-4:], expected * 2)
        assert obs.dtype == np.float32 and env.observation_space.contains(obs)
        assert done and not truncated and reward == (1 if scored else -1)
        np.testing.assert_array_equal(env._observation(), obs)
        obs, _ = env.reset(seed=3)
        np.testing.assert_array_equal(obs[-4:], [0, 0, 0, 0])
        obs, _, _, _, _ = env.step([0., 0.])
        np.testing.assert_array_equal(obs[-4:], [0, 0, 0, 0])
    finally:
        env.close()


def test_match_goal_events_survive_serve_clear_and_accumulate():
    env = AirHockeyEnv(frame_skip=1)
    try:
        obs, _ = env.reset()
        assert obs.shape == (12,)
        np.testing.assert_array_equal(obs[-4:], [0, 0, 0, 0])
        for goal_y, expected in [(1.4, [1, 0, 1, 0]),
                                  (-.04, [0, 1, 1, 1]),
                                  (1.4, [1, 0, 2, 1])]:
            # Place a whole puck beyond the goal line; keep match counters intact.
            env.physics.reset(puck_position=(.3282, goal_y), puck_velocity=(0., 0.))
            obs, reward, done, truncated, info = env.step([0., 0., 0., 0.])
            np.testing.assert_array_equal(obs[-4:], expected)
            assert env.observation_space.contains(obs)
            assert not done and not truncated
            assert info['score'] == dict(robot=expected[2], opponent=expected[3])
            assert reward > 0 if expected[0] else reward < 0
            assert obs[1] == pytest.approx(env.serve_positions[info['server']][1])
            np.testing.assert_array_equal(env._observation(), obs)
            obs, _, _, _, info = env.step([0., 0., 0., 0.])
            np.testing.assert_array_equal(obs[-4:], [0, 0, *expected[2:]])
            assert info['goal'] is None
        obs, _ = env.reset()
        np.testing.assert_array_equal(obs[-4:], [0, 0, 0, 0])
    finally:
        env.close()


def test_goal_encoder_is_independent_of_simulator():
    actual = encode_goal_features(True, False, 5, 2)
    np.testing.assert_array_equal(actual, [1, 0, 5, 2])
    assert actual.dtype == np.float32


@pytest.mark.parametrize('values', [(1, 1, 1, 1), (2, 0, 2, 0), (0, 0, -1, 0),
                                    (0, 0, .5, 0), (1, 0, 0, 0), (0, 0, np.nan, 0)])
def test_invalid_goal_features(values):
    with pytest.raises(ValueError, match='Invalid goal'):
        encode_goal_features(*values)


@pytest.mark.parametrize('version', [1, 2, 3])
def test_old_return_contract_requires_retraining(version):
    config = load_config(DEFAULT_CONFIG.with_name('return_2d.json'))
    config['interface_version'] = version
    with pytest.raises(ValueError, match='interface_version must be 4.*Retrain legacy'):
        make_env(config)


def test_return_metadata_declares_goal_contract(tmp_path):
    config = load_config(DEFAULT_CONFIG.with_name('return_2d.json'))
    run = create_run_directory(config, output_root=tmp_path)
    meta = json.loads((run/'metadata.json').read_text())
    assert meta['interface_version'] == 4 and meta['observation_size'] == 12

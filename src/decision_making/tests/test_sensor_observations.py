# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Regression checks for deployable inputs and simulator-information leakage."""
import numpy as np
import pytest

from decision_making.hardware.observations import PositionHistory
from decision_making.rl.interception_env import InterceptionEnv
from decision_making.rl.interception_2d_env import Interception2DEnv
from decision_making.rl.return_2d_env import Return2DEnv
from decision_making.rl.air_hockey_env import AirHockeyEnv
from decision_making.rl.train_ppo import DEFAULT_CONFIG, load_config, make_env, create_run_directory


@pytest.mark.parametrize('cls', [InterceptionEnv, Interception2DEnv, Return2DEnv, AirHockeyEnv])
def test_hidden_state_cannot_change_policy_input(cls):
    env = cls()
    try:
        observation, _ = env.reset(seed=4)
        # Servo lag, true velocity, shot clocks, and contact history are not sensors.
        env.physics._set_joint('mallet_x', .1)
        env.physics._set_velocity('mallet_x', 12.)
        env.physics._set_velocity('puck_x', 8.)
        env.next_shot_at, env.shot_started = 900., -800.
        env.mode, env.contacted, env.returned = 'recover', True, True
        if cls is AirHockeyEnv:
            env.physics._set_joint('opponent_x', .2)
            env.physics._set_velocity('opponent_x', 7.)
        np.testing.assert_array_equal(env._observation(), observation)
        assert observation.shape == ((12,) if cls in (Return2DEnv, AirHockeyEnv) else (8,))
        assert not observation[2:4].any()  # No future sample at reset.
    finally:
        env.close()


def test_velocity_uses_only_sampled_positions_and_reset_clears_history():
    history = PositionHistory()
    np.testing.assert_array_equal(history.observe(0., [.1, .2]), [.1, .2, 0., 0.])
    expected = history.observe(.02, [.11, .18])
    np.testing.assert_allclose(expected, [.11, .18, .5, -1.])
    np.testing.assert_array_equal(history.observe(.02, [.11, .18]), expected)
    np.testing.assert_array_equal(history.observe(0., [.3, .4]), [.3, .4, 0., 0.])


@pytest.mark.parametrize('version', [1, 2])
def test_legacy_input_contract_rejected(version):
    config = load_config(DEFAULT_CONFIG)
    config['interface_version'] = version
    with pytest.raises(ValueError, match='Retrain legacy'):
        make_env(config)


def test_run_metadata_and_snapshot_include_sensor_contract(tmp_path):
    import json
    config = load_config(DEFAULT_CONFIG.with_name('interception_2d.json'))
    run = create_run_directory(config, output_root=tmp_path)
    assert json.loads((run/'metadata.json').read_text())['observation_size'] == 8
    assert (run/'source/decision_making/hardware/observations.py').is_file()

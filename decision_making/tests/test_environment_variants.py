"""Isolation, control, contact and contract checks across the three stages."""
from pathlib import Path
import sys

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
pytest.importorskip('gymnasium')
from gymnasium.utils.env_checker import check_env
from decision_making.physics.air_hockey_physics import AirHockeyPhysics
from decision_making.rl.interception_env import Interception1DEnv
from decision_making.rl.interception_2d_env import Interception2DEnv
from decision_making.rl.air_hockey_env import TwoMalletAirHockeyEnv


@pytest.mark.parametrize('cls,nq,nu,actions,observations', [
    (Interception1DEnv, 4, 2, 1, 13),
    (Interception2DEnv, 4, 2, 2, 17),
    (TwoMalletAirHockeyEnv, 6, 4, 4, 20),
])
def test_variants(cls, nq, nu, actions, observations):
    env = cls()
    assert (env.physics.model.nq, env.physics.model.nu) == (nq, nu)
    assert env.action_space.shape == (actions,)
    assert env.observation_space.shape == (observations,)
    check_env(env, skip_render_check=True)
    env.reset(seed=2)
    with pytest.raises(ValueError):
        env.step([float('nan')]*actions)
    env.close()


def test_single_mallet_model_has_no_invisible_opponent():
    p = AirHockeyPhysics()
    assert mujoco.mj_name2id(p.model, mujoco.mjtObj.mjOBJ_GEOM, 'opponent_geom') == -1
    with pytest.raises(ValueError):
        p.step(opponent_target=(.3, 1.))


def test_opponent_commands_and_collision():
    p = AirHockeyPhysics(two_mallets=True)
    p.reset(puck_position=(.3282, 1.04), puck_velocity=(0, 1),
            opponent_position=(.3282, 1.158))
    assert np.allclose(p.data.ctrl[2:], [.3282, 1.158])
    contact = False
    for _ in range(100):
        p.step()
        pair = {p.model.geom('puck_geom').id, p.model.geom('opponent_geom').id}
        contact |= any({c.geom1, c.geom2} == pair for c in p.data.contact)
    assert contact
    assert p.get_state()['puck_vy'] < 0
    p.step(n_steps=100, opponent_target=(.45, 1.0))
    assert p.get_state()['opponent_x'] > .3282


def test_two_mallet_action_endpoints_and_zero_sum_rewards():
    env = TwoMalletAirHockeyEnv()
    env.reset()
    _, reward, _, _, info = env.step([-1, -1, 1, 1])
    assert np.allclose(env.motion.target, env.bounds[:, 0])
    assert np.allclose(env.physics.data.ctrl[:2], env.motion.state()[0])
    assert not np.allclose(env.physics.data.ctrl[:2], env.motion.target)
    assert np.allclose(env.physics.data.ctrl[2:], [.6197, 1.3213])
    assert info['rewards'] == {'robot': reward, 'opponent': -reward}
    # Both parks are behind their respective serve and are non-overlapping.
    env.reset(options={'server': 'opponent'})
    s = env.physics.get_state()
    assert s['opponent_y']-s['puck_y'] > .0275+.0367


def test_2d_can_intercept_ahead_of_original_defensive_line():
    env = Interception2DEnv()
    env.reset(options={'puck_position': (.3282, .6), 'puck_velocity': (0., -.35)})
    target_y = .4
    action_y = 2*(target_y-env.bounds[1, 0])/np.diff(env.bounds[1])[0]-1
    for _ in range(150):
        _, reward, done, truncated, info = env.step([0., action_y])
        if done or truncated:
            break
    assert done and reward == 1 and info['is_success']
    assert info['state']['mallet_y'] > .3


def test_2d_miss_does_not_follow_current_mallet_y():
    env = Interception2DEnv()
    env.reset()
    env.physics.reset(puck_position=(.3282, .2), puck_velocity=(0, -.5),
                      mallet_position=(.5, .5))
    _, _, done, _, _ = env.step([.5, .5])
    assert not done
    for _ in range(100):
        _, reward, done, truncated, info = env.step([.5, .5])
        if done or truncated:
            break
    assert done and reward == -1 and info['outcome'] == 'miss'


def test_archived_xml_loads_as_original_single_mallet():
    path = Path(__file__).resolve().parents[1]/'old/air_hockey_single_mallet_before_two_player_2026-11-11.xml'
    model = mujoco.MjModel.from_xml_path(str(path))
    assert (model.nq, model.nu) == (4, 2)

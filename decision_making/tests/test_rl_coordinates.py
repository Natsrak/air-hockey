"""Coordinate integration checks for the optional Gymnasium environment."""
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip('gymnasium')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rl.air_hockey_env import AirHockeyEnv, AirHockeyPhysics


def test_actions_span_robot_half():
    env = AirHockeyEnv()
    observation, _ = env.reset(seed=1)
    assert 0 < observation[0] < env.physics.WIDTH
    assert 0 < observation[1] < env.physics.LENGTH
    for action, expected in [([-1, -1], [0.0367, 0.0367]),
                             ([1, 1], [0.6197, 0.6423])]:
        env.step(action)
        assert np.allclose(env.physics.data.ctrl, expected)


@pytest.mark.parametrize('position,goal', [
    ((0.3282, -0.04), 'robot'),
    ((0.3282, 1.398), 'opponent'),
    ((0.1, -0.04), None),
    ((0.3282, 0.679), None),
])
def test_goals_use_corner_frame(position, goal):
    physics = AirHockeyPhysics()
    physics.reset(puck_position=position)
    assert physics.check_goal() == goal


def test_reward_points_toward_opponent():
    env = AirHockeyEnv()
    env.reset(options={'puck_position': (0.3282, 0.8), 'puck_velocity': (0, 0.5)})
    _, reward, terminated, _, _ = env.step([0, 0])
    assert reward > 0
    assert not terminated

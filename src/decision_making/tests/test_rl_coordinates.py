# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Coordinate integration checks for the optional Gymnasium environment."""
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip('gymnasium')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from decision_making.rl.air_hockey_env import AirHockeyEnv, AirHockeyPhysics


def test_actions_span_robot_half():
    env = AirHockeyEnv()
    observation, _ = env.reset(seed=1)
    assert 0 < observation[0] < env.width
    assert 0 < observation[1] < env.length
    for action, expected in [([-1, -1], [0.059864, 0.0367]),
                             ([1, 1], [0.603076, 0.6423])]:
        env.step(action + [0, 0])
        assert np.allclose(env.motion.target, expected)
        assert np.allclose(env.physics.data.ctrl[:2], env.motion.state()[0])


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
    _, reward, terminated, _, _ = env.step([0, 0, 0, 0])
    assert reward > 0
    assert not terminated


@pytest.mark.parametrize('server,y', [('robot', .207645), ('opponent', 1.358-.207645)])
def test_fixed_stationary_serves(server, y):
    env = AirHockeyEnv()
    obs, info = env.reset(options={'server': server})
    assert np.allclose(obs[:4], [.3282, y, 0, 0])
    assert info['server'] == server
    assert info['opponent_present']
    # No initial puck/mallet overlap.
    assert np.linalg.norm(obs[:2]-obs[4:6]) > .0275+.0367


@pytest.mark.parametrize('goal_y,conceder,scorer,serve_y,reward_sign', [
    (-.04, 'robot', 'opponent', .207645, -1),
    (1.398, 'opponent', 'robot', 1.358-.207645, 1),
])
def test_goal_respawns_conceder_and_retains_score(goal_y, conceder, scorer, serve_y, reward_sign):
    env = AirHockeyEnv()
    env.reset(options={'puck_position': (.3282, goal_y)})
    obs, reward, terminated, truncated, info = env.step([0, 0, 0, 0])
    assert not terminated and not truncated
    assert info['goal'] == conceder and info['scorer'] == scorer
    assert info['server'] == conceder and info['score'][scorer] == 1
    assert info['goal_state']['puck_y'] == pytest.approx(goal_y)
    assert np.allclose(obs[:4], [.3282, serve_y, 0, 0])
    assert reward == pytest.approx(10*reward_sign)  # No teleport reward.
    _, _, _, _, next_info = env.step([0, 0, 0, 0])
    assert next_info['score'][scorer] == 1 and next_info['goal'] is None
    env.reset()
    assert env.score == {'robot': 0, 'opponent': 0}


def test_whole_puck_must_cross_goal_line():
    physics = AirHockeyPhysics()
    physics.reset(puck_position=(.3282, -.01))
    assert physics.check_goal() is None
    physics.reset(puck_position=(.3282, 1.368))
    assert physics.check_goal() is None


def test_custom_serve_and_match_timeout():
    env = AirHockeyEnv(max_episode_steps=1, serve_offset=.25, serve_x=.30)
    obs, _ = env.reset()
    assert np.allclose(obs[:2], [.3, .25])
    _, _, terminated, truncated, _ = env.step([0, 0, 0, 0])
    assert truncated and not terminated
    with pytest.raises(RuntimeError):
        env.step([0, 0, 0, 0])


def test_game_gym_contract():
    from gymnasium.utils.env_checker import check_env
    check_env(AirHockeyEnv(), skip_render_check=True)

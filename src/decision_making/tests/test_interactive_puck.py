# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Pointer gestures and continuous policy inference without a window."""

import numpy as np
import pytest

from decision_making.physics.air_hockey_physics import AirHockeyPhysics
from decision_making.rl.ppo_agent import PPOAgent
from decision_making.rl.train_ppo import DEFAULT_CONFIG, load_config, make_env
from decision_making.visualization.interactive_puck import LiveTable, PuckDrag, TableView


def puck_velocity(physics):
    state = physics.get_state()
    return np.array([state['puck_vx'], state['puck_vy']])


@pytest.mark.parametrize('velocity', [(0., -.4), (1.2, -2.4), (-.9, .6)])
def test_grab_preserves_offset_and_release_uses_motion(velocity):
    physics = AirHockeyPhysics()
    puck = PuckDrag(physics)
    center = puck.position
    pointer = center + [.01, .01]
    physics.reset(puck_position=center, puck_velocity=(.85, 0.))
    puck.press(center + [.05, 0.], 0.)
    assert not puck.held
    np.testing.assert_allclose(puck_velocity(physics), [.85, 0.])

    puck.press(pointer, 1.)
    np.testing.assert_allclose(puck.position, center)
    np.testing.assert_allclose(puck_velocity(physics), [0., 0.])
    for elapsed in (.02, .04, .06):
        puck.move(pointer + np.array(velocity) * elapsed, 1. + elapsed)
    puck.release(pointer + np.array(velocity) * .08, 1.08)
    assert not puck.held
    np.testing.assert_allclose(puck.position, center + np.array(velocity) * .08)
    np.testing.assert_allclose(puck_velocity(physics), velocity, atol=1e-10)
    physics.step()
    np.testing.assert_allclose(puck.position, center + np.array(velocity) * .082, atol=1e-5)


def test_pause_before_release_sets_puck_down():
    physics = AirHockeyPhysics()
    puck = PuckDrag(physics)
    center = puck.position
    destination = center + [.1, .2]
    puck.press(center, 0.)
    puck.move(destination, .04)
    puck.sample_if_held(.06)
    puck.release(destination, .15)
    np.testing.assert_allclose(puck.position, destination)
    np.testing.assert_allclose(puck_velocity(physics), [0., 0.])


def test_drag_stops_at_rail_and_cannot_skip_through_mallet():
    physics = AirHockeyPhysics()
    physics.reset(puck_position=(.3282, .35), mallet_position=(.3282, .20))
    puck = PuckDrag(physics)
    puck.press(puck.position, 0.)
    puck.move(np.array([.3282, .1]), .04)
    separation = puck.radius + physics.model.geom('mallet_geom').size[0]
    assert puck.position[1] == pytest.approx(.2 + separation, abs=.0002)
    puck.move(np.array([-.1, .35]), .08)
    assert puck.position[0] == pytest.approx(puck.radius, abs=.0002)
    puck.move(np.array([.19, .4]), .12)
    np.testing.assert_allclose(puck.position, [.19, .4])
    puck.cancel()


def test_drag_stops_on_goal_line_so_a_throw_from_there_scores():
    # AI attribution: written with Claude Code (Dec 2026). See ATTRIBUTION.md.
    physics = AirHockeyPhysics()
    table = physics.model.geom('table')
    far_line = table.pos[1] + table.size[1]
    x = float(np.mean(physics.goal_puck_center_bounds('rail_end_pos')))
    physics.reset(puck_position=(x, 1.2))
    puck = PuckDrag(physics)
    puck.press(puck.position, 0.)
    for step, y in enumerate((1.3, 1.4, 1.45), start=1):
        puck.move(np.array([x, y]), .02 * step)
    assert puck.position[1] == pytest.approx(far_line)
    assert physics.check_goal() is None
    puck.release(np.array([x, 1.45]), .08)
    assert puck_velocity(physics)[1] > 0.
    goals = []
    for _ in range(100):
        physics.step()
        goals.append(physics.check_goal())
    assert goals[0] is None and 'opponent' in goals


def test_goal_is_counted_once_and_new_puck_can_be_grabbed():
    config = load_config(DEFAULT_CONFIG)
    env = make_env(config)

    class Agent:
        def predict(self, observation):
            return np.zeros(env.action_space.shape)

    try:
        live = LiveTable(Agent(), env, seed=4)
        center = live.puck.position
        goal_line = float(2 * env.physics.model.geom('table').pos[1])
        env._spawn_puck((center[0], goal_line - .05), (0., 2.))
        for _ in range(60):
            live.step()
        assert live.score == {'robot': 1, 'opponent': 0}
        assert .12 + live.puck.radius <= live.puck.position[1] <= goal_line - .12 - live.puck.radius
        np.testing.assert_allclose(puck_velocity(live.physics), [0., 0.])
        live.puck.press(live.puck.position, 0.)
        live.puck.move(center, .2)
        live.puck.release(center, .3)
        for _ in range(20):
            live.step()
        np.testing.assert_allclose(live.puck.position, center)
        assert live.score == {'robot': 1, 'opponent': 0}
        assert env.physics.data.time == pytest.approx(80 * env.dt)
        live.puck.press(center, .4)
        runout = center + [0., goal_line / 2 + .05]
        live.puck.move(runout, .6)
        live.puck.release(runout, .7)
        live.step()
        # Carrying the puck stops it on the goal line (edited with Claude Code, Dec 2026).
        assert live.puck.position[1] == pytest.approx(goal_line)
        assert env.physics.check_goal() is None
        assert live.score == {'robot': 1, 'opponent': 0}
    finally:
        env.close()


@pytest.mark.parametrize('config_path', sorted(DEFAULT_CONFIG.parent.glob('*.json')),
                         ids=lambda path: path.stem)
def test_all_policy_families_keep_running_with_a_held_puck(config_path, monkeypatch):
    config = load_config(config_path)
    env = make_env(config)
    agent = PPOAgent(env.observation_space.shape[0], env.action_space.shape[0], config)
    observations = []
    original_predict = agent.predict

    def predict(observation):
        assert observation.shape == env.observation_space.shape
        assert np.isfinite(observation).all()
        observations.append(observation.copy())
        return original_predict(observation)

    def unexpected(*_args, **_kwargs):
        pytest.fail('Interactive control called the episode scheduler')

    monkeypatch.setattr(agent, 'predict', predict)
    monkeypatch.setattr(env, 'reset', unexpected)
    monkeypatch.setattr(env, 'step', unexpected)
    try:
        live = LiveTable(agent, env, seed=5)
        env.episode_seconds = 2 * env.frame_skip * env.dt
        center = live.puck.position
        live.puck.press(center, 0.)
        live.puck.move(center + [.12, -.07], .04)
        for _ in range(4 * env.frame_skip):
            live.step()
        assert len(observations) == 4
        assert env.physics.data.time > env.episode_seconds
        assert live.puck.held
        assert live.puck.position[0] == pytest.approx(center[0] + .12)
        assert not agent.buffer
    finally:
        env.close()


def test_view_conversion_handles_resize_and_retina():
    physics = AirHockeyPhysics()
    puck = PuckDrag(physics)
    view = TableView(physics.model, puck)
    for logical_size in [(760, 900), (320, 900), (1000, 480)]:
        size = np.array(logical_size)
        view.fit(size * 2)
        np.testing.assert_allclose(view.pointer(size / 2, size), puck.position)
        near_goal = np.array([puck.position[0], puck.limits[1, 1]])
        pixel = (near_goal - puck.position) / view.extent * [.5, -.5] * size + size / 2
        assert np.all((0 < pixel) & (pixel < size))
        np.testing.assert_allclose(view.pointer(pixel, size), near_goal)

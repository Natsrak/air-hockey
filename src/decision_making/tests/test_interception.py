# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Behavioral tests for the fixed-line task and motion approximation."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
pytest.importorskip('gymnasium')
from gymnasium.utils.env_checker import check_env
from decision_making.physics.gantry_motion import CubicGantry1D
from decision_making.rl.interception_env import InterceptionEnv, analytical_action


def test_motion_limits_and_continuous_preemption():
    m = CubicGantry1D()
    assert m.command(.58)
    for _ in range(50):
        m.advance(.002)
    before = m.state()
    assert m.command(.10)
    assert np.allclose(before, m.state())
    c, duration = m.coefficients, m.duration
    for t in np.linspace(0, duration, 1001):
        x = c[0]+t*(c[1]+t*(c[2]+t*c[3]))
        v = c[1]+t*(2*c[2]+3*t*c[3])
        a = 2*c[2]+6*t*c[3]
        assert m.limits.x_min-1e-9 <= x <= m.limits.x_max+1e-9
        assert abs(v) <= m.limits.max_speed+1e-9
        assert abs(a) <= m.limits.max_acceleration+1e-9
    m.advance(duration)
    assert np.allclose(m.state(), [.10, 0])


def test_invalid_command_preserves_motion_and_reset_clears_it():
    m = CubicGantry1D()
    m.command(.55)
    m.advance(.1)
    snapshot = (m.state(), m.target, m.remaining)
    assert not m.command(100)
    assert snapshot == (m.state(), m.target, m.remaining)
    m.reset(.3)
    assert m.remaining == 0 and m.state() == (.3, 0.)


def test_gym_contract():
    env = InterceptionEnv()
    check_env(env, skip_render_check=True)
    with pytest.raises(ValueError):
        env.step([float('nan')])
    with pytest.raises(ValueError):
        env.reset(options={'puck_velocity': (0, 1)})


@pytest.mark.parametrize('puck_x,outcome', [(.33147, 'contact'), (.12, 'miss')])
def test_contact_and_miss(puck_x, outcome):
    env = InterceptionEnv()
    env.reset(options={'puck_position': (puck_x, .4), 'puck_velocity': (0., -.5)})
    for _ in range(150):
        _, reward, terminated, truncated, info = env.step([0.])
        if terminated or truncated:
            break
    assert terminated and not truncated
    assert info['outcome'] == outcome
    assert reward == (1 if outcome == 'contact' else -1)
    with pytest.raises(RuntimeError):
        env.step([0.])


def test_timeout_and_seed_reproducibility():
    a, b = InterceptionEnv(episode_seconds=.04), InterceptionEnv(episode_seconds=.04)
    assert np.array_equal(a.reset(seed=4)[0], b.reset(seed=4)[0])
    for _ in range(2):
        left, right = a.step([.3]), b.step([.3])
        assert np.array_equal(left[0], right[0])
    assert not left[2] and left[3] and left[4]['outcome'] == 'timeout'


def test_analytical_baseline_easy_curriculum():
    env = InterceptionEnv()
    for seed in range(10):
        observation, _ = env.reset(seed=seed)
        for _ in range(150):
            observation, _, terminated, truncated, info = env.step(analytical_action(observation, env))
            if terminated or truncated:
                break
        assert info['is_success']


def test_physics_observation_is_post_integration():
    env = InterceptionEnv()
    env.reset(seed=0)
    env.step([1.])
    s = env.physics.get_state()
    for name in ('puck_x', 'puck_y', 'mallet_x', 'mallet_y'):
        assert s[name] == pytest.approx(env.physics.data.qpos[env.physics._qpos[name]])

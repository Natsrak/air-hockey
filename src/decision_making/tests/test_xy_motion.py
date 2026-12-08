# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Coupled motor limits, preemption, and firmware parity for robot XY motion."""
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from decision_making.physics.gantry_motion import CubicGantry2D
from decision_making.rl.interception_2d_env import Interception2DEnv
from decision_making.rl.return_2d_env import Return2DEnv
from decision_making.rl.air_hockey_env import AirHockeyEnv


def test_motor_limits_through_repeated_preemption():
    motion = CubicGantry2D([[.06, .60], [.04, .64]])
    rng = np.random.default_rng(82)
    for _ in range(60):
        before = motion.state()
        target = rng.uniform(motion.bounds[:, 0], motion.bounds[:, 1])
        motion.command(target)
        np.testing.assert_allclose(motion.state(), before, atol=1e-12)
        c = motion.coefficients
        times = np.linspace(0, motion.duration, 101)
        velocity = c[1]+times[:, None]*(2*c[2]+3*times[:, None]*c[3])
        acceleration = 2*c[2]+6*times[:, None]*c[3]
        for values, limit in ((velocity, 1.5), (acceleration, 11.)):
            motors = values @ np.array([[1, 1], [1, -1]])
            assert np.max(np.abs(motors)) <= limit+1e-10
        assert np.max(np.abs(acceleration), axis=0)[0] <= 11.+1e-10
        assert np.max(np.abs(acceleration), axis=0)[1] <= 7.+1e-10
        motion.advance(.02)


def test_rejected_and_unchanged_commands_preserve_active_move():
    motion = CubicGantry2D([[0, 1], [0, 1]])
    assert motion.command([.8, .9])
    motion.advance(.03)
    before = (motion.coefficients.copy(), motion.elapsed, motion.duration)
    assert motion.command([.8, .9])
    assert not motion.command([.8, 2])
    np.testing.assert_array_equal(motion.coefficients, before[0])
    assert (motion.elapsed, motion.duration) == before[1:]
    motion.advance(10.)
    np.testing.assert_allclose(motion.state(), [[.8, .9], [0, 0]])


@pytest.mark.parametrize('cls', [Interception2DEnv, Return2DEnv, AirHockeyEnv])
def test_every_xy_robot_uses_planned_reference_and_resets(cls):
    env = cls()
    try:
        obs, _ = env.reset(seed=4)
        planner = env.motion if cls is AirHockeyEnv else env.xy_motion
        start, _ = planner.state()
        action = np.ones(env.action_space.shape)
        env.step(action)
        assert planner.remaining > 0
        np.testing.assert_allclose(env.physics.data.ctrl[:2], planner.state()[0])
        assert np.linalg.norm(planner.state()[0]-start) < .01
        env.reset(seed=4)
        assert planner.remaining == 0
        np.testing.assert_allclose(planner.state()[1], [0, 0])
        if cls is AirHockeyEnv:
            env.step(action)
            env._serve('opponent')
            np.testing.assert_allclose(planner.state()[0], env.park)
            assert planner.remaining == 0
    finally:
        env.close()


def test_xy_legacy_config_rejected():
    from decision_making.rl.train_ppo import DEFAULT_CONFIG, load_config, make_env
    config = load_config(DEFAULT_CONFIG.with_name('interception_2d.json'))
    config['interface_version'] = 1
    with pytest.raises(ValueError, match='Retrain legacy'):
        make_env(config)


def test_zero_speed_moves_agree_with_pico_cpp(tmp_path):
    compiler = shutil.which('c++')
    if compiler is None:
        pytest.skip('C++ compiler unavailable')
    gantry = Path(__file__).resolve().parents[2] / 'refactor' / 'refactor-movement' / 'gantry'
    source = tmp_path / 'parity.cpp'
    source.write_text('''#include "trajectory.h"
#include <cstdio>
int main() {
    Limits lim = {1500, 11000, 60, 600, 40, 640, 11000, 7000};
    Vec2 p = {330, 340}, v = {0, 0};
    Vec2 goals[] = {{550, 550}, {120, 480}, {500, 120}, {330, 340}};
    Trajectory tr;
    for (auto goal : goals) {
        auto result = planMove(p, v, goal, {0, 0}, 0, lim, &tr);
        if (result != PLAN_OK) return 1;
        tr.eval(.02, &p, &v);
        std::printf("%.9g %.9g %.9g %.9g %.9g\\n", tr.endS,
                    p.x/1000, p.y/1000, v.x/1000, v.y/1000);
    }
}''')
    binary = tmp_path / 'parity'
    subprocess.run([compiler, '-std=c++17', '-I', str(gantry), str(source),
                    str(gantry/'trajectory.cpp'), '-o', str(binary)], check=True,
                   capture_output=True)
    expected = np.array([[float(v) for v in line.split()] for line in
                         subprocess.check_output([str(binary)], text=True).splitlines()])
    motion = CubicGantry2D([[.06, .60], [.04, .64]])
    actual = []
    for goal in ([.55, .55], [.12, .48], [.50, .12], [.33, .34]):
        assert motion.command(goal)
        p, v = motion.advance(.02)
        actual.append([motion.duration, *p, *v])
    # Python uses strict limits; Pico permits 0.1% speed/acceleration float slop.
    np.testing.assert_allclose(actual, expected, atol=3e-4, rtol=.003)


def test_axis_and_diagonal_acceleration_affect_duration():
    durations = []
    for target in ([.55, .5], [.5, .55], [.55, .55]):
        motion = CubicGantry2D([[0, 1], [0, 1]])
        assert motion.command(target)
        durations.append(motion.duration)
    assert durations[0] < durations[1] < durations[2]


def test_legacy_checkpoint_keeps_motor_only_limits():
    from decision_making.rl.train_ppo import load_config, DEFAULT_CONFIG, _resolve_config
    config = load_config(DEFAULT_CONFIG)
    limits = config['environment_kwargs']['limits']
    assert (limits['max_acceleration'], limits['max_acceleration_x'], limits['max_acceleration_y']) == (11, 11, 7)
    limits.pop('max_acceleration_x')
    limits.pop('max_acceleration_y')
    limits['max_acceleration'] = 13.
    restored = _resolve_config(config, checkpoint=True)['environment_kwargs']['limits']
    assert restored['max_acceleration_x'] == restored['max_acceleration_y'] == 13.
    legacy = CubicGantry2D([[0, 1], [0, 1]], **{k: v for k, v in restored.items() if not k.startswith('x_')})
    assert legacy.command([.5, .55])
    assert max(abs(2*legacy.coefficients[2, 1]), abs(2*legacy.coefficients[2, 1]+6*legacy.duration*legacy.coefficients[3, 1])) > 7.


@pytest.mark.parametrize('field', ['max_acceleration_x', 'max_acceleration_y'])
@pytest.mark.parametrize('value', [0, -1, float('nan'), float('inf')])
def test_axis_limits_require_positive_finite_values(field, value):
    from decision_making.physics.gantry_motion import MotionLimits
    with pytest.raises(ValueError):
        MotionLimits(**{field: value})


@pytest.mark.parametrize('kind',['interception','return','match'])
@pytest.mark.parametrize('mode',['xy','xy_velocity'])
def test_canonical_tuned_limits_in_new_environments_and_configs(kind,mode):
    from pathlib import Path
    from decision_making.rl.train_ppo import load_config,make_env
    from decision_making.physics.gantry_motion import MotionLimits
    from decision_making.rl.interception_2d_env import Interception2DEnv
    from decision_making.rl.return_2d_env import Return2DEnv
    from decision_making.rl.match_2d_env import Match2DEnv
    config=load_config(Path('decision_making/rl/configs')/(kind+'_2d.json'))
    config['environment_kwargs']['action_mode']=mode
    config['interface_version']=5 if mode=='xy_velocity' else 3 if kind=='interception' else 4
    expected=(1.5,11.,11.,7.)
    default=MotionLimits()
    assert (default.max_speed,default.max_acceleration,default.max_acceleration_x,default.max_acceleration_y)==expected
    for env in (make_env(config),{'interception':Interception2DEnv,'return':Return2DEnv,'match':Match2DEnv}[kind](action_mode=mode)):
        try:
            limits=env.limits
            assert (limits.max_speed,limits.max_acceleration,limits.max_acceleration_x,limits.max_acceleration_y)==expected
        finally:env.close()


def test_fresh_velocity_generator_inherits_canonical_motion_limits(tmp_path):
    from decision_making.cluster.velocity_curriculum import generate
    from decision_making.cluster.experiments import read
    output=generate(tmp_path/'velocity')
    for kind in ('interception','return','match'):
        limits=read(output/(kind+'.json'))['environment_kwargs']['limits']
        assert [limits[k] for k in ('max_speed','max_acceleration','max_acceleration_x','max_acceleration_y')]==[1.5,11.,11.,7.]

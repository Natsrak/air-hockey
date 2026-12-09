# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Bank coverage, reproducibility and recovery/preemption regression tests."""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from decision_making.rl.interception_env import InterceptionEnv
from decision_making.rl.interception_2d_env import Interception2DEnv
from decision_making.rl.shot_sampler import ShotSampler


@pytest.mark.parametrize('kind', ['direct', 'left_bank', 'right_bank', 'multi_bank', 'corner'])
def test_verified_shot_categories(kind):
    env = InterceptionEnv(shot_mixture={kind: 1}, shot_speed_range=(.6, 2.),
                          episode_seconds=6., defense_y=.06 if kind == 'corner' else .207645)
    try:
        a, info = env.reset(seed=42)
        assert info['shot']['shot_type'] == kind
        state = info['state']
        result = env.shot_sampler.trace((state['puck_x'], state['puck_y']),
                                       (state['puck_vx'], state['puck_vy']),
                                       defense_y=env.defense_y, seconds=6.)
        assert result == info['shot']
        assert env.limits.x_min <= result['crossing_x'] <= env.limits.x_max
        b, again = env.reset(seed=42)
        np.testing.assert_array_equal(a, b)
        assert again['shot'] == info['shot']
    finally:
        env.close()


@pytest.mark.parametrize('cls,size', [(InterceptionEnv, 8), (Interception2DEnv, 8)])
def test_continuous_contract(cls, size):
    env = cls(continuous=True, episode_seconds=2., randomize_mallet=True,
              initial_recovery_seconds=(.1, .3))
    try:
        check_env(env, skip_render_check=True)
        obs, _ = env.reset(seed=3)
        assert obs.shape == (size,)
        assert abs(env.physics.get_state()['mallet_vx']) > .001
        assert env.motion.remaining > 0
    finally:
        env.close()


@pytest.mark.parametrize('cls', [InterceptionEnv, Interception2DEnv])
def test_recovery_preserves_state_and_new_shot_preempts(cls):
    env = cls(continuous=True, recovery_delay=(.08, .08), episode_seconds=1.5,
              frame_skip=1)
    try:
        x = .12
        env.reset(seed=1, options={'mallet_x': x, 'puck_position': (x, .3),
                                   'puck_velocity': (0., -.5)})
        action = [2*(x-env.limits.x_min)/(env.limits.x_max-env.limits.x_min)-1]
        if cls is Interception2DEnv:
            action.append(2*(env.defense_y-env.bounds[1, 0])/np.diff(env.bounds[1])[0]-1)
        total_reward = 0
        for _ in range(300):
            _, reward, done, truncated, info = env.step(action)
            total_reward += reward
            if info['controller_mode'] == 'recover':
                break
        assert info['controller_mode'] == 'recover'
        assert not done and not truncated and total_reward == 1
        assert info['shot_counts']['contact'] == 1
        assert env.motion.target == pytest.approx(env._center()[0])
        while env.mode == 'recover':
            before = env.physics.get_state()
            _, reward, done, truncated, info = env.step(action)
            assert reward == 0  # Contact cannot score again during recovery.
            after = info['state']
            assert after['time'] == pytest.approx(before['time']+env.dt)
            assert abs(after['mallet_x']-before['mallet_x']) < .01
        assert env.motion.remaining > 0  # A shot can interrupt before centering.
        assert abs(after['mallet_vx']) > .001
        reference = env.motion.state()
        physical = env.physics.get_state()
        target = env._center().copy()
        target[0] = .5
        assert env._command(target)
        np.testing.assert_allclose(env.motion.state(), reference, atol=1e-12)
        assert env.physics.get_state() == physical
        assert env.motion.target == .5
    finally:
        env.close()


def test_miss_and_timeout_recover_and_horizon_ends_episode():
    env = InterceptionEnv(continuous=True, shot_seconds=.05, episode_seconds=.2,
                          recovery_delay=(.03, .03))
    try:
        env.reset(seed=2)
        while True:
            _, _, done, truncated, info = env.step([0.])
            assert not done
            if truncated:
                break
        assert info['shot_counts']['timeout'] >= 2
        assert env.physics.data.time == pytest.approx(.2)
        with pytest.raises(RuntimeError):
            env.step([0.])
        env.reset(options={'puck_position': (.12, .3), 'puck_velocity': (0., -5.)})
        for _ in range(10):
            _, reward, _, _, info = env.step([0.])
            if info['shot_counts']['miss']:
                break
        assert reward == -1 and info['controller_mode'] == 'recover'
    finally:
        env.close()


@pytest.mark.parametrize('kwargs', [dict(mixture={}), dict(mixture={'oops': 1}),
                                    dict(mixture={'direct': -1}),
                                    dict(speed_range=(1, .5))])
def test_invalid_sampler_config(kwargs):
    with pytest.raises(ValueError):
        ShotSampler(**kwargs)


def test_impossible_shot_fails_instead_of_mislabelling():
    sampler = ShotSampler(mixture={'left_bank': 1}, max_attempts=2)
    try:
        with pytest.raises(ValueError, match='Could not sample'):
            sampler.sample(np.random.default_rng(2), defense_y=.207645,
                           x_limits=(.06, .60), seconds=.001)
    finally:
        sampler.close()


def test_rebound_baseline_reflects_instead_of_clipping():
    from decision_making.rl.interception_env import analytical_action
    env = InterceptionEnv()
    try:
        observation, _ = env.reset(options={'puck_position': (.5, .707645),
                                           'puck_velocity': (.5, -.5)})
        # Predictor unit test supplies an already fitted camera velocity.
        observation[2:4] = np.array([.5, -.5])/env.limits.max_speed
        old = analytical_action(observation, env)
        bank = analytical_action(observation, env, wall_restitution=1.)
        assert old[0] == 1
        x = env.limits.x_min+(float(bank[0])+1)*.5*(env.limits.x_max-env.limits.x_min)
        assert x == pytest.approx(2*(.6564-.0275)-1., abs=1e-6)
    finally:
        env.close()


def test_continuous_evaluation_uses_all_completed_shots():
    from decision_making.rl.evaluate import evaluate
    class Network:
        training = True
        def eval(self):
            self.training = False
        def train(self, mode):
            self.training = mode
    class Agent:
        network = Network()
        def predict(self, observation):
            return np.array([0.])
    env = InterceptionEnv(continuous=True, episode_seconds=.4, shot_seconds=.05,
                          recovery_delay=(.03, .03))
    try:
        agent = Agent()
        result = evaluate(agent, env, [0, 1])
        assert result['evaluated_shots'] >= 6
        assert result['timeout_rate'] == 1
        assert result['success_rate'] == result['direct_success_rate'] == 0
        assert result['direct_shots'] == result['evaluated_shots']
        assert agent.network.training
    finally:
        env.close()

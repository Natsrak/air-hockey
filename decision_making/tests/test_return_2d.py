"""Return rewards follow puck outcomes, rather than ending on first contact."""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from decision_making.rl.return_2d_env import Return2DEnv
from decision_making.rl.evaluate import evaluate
from decision_making.rl.train_ppo import load_config, make_env, DEFAULT_CONFIG


@pytest.fixture
def env():
    instance = Return2DEnv(frame_skip=1)
    instance.reset(seed=0)
    yield instance
    instance.close()


def test_contract_and_reset(env):
    check_env(env, skip_render_check=True)
    env.contacted = env.returned = True
    env.goals_scored = 1
    obs, info = env.reset(seed=12)
    assert obs.shape == (19,)
    assert not obs[-2:].any()
    assert not info['is_success'] and info['goals_scored'] == 0
    assert info['opponent_present'] is False


def test_real_contact_does_not_end_or_reward_and_policy_controls_recovery(env):
    x = .3282
    env.reset(options={'puck_position': (x, .3), 'puck_velocity': (0., -.5),
                       'mallet_x': x})
    hold = 2*(np.array([x, env.defense_y])-env.bounds[:, 0])/np.diff(env.bounds)[:, 0]-1
    for _ in range(300):
        obs, reward, done, truncated, info = env.step(hold)
        assert reward == 0 and not done and not truncated
        if info['contacted']:
            break
    assert info['contacted'] and not info['successful_return']
    assert obs[-2:].tolist() == [1., 0.]
    before = env.physics.get_state()
    env.step([1., 1.])
    np.testing.assert_array_equal(env.xy_motion.target, env.bounds[:, 1])
    assert env.physics.get_state()['time'] == pytest.approx(before['time'] + env.dt)


def test_return_requires_contact_and_rewards_only_once(env):
    def cross():
        env._spawn_puck((.15, env.return_y-.001), (0., 1.))
        return env.step([0., 0.])
    assert cross()[1] == 0
    assert not env.returned  # Wall rebounds without contact are not returns.
    env.contacted = True
    obs, reward, done, truncated, info = cross()
    assert reward == .25 and not done and not truncated
    assert info['successful_return'] and obs[-1] == 1
    assert cross()[1] == 0


@pytest.mark.parametrize('goal,y,vy,reward', [
    ('goal_scored', 1.358+.0275-.001, 1., 1.),
    ('goal_conceded', -.0275+.001, -1., -1.),
])
def test_goal_rewards_and_terminal_state(env, goal, y, vy, reward):
    env._spawn_puck((.3282, y), (0., vy))
    _, actual, done, truncated, info = env.step([0., 0.])
    assert actual == reward and done and not truncated
    assert info['outcome'] == goal
    assert info['goals_scored'] == int(reward > 0)
    assert info['goals_conceded'] == int(reward < 0)
    with pytest.raises(RuntimeError):
        env.step([0., 0.])


def test_timeout_and_no_early_miss(env):
    env._spawn_puck((.1, .04), (0., 0.))
    assert env.step([0., 0.])[2:4] == (False, False)
    env.physics.data.time = env.episode_seconds-env.dt
    _, reward, done, truncated, info = env.step([0., 0.])
    assert reward == 0 and not done and truncated
    assert info['outcome'] == 'timeout'
    assert len(info['shot_results']) == 1


def test_config_and_evaluation_metrics():
    config = load_config(DEFAULT_CONFIG.with_name('return_2d.json'))
    config['environment_kwargs']['episode_seconds'] = .02
    config['environment_kwargs']['shot_mixture'] = None
    env = make_env(config)
    class Network:
        training = True
        def eval(self):
            self.training = False
        def train(self, mode):
            self.training = mode
    class Agent:
        network = Network()
        def predict(self, observation):
            return np.zeros(2)
    try:
        metrics = evaluate(Agent(), env, [1, 2])
        assert metrics['contact_rate'] == metrics['successful_return_rate'] == 0
        assert metrics['goals_scored'] == metrics['goals_conceded'] == 0
        assert metrics['goal_scored_rate'] == metrics['goal_conceded_rate'] == 0
        assert metrics['direct_success_rate'] == metrics['success_rate'] == 0
        assert metrics['timeout_rate'] == 1 and metrics['evaluated_shots'] == 2
    finally:
        env.close()
    config['environment_kwargs']['continuous'] = True
    with pytest.raises(ValueError, match='continuous=false'):
        make_env(config)
    with pytest.raises(ValueError, match='continuous-shot'):
        Return2DEnv(continuous=True)

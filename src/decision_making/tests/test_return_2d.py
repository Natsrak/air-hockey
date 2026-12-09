# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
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
    assert obs.shape == (12,)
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
    assert obs.shape == (12,)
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
    assert info['successful_return']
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


@pytest.fixture
def back_wall_env():
    config = load_config(DEFAULT_CONFIG.with_name('return_2d.json'))
    instance = make_env(config)
    instance.reset(seed=12)
    yield instance
    instance.close()


@pytest.mark.parametrize('x,y,vx,vy,outcome,reward', [
    (.3282, 1.383, 0., 2., 'goal_scored', 10.),
    (.3282, -.025, 0., -2., 'goal_conceded', -10.),
    (.16, 1.329, 0., 2., 'opponent_back_wall', 0.),
    (.08, 1.329, 0., 2., 'opponent_back_wall', 0.),
    (.16, .029, 0., -2., None, 0.),
    (.029, .8, -2., 0., None, 0.),
])
def test_back_wall_profile_events(back_wall_env, x, y, vx, vy, outcome, reward):
    env = back_wall_env
    env._spawn_puck((x, y), (vx, vy))
    hold = 2 * (env._center() - env.bounds[:, 0]) / np.diff(env.bounds)[:, 0] - 1
    observation, actual, terminated, truncated, info = env.step(hold)
    assert actual == reward
    assert (terminated, truncated) == (outcome is not None, False)
    assert observation.shape == (12,)
    np.testing.assert_array_equal(observation[-4:], [reward > 0, reward < 0] * 2)
    if outcome:
        assert info['outcome'] == outcome
    elif vx:
        assert info['state']['puck_vx'] > 0
    else:
        assert info['state']['puck_vy'] > 0


def test_back_wall_first_contact_and_defensive_line(back_wall_env):
    env = back_wall_env
    x = .3282
    observation, _ = env.reset(options=dict(puck_position=(x, .25),
                                           puck_velocity=(0., -.5), mallet_x=x))
    assert env.action_space.shape == (2,)
    assert observation[5] == pytest.approx(.100)
    hold = 2 * (np.array([x, .1]) - env.bounds[:, 0]) / np.diff(env.bounds)[:, 0] - 1
    for _ in range(100):
        _, reward, done, truncated, info = env.step(hold)
        assert not done and not truncated
        if info['contacted']:
            assert reward == .25
            break
        assert reward == 0.
    else:
        pytest.fail('Expected a paddle contact')
    env._spawn_puck((x, .25), (0., -.5))
    assert sum(env.step(hold)[1] for _ in range(30)) == 0.
    env._spawn_puck((.15, env.return_y - .001), (0., 1.))
    _, reward, _, _, info = env.step(hold)
    assert info['successful_return'] and reward == 0.


@pytest.mark.parametrize('rate', [.5, .7])
def test_back_wall_timeout_prorates_rejection(back_wall_env, monkeypatch, rate):
    env = back_wall_env
    env.rejection_penalty_per_second = rate
    if rate == .7:
        env.aim_bonus = 0.
    env._spawn_puck((.15, .6), (0., 0.))
    env.physics.data.time = 6.0 - env.dt

    def reject(_):
        env._policy_request = (False, 'infeasible')
        return False

    monkeypatch.setattr(env, '_command', reject)
    _, reward, done, truncated, info = env.step([0., 0.])
    assert not done and truncated
    assert info['state']['time'] == pytest.approx(6.0)
    assert reward == pytest.approx(-rate * env.dt)
    assert info['task_reward'] == 0.
    assert info['rejection_penalty'] == reward
    if rate == .7:
        assert info['rejected_seconds'] == pytest.approx(env.dt)


@pytest.mark.parametrize('bonus,x,contacted,expected', [
    (5., .3282, True, True),
    (0., .3282, True, True),
    (5., .15, True, False),
    (5., .23, True, False),
    (5., .3282, False, False),
])
def test_aim_payout_requires_contact_and_goal_mouth(bonus, x, contacted, expected):
    config = load_config(DEFAULT_CONFIG.with_name('return_2d.json'))
    config['environment_kwargs'].update(aim_bonus=bonus, frame_skip=1)
    env = make_env(config)
    try:
        env.reset(seed=12)
        env.contacted = contacted
        hold = 2 * (env._center() - env.bounds[:, 0]) / np.diff(env.bounds)[:, 0] - 1
        for crossing in range(2):
            env._spawn_puck((x, env.return_y - .001), (0., 1.))
            _, reward, _, _, info = env.step(hold)
            assert info['aimed_shot'] == expected
            assert reward == (bonus if expected and crossing == 0 else 0.)
        env._spawn_puck((.3282, 1.383), (0., 2.))
        _, reward, done, truncated, info = env.step(hold)
        assert (reward, done, truncated) == (10., True, False)
        assert info['aim_reward_total'] == (bonus if expected else 0.)
        _, info = env.reset(seed=13)
        assert not info['aimed_shot'] and info['aim_reward_total'] == 0.
    finally:
        env.close()


def test_back_wall_priority_over_timeout(back_wall_env):
    env = back_wall_env
    env._spawn_puck((.16, 1.329), (0., 2.))
    env.physics.data.time = 6.0 - env.dt
    _, _, terminated, truncated, info = env.step([0., 0.])
    assert (terminated, truncated, info['outcome']) == (True, False, 'opponent_back_wall')


def test_scoring_curriculum_feeds_and_standard_reset_parity():
    from decision_making.rl.curriculum import apply
    from decision_making.cluster.return_aim_campaign import _feed_curriculum

    config = load_config(DEFAULT_CONFIG.with_name('return_2d.json'))
    config['environment_kwargs'].update(aim_bonus=0., rejection_penalty_per_second=.7)
    baseline, candidate = make_env(config), make_env(config)
    try:
        control = _feed_curriculum(1_000_000, 'control')
        curriculum = _feed_curriculum(1_000_000, 'curriculum')
        apply(candidate, control, 0)
        for seed in range(3):
            expected, standard = baseline.reset(seed=seed)
            actual, info = candidate.reset(seed=seed)
            np.testing.assert_array_equal(expected, actual)
            assert standard['state'] == info['state'] and standard['shot'] == info['shot']
            assert not info['easy_scoring_feed']

        apply(candidate, curriculum, 0)
        expected, info = candidate.reset(seed=0)
        assert info['easy_scoring_feed']
        actual, repeated = candidate.reset(seed=0)
        np.testing.assert_array_equal(expected, actual)
        assert info['state'] == repeated['state']
        s = info['state']
        assert abs(s['puck_x'] - .3282) <= .120
        assert .240 <= s['puck_y'] <= .430
        assert s['puck_vx'] == 0 and -.22 <= s['puck_vy'] <= -.06
        assert abs(s['mallet_x'] - s['puck_x']) <= .045
        assert s['mallet_y'] == pytest.approx(.100)
        assert not candidate._contact() and not candidate.physics.check_goal()

        expected, info = baseline.reset(seed=0, options={'shot_type': 'left_bank'})
        actual, explicit = candidate.reset(seed=0, options={'shot_type': 'left_bank'})
        np.testing.assert_array_equal(expected, actual)
        assert not explicit['easy_scoring_feed']

        apply(candidate, curriculum, 749_999)
        candidate.reset(seed=0)
        candidate.step([0., 0.])
        actual, final = candidate.reset(seed=0)
        expected, standard = baseline.reset(seed=0)
        np.testing.assert_array_equal(expected, actual)
        assert final['curriculum_phase'] == 3
        assert not final['easy_scoring_feed'] and final['state'] == standard['state']
    finally:
        baseline.close()
        candidate.close()


@pytest.mark.parametrize('x,contacted,goal,expected', [
    (.24, True, False, 'near'),
    (.14, True, False, 'zero'),
    (.24, False, False, 'zero'),
    (.3282, True, True, 'goal'),
])
def test_near_miss_reward_at_back_wall(x, contacted, goal, expected, monkeypatch):
    config = load_config(DEFAULT_CONFIG.with_name('return_2d.json'))
    config['environment_kwargs'].update(near_miss_bonus=1., frame_skip=1)
    env = make_env(config)
    try:
        env.reset(seed=5)
        env.contacted = contacted
        hold = 2 * (env._center() - env.bounds[:, 0]) / np.diff(env.bounds)[:, 0] - 1
        if goal:
            # Ensure the goal wins even when both event detectors report a hit.
            monkeypatch.setattr(env, '_back_wall_contact', lambda: True)
        env._spawn_puck((x, 1.383 if goal else 1.329), (0., 2.))
        _, reward, done, truncated, info = env.step(hold)
        assert done and not truncated
        assert info['outcome'] == ('goal_scored' if goal else 'opponent_back_wall')
        bonus = 1. - (env.opponent_mouth[0] - x) / .100 if expected == 'near' else 0.
        assert info['near_miss_reward_total'] == pytest.approx(bonus)
        assert reward == pytest.approx(10. if goal else bonus)
        with pytest.raises(RuntimeError, match='reset'):
            env.step(hold)
        assert env.reset(seed=6)[1]['near_miss_reward_total'] == 0.
    finally:
        env.close()


def test_banked_near_miss_uses_actual_impact_location():
    config = load_config(DEFAULT_CONFIG.with_name('return_2d.json'))
    config['environment_kwargs'].update(near_miss_bonus=1., frame_skip=1)
    env = make_env(config)
    try:
        env.reset(seed=5)
        env.contacted = True
        hold = 2 * (env._center() - env.bounds[:, 0]) / np.diff(env.bounds)[:, 0] - 1
        env._spawn_puck((.09, .55), (-1.2, 1.))
        banked = False
        for _ in range(700):
            _, reward, done, truncated, info = env.step(hold)
            banked = banked or info['state']['puck_vx'] > 0.
            if done or truncated:
                break
        assert banked and done and info['outcome'] == 'opponent_back_wall'
        distance = env.opponent_mouth[0] - info['state']['puck_x']
        assert 0. < distance < .100
        assert reward == pytest.approx(1. - distance / .100)
    finally:
        env.close()


@pytest.fixture
def refire_env():
    config = load_config(DEFAULT_CONFIG.with_name('return_2d.json'))
    config['environment_kwargs'].update(refire=True, episode_seconds=12., aim_bonus=0.,
                                        rejection_penalty_per_second=.7)
    env = make_env(config)
    env.reset(seed=8)
    yield env
    env.close()


def test_refire_opening_feeds_match_standard(refire_env):
    config = load_config(DEFAULT_CONFIG.with_name('return_2d.json'))
    control = make_env(config)
    try:
        for seed, shot in enumerate(('direct', 'left_bank', 'right_bank')):
            options = {'shot_type': shot}
            obs, info = refire_env.reset(seed=seed, options=options)
            expected, original = control.reset(seed=seed, options=options)
            np.testing.assert_array_equal(obs, expected)
            assert info['shot'] == original['shot']
    finally:
        control.close()


def test_repeat_refires_preserve_clock_paddle_and_observations(refire_env, monkeypatch):
    env = refire_env
    hold = 2 * (env._center() - env.bounds[:, 0]) / np.diff(env.bounds)[:, 0] - 1
    spawn = env._spawn_puck
    timestamps = []

    def checked_spawn(position, velocity):
        before = env.physics.get_state()
        target = env.xy_motion.target.copy()
        spawn(position, velocity)
        after = env.physics.get_state()
        for key in ('time', 'mallet_x', 'mallet_y', 'mallet_vx', 'mallet_vy'):
            assert after[key] == before[key]
        np.testing.assert_array_equal(env.xy_motion.target, target)
        timestamps.append(after['time'])

    monkeypatch.setattr(env, '_spawn_puck', checked_spawn)
    for count, (position, velocity) in enumerate((((.16, 1.257), (0., 1.)),
                                                  ((.09, .55), (-1.2, 1.))), 1):
        spawn(position, velocity)
        env.rally_contacted = env.contacted = True
        for _ in range(100):
            obs, reward, terminated, truncated, info = env.step(hold)
            assert not terminated and not truncated
            if info['refire_count'] == count:
                break
        else:
            pytest.fail('Expected a refire')
        assert reward == 0. and obs.shape == (12,) and np.isfinite(obs).all()
        np.testing.assert_array_equal(obs[2:4], [0., 0.])
        state = info['state']
        assert state['puck_y'] == pytest.approx(1.258)
        direction = env.robot_goal - [state['puck_x'], state['puck_y']]
        np.testing.assert_allclose([state['puck_vx'], state['puck_vy']], direction / np.linalg.norm(direction))
        assert not env.rally_contacted and not env.refire_armed
    assert 0. < timestamps[0] < timestamps[1]


@pytest.mark.parametrize('case,outcome,reward', [
    ('goal', 'goal_scored', 10.),
    ('concession', 'goal_conceded', -10.),
    ('unarmed', 'opponent_back_wall', 0.),
    ('cap', 'timeout', 0.),
])
def test_refire_terminal_priority(refire_env, case, outcome, reward):
    env = refire_env
    env.refire_armed = case != 'unarmed'
    if case == 'goal':
        position, velocity = (.3282, 1.383), (0., 2.)
    elif case == 'concession':
        position, velocity = (.3282, -.025), (0., -2.)
    else:
        position, velocity = (.16, 1.329), (0., 2.)
    if case == 'cap':
        env.physics.data.time = 12. - env.dt
    env._spawn_puck(position, velocity)
    hold = 2 * (env._center() - env.bounds[:, 0]) / np.diff(env.bounds)[:, 0] - 1
    _, earned, terminated, truncated, info = env.step(hold)
    assert info['outcome'] == outcome and info['refire_count'] == 0
    assert (terminated, truncated) == (case != 'cap', case == 'cap')
    assert earned == pytest.approx(reward)


def test_refire_disarms_when_puck_crosses_back(refire_env):
    env = refire_env
    env.refire_armed = True
    env._spawn_puck((.16, env.refire_y + .001), (0., -1.))
    env.step([0., 0.])
    assert not env.refire_armed

"""Campaign 5 gates, goal-bound starts, and first-contact rewards."""
import numpy as np
import pytest

from decision_making.cluster.experiments import read
from decision_making.rl import train_campaign5
from decision_making.rl.campaign5_env import Campaign5FeedEnv
from decision_making.rl.self_play_env import Campaign5SelfPlayEnv, START_TYPES
from decision_making.rl.train_campaign5 import (Settings, promotion_checks, rally_schedule,
                                               self_play_pass)
from decision_making.rl.train_ppo import DEFAULT_CONFIG, load_config
from decision_making.visualization.interactive_puck import LiveCampaign5Feed


@pytest.fixture
def config():
    return load_config(DEFAULT_CONFIG.parent / 'interception_2d.json')


class Park:
    def predict(self, observation):
        return np.zeros(2)


def test_rally_pairs_flip_ends_and_mirror_launch(config):
    schedule = list(rally_schedule(400, 30))
    assert len({seed for seed, _ in schedule}) == 15
    assert sum(options['learner_far'] for _, options in schedule) == 15
    assert sum(options['serve_far'] for _, options in schedule) == 15
    env = Campaign5SelfPlayEnv(Park(), config, Park(), config)
    try:
        for index in range(0, len(schedule), 2):
            states = []
            for seed, options in schedule[index:index + 2]:
                env.reset(seed=seed, options=options)
                state = env.physics.get_state()
                states.append([state[f'puck_{axis}'] for axis in ('x', 'y', 'vx', 'vy')])
            center = env.physics.model.geom('table').pos[:2]
            np.testing.assert_allclose(np.asarray(states).sum(axis=0), [*(2 * center), 0., 0.])
    finally:
        env.close()


@pytest.mark.parametrize('kind', ['left_bank', 'right_bank', 'direct'])
def test_preview_feeds_score_without_a_defender(config, kind):
    env = Campaign5FeedEnv(config)
    try:
        live = LiveCampaign5Feed(Park(), env, 10000)
        live.kind = kind
        live.reset()
        assert live.paused
        assert live.info['shot']['shot_type'] == kind
        start = live.info['state']
        live.reset()
        assert live.info['state'] == start
        live.step()
        assert env.physics.data.time == 0.
        # Use the sampler's isolated model and the actual goal detector.
        physics = env.shot_sampler.physics
        physics.reset(puck_position=(start['puck_x'], start['puck_y']),
                      puck_velocity=(start['puck_vx'], start['puck_vy']))
        limit = live.info['shot']['episode_seconds']
        for _ in range(round(limit / env.dt)):
            physics.step()
            if physics.check_goal():
                break
        assert physics.check_goal() == 'robot'
    finally:
        env.close()


@pytest.mark.parametrize('specialist,kind', [(False, 'left_bank'), (True, 'right_bank')])
def test_fast_training_band_respects_speed_cap(config, specialist, kind):
    train = Campaign5FeedEnv(config, specialist=specialist)
    held_out = Campaign5FeedEnv(config, specialist=specialist, training_feeds=False, play_out=True)
    try:
        options = {'shot_type': kind}
        _, training_info = train.reset(seed=4, options=options)
        _, held_out_info = held_out.reset(seed=4, options=options)
        assert 4. < training_info['shot']['launch_speed'] <= 5.5
        assert held_out_info['shot']['launch_speed'] <= 4.
    finally:
        train.close()
        held_out.close()


@pytest.mark.parametrize('specialist,play_out,outcome,reward', [
    (False, False, 'contact', -10.),
    (True, False, 'contact', -10.),
    (False, True, 'conceded', -10.),
    (True, True, 'conceded', -10.),
])
def test_contact_own_goal_and_play_out(config, specialist, play_out, outcome, reward):
    env = Campaign5FeedEnv(config, specialist=specialist, play_out=play_out)
    try:
        env.reset(seed=47)
        action = np.zeros(2)
        center = (.3282, .25)
        env.xy_motion.reset(center)
        # A mallet contacting the back of the puck sends it toward its own goal.
        env.physics.reset(puck_position=(center[0], center[1] - env.contact_radius - .004),
                          puck_velocity=(0., .60), mallet_position=center)
        total = 0.
        while True:
            _, received, ended, truncated, info = env.step(action)
            total += received
            if ended or truncated:
                break
        assert ended and not truncated and info['outcome'] == outcome
        assert total == pytest.approx(reward)
        assert info['shot_results'][0]['rollout_goal'] == 'robot'
    finally:
        env.close()


@pytest.mark.parametrize('specialist,reward_expected', [(False, 17.), (True, 0.)])
def test_isolated_bank_goal_adds_fifteen_to_main_drill(config, monkeypatch, specialist, reward_expected):
    env = Campaign5FeedEnv(config, specialist=specialist, show_contact_shaping=True)
    try:
        env.reset(seed=10000, options={'shot_type': 'right_bank'})
        # A verified right-bank return, fixed independently of the feed mix.
        state = dict(puck_x=.226401, puck_y=.542993, puck_vx=4.220765, puck_vy=.878490)
        position = state['puck_x'], state['puck_y']
        velocity = state['puck_vx'], state['puck_vy']
        assert env.rollout_after_contact(state) == ('opponent', True)

        def outgoing(_record):
            env.physics.set_puck_state(position, velocity)
            return 2.

        monkeypatch.setattr(env, '_contact', lambda: True)
        monkeypatch.setattr(env, '_contact_bonus', outgoing)
        _, reward, ended, truncated, info = env.step(np.zeros(2))
        assert ended and not truncated
        assert reward == pytest.approx(reward_expected)
        assert info['state']['time'] == pytest.approx(env.dt)
        assert info['shot_results'][0]['rollout_goal_reward'] == (0. if specialist else 15.)

        # A clear path to the goal still expires if the puck is too slow.
        state.update(puck_x=.3282, puck_y=.6, puck_vx=0., puck_vy=.25)
        assert env.rollout_after_contact(state) == (None, False)
        assert env.shot_sampler.physics.data.time == pytest.approx(1.5)
    finally:
        env.close()


@pytest.mark.parametrize('kind', START_TYPES)
def test_varied_self_play_starts(config, kind):
    env = Campaign5SelfPlayEnv(Park(), config, Park(), config, varied_starts=True)
    try:
        states = []
        for far in (False, True):
            _, info = env.reset(seed=99, options={'learner_far': far, 'serve_far': far,
                                                  'start': kind})
            assert info['start'] == kind
            state = env.physics.get_state()
            states.append([state[f'puck_{axis}'] for axis in ('x', 'y', 'vx', 'vy')])
        center = env.physics.model.geom('table').pos[:2]
        np.testing.assert_allclose(np.asarray(states).sum(axis=0), [*(2 * center), 0., 0.])
        if kind == 'serve':
            assert .16 < np.linalg.norm(states[0][2:]) <= .64
    finally:
        env.close()


@pytest.mark.parametrize('learner_far', [False, True])
@pytest.mark.parametrize('opponent_touch,goal_reward', [(False, 15.), (True, 10.)])
def test_self_play_credits_only_last_learner_touch(config, monkeypatch, learner_far,
                                                  opponent_touch, goal_reward):
    env = Campaign5SelfPlayEnv(Park(), config, Park(), config)
    try:
        env.reset(seed=404, options={'learner_far': learner_far})
        partner = {next(iter(env.side_rails))}
        monkeypatch.setattr('decision_making.rl.self_play_env.puck_contact_partners',
                            lambda *_: partner)
        state = env.physics.get_state()
        # A bounce from the serve is insufficient.
        env.shaping(state)
        assert env.scoring_reward() == 10.
        partner.clear()
        puck, mallet = 'puck', env.body
        center = (state[f'{mallet}_x'], state[f'{mallet}_y'])
        env.table.set_puck((center[0], center[1] + env.contact_distance - .001))
        env.shaping(env.physics.get_state())
        assert env.learner_touched
        env.table.set_puck((state[f'{puck}_x'], state[f'{puck}_y']))
        partner.add(next(iter(env.side_rails)))
        env.shaping(env.physics.get_state())
        partner.clear()
        if opponent_touch:
            partner.add(env.other_mallet_geom)
            env.shaping(state)
            partner.clear()
        table = env.physics.model.geom('table')
        direction = -1 if learner_far else 1
        puck_radius = env.physics.model.geom('puck_geom').size[0]
        end = table.pos[1] + direction * (table.size[1] + puck_radius - .001)
        env.table.set_puck((table.pos[0], end), (0., direction * 2.))
        reward, outcome = env.advance()
        assert outcome == 'scored'
        assert reward == pytest.approx(goal_reward)
    finally:
        env.close()


def test_bank_and_match_thresholds():
    def metrics(banks, direct, scored):
        return dict(banks=dict(saves=banks), direct=dict(saves=direct), match=dict(scored=scored))

    def gates(*margins):
        return [dict(net_goals=margin) for margin in margins]

    assert self_play_pass(gates(5, 5))
    assert not self_play_pass(gates(7, 4))
    assert all(promotion_checks(gates(3, 4), metrics(150, 196, 70), metrics(160, 190, 56),
                                Settings()).values())
    assert promotion_checks(gates(3, 3), metrics(150, 196, 70), metrics(159, 189, 55),
                            Settings()) == dict.fromkeys(('match_gate', 'bank_saves',
                                                         'direct_saves', 'scoring'), False)


def test_cycle_runs_past_three_and_saves_latest_promotion(tmp_path, monkeypatch):
    starter = {'path': 'starter.pt'}
    opponents = []

    def train(root, initial, opponent, *, phase, **kwargs):
        candidate = {'path': str(root / 'checkpoint.pt')}
        if phase == 'self_play':
            assert initial == opponent
            opponents.append(initial)
        margin = 5 if len(opponents) < 5 else 0
        return dict(checkpoint=candidate, evaluations=[dict(tests=[dict(net_goals=margin)] * 2)])

    def promote(root, pre, post, frozen, *args):
        return dict(promoted=True, post=post)

    def benchmark(path, candidate, *args):
        if candidate != starter:
            assert read(tmp_path / 'progress.json')['accepted'] == candidate
        return {}

    monkeypatch.setattr(train_campaign5, 'restore', lambda record, device: record)
    monkeypatch.setattr(train_campaign5, 'train_phase', train)
    monkeypatch.setattr(train_campaign5, 'evaluate_promotion', promote)
    monkeypatch.setattr(train_campaign5, 'write_benchmark', benchmark)
    result = train_campaign5.run_cycle(tmp_path, starter, Settings(), 'cpu', False, 96_000_000)

    assert result['stop_reason'] == 'self_play_gate'
    promoted = [cycle['promoted'] for cycle in result['cycles'][:4]]
    assert opponents == [starter, *promoted]
    assert result['accepted'] == promoted[-1]
    assert read(tmp_path / 'progress.json') == dict(cycle=4, accepted=result['accepted'])

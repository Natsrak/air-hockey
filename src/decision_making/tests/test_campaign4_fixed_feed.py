# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Fixed-feed training rules and the shared Campaign 4 evaluation score."""
import numpy as np
import pytest

from decision_making.rl.train_ppo import DEFAULT_CONFIG, load_config, make_env
from decision_making.rl.train_self_play import fixed_feed_config, fixed_feed_score, selection_value


@pytest.fixture
def env():
    original = load_config(DEFAULT_CONFIG.parent / 'interception_2d.json')
    config = fixed_feed_config(original)
    env = make_env(config)
    try:
        yield env
    finally:
        env.close()


def test_fixed_feeds_keep_the_campaign_two_start_mix(env):
    assert env.scenario_mixture == dict(very_slow=.35, slow=.25, ordinary=.23, fast=.17)
    assert env.shot_sampler.mixture == dict(direct=.4, left_bank=.3, right_bank=.3)
    starts = []
    for seed in (100, 101):
        obs, _ = env.reset(seed=seed, options={'scenario': 'very_slow'})
        _, _, _, _, x, y, vx, vy = obs
        starts.append(x)
        assert y == pytest.approx(.207645)
        assert vx == vy == 0.
        assert .12 <= env.shot_metadata['launch_speed'] < .30
        assert env.shot_metadata['shot_type'] == 'direct'
    assert starts[0] != starts[1]


@pytest.mark.parametrize('scenario, seconds', [('very_slow', 5.), ('slow', 5.), ('ordinary', 3.), ('fast', 3.)])
def test_fixed_feeds_run_to_the_intended_timeout(env, scenario, seconds):
    env.reset(seed=85, options={'scenario': scenario, 'shot_type': 'direct'})
    env.physics.set_puck_state((.33, .6))
    env.physics.data.time = 3. - env.dt
    _, reward, terminated, truncated, info = env.step(np.zeros(2))
    assert reward == 0.
    if seconds == 5.:
        assert not terminated and not truncated
        env.physics.data.time = seconds - env.dt
        _, reward, terminated, truncated, info = env.step(np.zeros(2))
    assert reward == 0. and not terminated and truncated and info['outcome'] == 'timeout'
    assert env.physics.data.time == pytest.approx(seconds)


def test_miss_and_rejected_command_are_reward_neutral(env, monkeypatch):
    env.reset(seed=3, options={'scenario': 'ordinary', 'shot_type': 'direct'})
    env.physics.set_puck_state((.33, -.026), (0., -2.))
    monkeypatch.setattr(env.xy_motion, 'command', lambda _: False)
    _, reward, terminated, truncated, info = env.step(np.zeros(2))
    assert reward == 0. and terminated and not truncated and info['outcome'] == 'miss'
    assert info['rejection_penalty'] == 0.
    assert info['policy_command_accepted'] is False


@pytest.mark.parametrize('vx, vy, expected', [
    (0., -1., 0.), (0., 1.5, .80), (0., 2.75, 1.55), (0., 5., 2.30), (8., 4., 1.50),
])
def test_first_contact_measures_aim_and_speed_after_exactly_one_extra_step(env, monkeypatch, vx, vy, expected):
    env.reset(seed=3, options={'scenario': 'ordinary', 'shot_type': 'direct'})
    state = env.physics.get_state()
    advances = []
    def advance():
        advances.append(len(advances))
        return dict(state, time=env.dt * len(advances), puck_x=sum(env.opponent_goal_mouth)/2,
                    puck_vx=vx, puck_vy=vy)
    monkeypatch.setattr(env, '_advance', advance)
    monkeypatch.setattr(env, '_contact', lambda: True)
    _, reward, terminated, truncated, info = env.step(np.zeros(2))
    assert terminated and not truncated and info['outcome'] == 'contact'
    assert len(advances) == 2
    assert reward == pytest.approx(expected)
    assert info['shot_results'][0]['outgoing_vy'] == vy


def test_weighted_selection_uses_both_metrics_on_unit_scales():
    assert fixed_feed_score(-1., 0.) == 0.
    assert fixed_feed_score(1., 1.) == 1.
    assert fixed_feed_score(1., 0.) == fixed_feed_score(-1., 1.) == .5
    better_goals = dict(goal_difference=.20, selection_score=fixed_feed_score(.20, .10))
    more_hard_returns = dict(goal_difference=0., selection_score=fixed_feed_score(0., .30))
    assert selection_value(more_hard_returns) > selection_value(better_goals)
    assert selection_value({'goal_difference': .20}) == .20

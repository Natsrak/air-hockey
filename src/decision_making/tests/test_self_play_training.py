# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Full-rally rules and the reproducible seed 402 sweep."""
from collections import Counter

import numpy as np
import pytest

from decision_making.rl.self_play_env import SelfPlayEnv
from decision_making.rl.train_ppo import DEFAULT_CONFIG, load_config
from decision_making.rl.train_self_play import RECIPES, TASKS, slow_feed_schedule


class FrozenPolicy:
    def __init__(self):
        self.calls = 0

    def predict(self, observation):
        assert observation.shape == (8,)
        self.calls += 1
        return np.zeros(2)


@pytest.fixture
def rally():
    config = load_config(DEFAULT_CONFIG.parent / 'interception_2d.json')
    learner, opponent = FrozenPolicy(), FrozenPolicy()
    env = SelfPlayEnv(learner, config, opponent, config)
    try:
        yield env, learner, opponent
    finally:
        env.close()


def test_sweep_balances_seeds_and_settings():
    counts = Counter((task['opponent'], task['recipe']) for task in TASKS)
    assert len(TASKS) == 192
    assert len({tuple(row.values()) for row in RECIPES}) == 8
    assert len(counts) == 16 and set(counts.values()) == {12}
    assert [task['task'] for task in TASKS] == list(range(192))


def test_final_guardrail_uses_campaign_two_slow_feed_counts():
    config = {'environment_kwargs': {'scenario_mixture':
              dict(very_slow=.35, slow=.25, ordinary=.23, fast=.17)}}
    feeds = slow_feed_schedule(config, final=True)
    assert Counter(row['scenario'] for row in feeds) == {'very_slow': 210, 'slow': 150}
    assert {row['seed'] for row in feeds}.isdisjoint(row['seed'] for row in slow_feed_schedule(config))


def test_learner_action_and_serve_from_both_ends(rally):
    env, learner, opponent = rally
    sides = []
    for index in range(4):
        _, info = env.reset(seed=index + 20)
        sides.append(tuple(info.values()))
        state = env.physics.get_state()
        direction = -1 if info['serve_far'] else 1
        assert .22 <= (env.mid_y - state['puck_y']) * direction <= .34
        assert np.hypot(state['puck_vx'], state['puck_vy']) == pytest.approx(.16)
        assert state['puck_vy'] * direction > 0.
        assert env.step(np.array([.4, .5]))[0].shape == (8,)
    assert set(sides) == {(False, False), (True, False), (False, True), (True, True)}
    assert learner.calls == 0 and opponent.calls == 4


@pytest.mark.parametrize('far', [False, True])
@pytest.mark.parametrize('scored', [False, True])
def test_goal_terminates_with_correct_perspective_reward(rally, far, scored):
    env, _, _ = rally
    env.reset(seed=400, options={'learner_far': far})
    direction = 1 if far != scored else -1
    goal_y = env.length if direction > 0 else 0.
    env.table.set_puck((env.mid_x, goal_y + .026 * direction), (0., 2. * direction))
    _, reward, terminated, truncated, info = env.step(np.zeros(2))
    assert terminated and not truncated
    assert info['outcome'] == ('scored' if scored else 'conceded')
    assert reward == pytest.approx(10. if scored else -10., abs=.001)


def test_puck_stall_and_time_limit_have_distinct_endings(rally):
    env, _, _ = rally
    env.reset(seed=200)
    env.table.set_puck((env.mid_x, env.mid_y))
    env.puck_stall.anchor = (env.mid_x, env.mid_y)
    first_cost = 0.
    for _ in range(round(1. / (env.table.dt * env.frame_skip))):
        _, reward, terminated, truncated, _ = env.step(np.array([0., -.5]))
        first_cost += reward
        assert not terminated and not truncated
    assert first_cost == pytest.approx(0.)
    second_cost = 0.
    while True:
        _, reward, terminated, truncated, info = env.step(np.array([0., -.5]))
        second_cost += reward
        if terminated or truncated:
            break
    assert terminated and not truncated and info['outcome'] == 'stall'
    assert second_cost == pytest.approx(-.1)

    env.reset(seed=200)
    env.table.steps = round(10 / env.table.dt) - 1
    _, _, terminated, truncated, info = env.step(np.zeros(2))
    assert not terminated and truncated and info['outcome'] == 'timeout'


def test_midfield_corner_and_behind_costs_and_corner_stall(rally):
    env, _, _ = rally
    env.reset(seed=543)
    dt = env.table.dt
    puck = dict(puck_x=env.mid_x, puck_y=env.mid_y + .05, puck_vx=0., puck_vy=0.)
    center = dict(mallet_x=env.mid_x, mallet_y=.2)
    assert env.shaping(dict(puck, **center)) == 0.
    assert env.shaping(dict(puck, puck_y=.1, **center)) == pytest.approx(-.05 * dt)
    near_mid = dict(center, mallet_y=.875 * env.mid_y)
    assert env.shaping(dict(puck, **near_mid)) == pytest.approx(-.05 * dt)
    corner = dict(mallet_x=.07, mallet_y=.09)
    assert env.shaping(dict(puck, **corner)) == pytest.approx(-.05 * dt)
    env.mallet_stall.seconds = 1.
    assert env.shaping(dict(puck, **corner)) == pytest.approx(-.15 * dt)
    assert env.shaping(dict(puck, **center)) == 0.
    assert env.mallet_stall.seconds == 0.


def test_one_contact_and_one_aim_bonus_per_hit(rally):
    env, _, _ = rally
    env.reset(seed=456)
    state = env.physics.get_state()
    pos = (state['mallet_x'], state['mallet_y'] + env.contact_distance - .001)
    env.table.set_puck(pos, (0., 1.))
    state = env.physics.get_state()
    assert env.shaping(state) == pytest.approx(.03)
    assert env.shaping(state) == pytest.approx(.20)
    assert env.shaping(state) == 0.
    assert env.contacts == 1

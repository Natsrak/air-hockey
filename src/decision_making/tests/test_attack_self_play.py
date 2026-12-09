# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Campaign 4 self-play rewards and screening measurements."""
from collections import Counter

import numpy as np
import pytest

from decision_making.rl.self_play_env import AttackSelfPlayEnv, forward_speed_bonus
from decision_making.rl.train_ppo import DEFAULT_CONFIG, load_config
from decision_making.rl.train_self_play import attack_sweep, hard_return_totals, rally_schedule


class Park:
    def predict(self, _observation):
        return np.zeros(2)


@pytest.fixture
def rally():
    config = load_config(DEFAULT_CONFIG.parent / 'interception_2d.json')
    env = AttackSelfPlayEnv(Park(), config, Park(), config)
    try:
        yield env
    finally:
        env.close()


@pytest.mark.parametrize('vy, bonus', [(-4., 0.), (1.5, 0.), (2.75, 1.5), (4., 3.), (7., 3.)])
def test_forward_speed_ramp(vy, bonus):
    assert forward_speed_bonus(vy, 3.) == pytest.approx(bonus)


@pytest.mark.parametrize('far', [False, True])
def test_hit_speed_and_aim_are_independent_in_both_frames(rally, far):
    rally.reset(seed=583, options={'learner_far': far})
    state = rally.physics.get_state()
    direction = -1. if far else 1.
    state.update(puck_x=rally.mid_x, puck_vx=0., puck_vy=direction * 4.)
    rally.pending_aim = rally.pending_speed = True
    assert rally.hit_shaping(state) == pytest.approx(5.)
    assert rally.hit_shaping(state) == 0.
    state['puck_vx'] = direction * 5.
    rally.pending_aim = rally.pending_speed = True
    assert rally.hit_shaping(state) == pytest.approx(3., abs=1e-8)
    state['puck_vy'] = -direction * 4.
    rally.pending_aim = rally.pending_speed = True
    assert rally.hit_shaping(state) == 0.


def test_distinct_hit_pays_only_after_impulse_and_pays_again_after_release(rally):
    rally.reset(seed=456, options={'learner_far': False})
    state = rally.physics.get_state()
    origin = (state['mallet_x'], state['mallet_y'] + rally.contact_distance - .001)
    rally.table.set_puck(origin, (0., 4.))
    state = rally.physics.get_state()
    assert rally.shaping(state) == 0.
    assert rally.shaping(state) == pytest.approx(5.)
    assert rally.shaping(state) == 0.
    assert rally.contacts == 1
    rally.table.set_puck((rally.mid_x, rally.mid_y))
    assert rally.shaping(rally.physics.get_state()) == 0.
    rally.table.set_puck(origin, (0., 4.))
    state = rally.physics.get_state()
    assert rally.shaping(state) == 0.
    assert rally.shaping(state) == pytest.approx(5.)
    assert rally.contacts == 2


def test_wide_serves_only_and_no_stall_or_position_penalty(rally):
    _, info = rally.reset(seed=941)
    assert info['start'] == 'serve'
    state = rally.physics.get_state()
    assert np.hypot(state['puck_vx'], state['puck_vy']) == pytest.approx(.16)
    with pytest.raises(ValueError, match='wide serves only'):
        rally.reset(options={'start': 'stationary_corner'})
    rally.table.set_puck((rally.mid_x, rally.mid_y))
    rally.mallet_stall.seconds = rally.puck_stall.seconds = 100.
    rally.table.steps = round(10. / rally.table.dt)
    _, reward, terminated, truncated, info = rally.step(np.zeros(2))
    assert reward == 0. and not terminated and not truncated and info['outcome'] is None
    rally.table.steps = round(15. / rally.table.dt) - 1
    _, _, terminated, truncated, info = rally.step(np.zeros(2))
    assert truncated and not terminated and info['outcome'] == 'timeout'


@pytest.mark.parametrize('scored', [False, True])
def test_goal_still_ends_rally_and_pays_its_reward(rally, scored):
    rally.reset(seed=124)
    y = rally.length + .026 if scored else -.026
    rally.table.set_puck((rally.mid_x, y), (0., 2. if scored else -2.))
    _, reward, terminated, truncated, info = rally.step(np.zeros(2))
    assert terminated and not truncated
    assert reward == (10. if scored else -10.)
    assert info['outcome'] == ('scored' if scored else 'conceded')


def test_campaign4_balances_recipes_and_counts_all_feeds():
    sweep = attack_sweep(27)
    assert len(sweep.tasks) == 27 and {t['opponent'] for t in sweep.tasks} == {133}
    assert sorted(Counter(t['recipe'] for t in sweep.tasks).values()) == [3]*5 + [4]*3
    assert len(list(rally_schedule(500, 2, sweep))) == 8
    rows = [(None, {'is_success': success, 'shot_results': [{'outgoing_vy': velocity}]})
            for success, velocity in [(False, None), (True, 1.5), (True, 1.51), (True, None), (True, -3.)]]
    assert hard_return_totals(rows) == dict(feeds=5, hard_returns=1, rate=.2, forward_threshold_m_s=1.5)

# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
from collections import Counter

import numpy as np
import pytest

from decision_making.rl.evaluate import load_agent
from decision_making.rl.full_rail_curriculum import FullRailCurriculumEnv
from decision_making.rl.scripted_curriculum import SHOTS, ShotFlight, Stroke
from decision_making.rl.scripted_shot_calibration import simulate_opening
from decision_making.rl.train_self_play import TASK133_PATH


@pytest.fixture
def policy():
    return load_agent(TASK133_PATH)


@pytest.mark.parametrize('far', (False, True))
def test_midfield_gate_changes_matching_without_disabling_rail_validation(policy, far):
    env = FullRailCurriculumEnv(*policy, training_steps=32)
    try:
        env.reset(options=dict(learner_far=far, shot='left_bank',
                               feed=((.3, .4), (0., 1.))))
        kwargs = dict(physics=env.physics, side=env.script.side, defense_y=.207645)
        strict = ShotFlight(**kwargs)
        full_rail = ShotFlight(**kwargs, require_early_bank=False)
        for y in (.5, .679, .94):
            strict.hits = full_rail.hits = [('rail_left_straight', y)]
            assert strict.matches('left_bank') == (y < strict.midfield)
            assert full_rail.matches('left_bank')
            assert not full_rail.matches('right_bank')
            assert not full_rail.matches('direct')
        full_rail.hits.append(('rail_right_straight', 1.05))
        assert not full_rail.matches('left_bank')
        assert full_rail.matches('left_bank', rail_contacts=2)
        assert not full_rail.matches('right_bank', rail_contacts=2)
        assert not strict.matches('left_bank', rail_contacts=2)
        full_rail.hits = [('corner_ul_0', 1.30)]
        assert not full_rail.matches('left_bank')
    finally:
        env.close()


@pytest.mark.parametrize('far', (False, True))
def test_same_late_bank_reaches_goal_when_midfield_gate_is_disabled(policy, far):
    env = FullRailCurriculumEnv(*policy, training_steps=32)
    options = dict(learner_far=far, shot='left_bank')
    feed = ((.4926628446986336, 1.1111535470928808), (-3.743929669573126, .5602482856295342))
    try:
        env.require_early_bank = True
        assert simulate_opening(env, np.random.default_rng(10), options, feed=feed) is None
        env.require_early_bank = False
        result = simulate_opening(env, np.random.default_rng(10), options, feed=feed)
        assert result['first_bounce_y'] > env.flight.midfield
        assert 3.5 <= result['arrival_speed'] <= 4.25
        assert 0. < result['first_bounce_speed'] < result['arrival_speed']
    finally:
        env.close()


def test_human_opponent_can_strike_a_goal_bound_bank_after_midfield(policy):
    env = FullRailCurriculumEnv(*policy)
    options = dict(learner_far=False, shot='left_bank', opening=(.38, .58),
                   goal_x=.3004621697906748, stroke=Stroke(5.5, 75., .20, 4.05))
    try:
        result = simulate_opening(env, np.random.default_rng(11), options)
        assert result is not None
        assert result['last_bounce_y'] > env.flight.midfield
        assert result['rails'] == [('rail_left_straight', result['last_bounce_y'])]
    finally:
        env.close()


def test_human_opponent_can_strike_right_then_left_into_the_back_corner(policy):
    env = FullRailCurriculumEnv(*policy)
    options = dict(learner_far=False, shot='right_bank', rail_contacts=2, rail_target=True,
                   opening=(.41448174661789416, .26620017703449833), goal_x=.29073800918120546,
                   stroke=Stroke(7., 100., .2, 8.85169828603961))
    try:
        result = simulate_opening(env, np.random.default_rng(10), options)
        assert result is not None
        assert [rail for rail, _ in result['rails']] == ['rail_right_straight', 'rail_left_straight']
        assert .9661125 <= result['last_bounce_y'] < 1.253225
        assert 2.75 <= result['arrival_speed'] < 3.5
    finally:
        env.close()


def test_training_uses_human_mallet_and_balances_openings(policy):
    stroke = Stroke(.35, 5., .05).as_dict()
    entries = {
        shot: {str(far): [dict(opening=[.20 + .04 * (segment or 0), .32], goal_x=.3282,
                              stroke=stroke, segment=segment)
                         for segment in ((None,) if shot == 'direct' else range(4))]
               for far in (0, 1)}
        for shot in SHOTS
    }
    env = FullRailCurriculumEnv(*policy, catalog=[entries] * 4, training_steps=128)
    try:
        counts = Counter()
        for _ in range(64):
            _, info = env.reset()
            assert env.start_kind == 'scripted_possession'
            assert env.script.enabled and env.first_shot_speed is None
            x = env.script.side.position(env.physics.data.body('puck').xpos[:2])[0]
            segment = None if info['shot'] == 'direct' else round((x - .20) / .04)
            counts[info['learner_far'], info['shot'], segment] += 1
        for far in (False, True):
            assert counts[far, 'direct', None] == 8
            assert all(counts[far, shot, segment] == 3 for shot in SHOTS[1:] for segment in range(4))
    finally:
        env.close()

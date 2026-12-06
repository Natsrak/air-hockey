from collections import Counter

import numpy as np
import pytest

from decision_making.physics.air_hockey_physics import DEFAULT_MODEL_PATH
from decision_making.rl.evaluate import load_agent
from decision_making.rl.offense_curriculum import (
    ARMS, GoalForecast, OffenseCurriculumEnv, OffensivePossession, training_start,
)
from decision_making.rl.train_self_play import GOOD_PT
from decision_making.rl.two_mallet_table import TableSide


def test_distinct_setup_pays_only_when_a_fast_goal_bound_shot_follows():
    possession = OffensivePossession()
    pos = [.32, .40]
    release = possession.release
    assert release(0., pos, .9, .30, None, reachable=True, arm='setup_then_shot') == 0.
    assert release(.8, pos, .4, 3., None, reachable=True, arm='setup_then_shot') == 0.
    assert release(1.2, pos, .2, 4.5, 'left_bank', reachable=True, arm='setup_then_shot') == 7.
    assert possession.releases[-1]['setup']['incoming_speed'] == .9
    assert release(1.3, pos, 1., 4., 'direct', reachable=True, arm='setup_then_shot') == 0.
    possession.update(1.4, on_own_half=True, opponent_contact=True)
    assert release(1.5, pos, 1., 2.75, 'direct', reachable=True, arm='hard_shot') == 2.5


@pytest.mark.parametrize('now,own_half,opponent_contact', ((1.51, True, False),
                                                           (.5, False, False),
                                                           (.5, True, True)))
def test_setup_clears_on_expiration_or_lost_possession(now, own_half, opponent_contact):
    possession = OffensivePossession()
    pos = [.32, .40]
    possession.release(0., pos, .9, .3, None, reachable=True, arm='setup_then_shot')
    possession.update(now, on_own_half=own_half, opponent_contact=opponent_contact)
    assert possession.setup is None
    assert possession.release(now, pos, .2, 4., 'direct', reachable=True, arm='setup_then_shot') == 5.


@pytest.mark.parametrize('incoming,after,reachable', ((.4, .1, True), (.6, .34, True), (1., .30, False)))
def test_setup_requires_a_reachable_half_speed_reduction(incoming, after, reachable):
    possession = OffensivePossession()
    assert possession.release(0., [.32, .4], incoming, after, None,
                              reachable=reachable, arm='setup_then_shot') == 0.
    assert possession.setup is None


@pytest.mark.parametrize('opposite', (False, True))
def test_goal_forecast_classifies_mirrored_direct_single_bank_and_miss(opposite):
    forecast = GoalForecast(DEFAULT_MODEL_PATH)
    center = forecast.physics.model.geom('table').pos[:2]
    side = TableSide(center, opposite=opposite)
    try:
        def classify(xy, velocity):
            return forecast.classify(side.position(xy), side.velocity(velocity), side)

        assert classify((center[0], .4), (0., 2.5)) == 'direct'
        assert classify((.1050997617313059, .26645989272516396),
                        (-4.274749985336383, 3.9958357385339482)) == 'left_bank'
        assert classify((.14, .4), (0., 2.5)) is None
        assert forecast.calls == 3
        assert forecast.seconds > 0.
    finally:
        forecast.close()


def test_matched_possession_starts_and_control_reward_use_same_physics():
    model = GOOD_PT / 'CAMPAIGN_3.2/xy_selfplay185_task133_step000262144.pt'
    agent, config = load_agent(model)
    catalog = [{'direct': {side: [dict(stroke=dict(speed=.35, acceleration=5., backswing=.05),
                                      opening=[.32, .32], goal_x=.3282)]
                           for side in ('0', '1')}}] * 4
    envs = [OffenseCurriculumEnv(agent, config, catalog, training_steps=128, arm=arm) for arm in ARMS]
    try:
        for block in range(3):
            kinds = [training_start(config['seed'], idx)[1] for idx in range(8 * block, 8 * (block + 1))]
            assert Counter(kinds) == {None: 6, 'stationary': 1, 'moving': 1}
        for index in range(16):
            _, kind = training_start(config['seed'], index)
            samples = []
            for env in envs:
                obs, info = env.reset(options={'shot': 'direct'})
                samples.append(obs)
                if kind:
                    assert info['shot'] == f'possession_{kind}'
                    puck = env.physics.data.body('puck')
                    assert env.controller.side.position(puck.xpos[:2])[1] < env.mid_y
                    expected = (0., 0.) if kind == 'stationary' else (.15, .30)
                    assert expected[0] <= np.linalg.norm(puck.cvel[3:5]) <= expected[1]
                    assert env.script.enabled
            np.testing.assert_array_equal(samples[0], samples[1])
            np.testing.assert_array_equal(samples[0], samples[2])
        assert [env.speed_cap for env in envs] == [3., 0., 0.]
    finally:
        for env in envs:
            env.close()


@pytest.mark.parametrize('far', (False, True))
def test_forward_speed_caps_keep_original_timing_and_direction(far):
    from decision_making.rl.scripted_curriculum import Stroke
    from decision_making.rl.train_task533_speed_caps import CAPS

    model = GOOD_PT / 'CAMPAIGN_3.2/xy_selfplay185_task133_step000262144.pt'
    agent, config = load_agent(model)
    env = OffenseCurriculumEnv(agent, config, None, training_steps=128)
    try:
        env.reset(options=dict(learner_far=far, shot='direct', opening=(.32, .32), goal_x=.3282,
                               stroke=Stroke(.35, 5., .05)))
        if env.start_kind.startswith('possession'):
            env.reset(options=dict(learner_far=far, shot='direct', opening=(.32, .32), goal_x=.3282,
                                   stroke=Stroke(.35, 5., .05), learner_possession=None))
        mallet = env.physics.data.body(env.body).xpos[:2].copy()
        side = env.controller.side
        contact = mallet + side.velocity((0., env.contact_distance - .004))
        env.physics.set_puck_state(contact)
        assert any(i.dist < 0. and {i.geom1, i.geom2} == {env.mallet_geom, env.puck_geom}
                   for i in env.physics.data.contact)
        for cap in CAPS:
            env.speed_cap = cap
            for forward, fraction in ((-3., 0.), (1.5, 0.), (2.75, .5), (4., 1.), (5., 1.)):
                env.contact_active = env.pending_aim = env.pending_speed = False
                vx, vy = side.velocity((0., forward))
                state = env.physics.get_state()
                state.update(puck_vx=vx, puck_vy=vy)
                # Use off-goal aim to isolate the speed component from the separate aim reward.
                assert env.shaping(state) == 0.
                env.pending_aim = False
                assert env.shaping(state) == pytest.approx(cap * fraction)
                assert env.shaping(state) == 0.
    finally:
        env.close()


def test_speed_cap_sweep_matches_seeds_and_ranks_with_both_defense_limits():
    from decision_making.rl.train_task533_speed_caps import CAPS, SEEDS, qualifies, ranking_key, tasks

    assert [(cap, SEEDS[replicate]) for cap, replicate in
            tasks(dict(speed_caps=CAPS, training_seeds=SEEDS))] == [
        (cap, seed) for cap in CAPS for seed in SEEDS
    ]
    gate = dict(max_fastest_conceded=1, max_fastest_right_conceded=0)
    best = dict(goals=60, goal_differential=-10, median_forward_release_speed=.8, cap=4,
                seed=SEEDS[0], fastest_bank_conceded=1, fastest_right_conceded=0)
    better_speed_only = dict(best, goals=59, median_forward_release_speed=2.)
    failed_right = dict(best, goals=100, fastest_right_conceded=1)
    failed_total = dict(best, goals=100, fastest_bank_conceded=2)
    assert qualifies(best, gate)
    assert not qualifies(failed_right, gate)
    assert not qualifies(failed_total, gate)
    assert ranking_key(best) < ranking_key(better_speed_only)
    assert ranking_key(dict(best, median_forward_release_speed=1.)) < ranking_key(best)


def test_all_speed_caps_reuse_control_starts_and_base_reward():
    from decision_making.rl.train_task533_speed_caps import CAPS

    model = GOOD_PT / 'CAMPAIGN_3.2/xy_selfplay185_task133_step000262144.pt'
    agent, config = load_agent(model)
    catalog = [{'direct': {side: [dict(stroke=dict(speed=.35, acceleration=5., backswing=.05),
                                      opening=[.32, .32], goal_x=.3282)]
                           for side in ('0', '1')}}] * 4
    control = OffenseCurriculumEnv(agent, config, catalog, training_steps=128)
    variants = [OffenseCurriculumEnv(agent, config, catalog, training_steps=128, forward_speed_cap=cap)
                for cap in CAPS]
    try:
        for _ in range(8):
            obs, info = control.reset(options={'shot': 'direct'})
            for variant in variants:
                actual, meta = variant.reset(options={'shot': 'direct'})
                assert info == meta
                np.testing.assert_array_equal(actual, obs)
            observations = [env.step(np.zeros(2)) for env in (control, variants[0])]
            np.testing.assert_array_equal(observations[0][0], observations[1][0])
            assert observations[0][1:] == observations[1][1:]
        assert [variant.speed_cap for variant in variants] == list(CAPS)
    finally:
        control.close()
        for variant in variants:
            variant.close()

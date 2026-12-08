# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
import numpy as np
import pytest

from decision_making.cluster.experiments import read, write
from decision_making.rl.evaluate import load_agent
from decision_making.rl.human_opponent_pilot import AttackObserver
from decision_making.rl.human_scripted_mallet import REACTION_SECONDS
from decision_making.rl.scripted_curriculum import ScriptedRallyEnv, Stroke
from decision_making.rl.scripted_shot_calibration import controlled_attempt
from decision_making.rl.self_play_env import CornerSelfPlayEnv
from decision_making.rl.train_scripted import PARENT_IDS, SCREEN, parent_path, report_path, select
from decision_making.rl.train_human_scripted import FEEDS, ranking_key, tasks


@pytest.fixture(scope='module', params=PARENT_IDS)
def parent(request):
    return load_agent(parent_path(request.param))


def test_transferred_interface_reward_and_phase_boundary(parent):
    agent, config = parent
    env = ScriptedRallyEnv(agent, config, training_steps=32)
    options = dict(learner_far=False, shot='direct', stroke=Stroke(.35, 5., .05),
                   goal_x=.3282, opening=(.33, .32))
    try:
        observation, info = env.reset(seed=1, options=options)
        assert observation.shape == (8,)
        assert agent.predict(observation).shape == (2,)
        assert env.corner_rate == CornerSelfPlayEnv.corner_rate == .50
        assert env.stall_rate == env.terminal_stall_cost == 0.
        assert info['curriculum_phase'] == 0
        for stage in range(4):
            for _ in range(8):
                observation, _, terminated, truncated, info = env.step(agent.predict(observation))
            assert info['curriculum_phase'] == stage
            if stage < 3:
                assert (terminated, truncated, info['outcome']) == (False, True, 'curriculum_boundary')
                observation, _ = env.reset(seed=stage + 2, options=options)
        env.mallet_stall.seconds = 2.
        assert env.stalls()[0]
    finally:
        env.close()


def test_controlled_bank_speed_and_bounce_verified_on_both_ends(parent):
    agent, config = parent
    env = ScriptedRallyEnv(agent, config)
    try:
        rng = np.random.default_rng(461)
        for far in (False, True):
            for shot in ('left_bank', 'right_bank'):
                feed = controlled_attempt(env, rng, far, shot, region=1)
                assert 3. <= feed['launch_speed'] <= 4.
                assert feed['arrival_speed'] > 0.
                assert 0. < feed['first_bounce_y'] < env.flight.midfield
    finally:
        env.close()


def test_selection_enforces_each_frozen_parents_live_guardrail(tmp_path):
    for task, parent in enumerate(PARENT_IDS):
        write(report_path(tmp_path, 'baseline', task), dict(parent=parent, metrics={'live_goal_difference': .1}))
    for task, (parent, recipe, replicate) in enumerate(SCREEN):
        eligible = parent == 133 and recipe in (1, 2, 3)
        goal_difference = .2 if eligible else .05
        concession_rate = {0: .01, 1: .2, 2: .2}.get(recipe, .3)
        write(report_path(tmp_path, 'screen', task), dict(
            parent=parent, recipe=recipe,
            metrics=dict(live_goal_difference=goal_difference, fast_bank_concession_rate=concession_rate),
        ))
    select(tmp_path)
    result = read(tmp_path / 'selection.json')
    assert result['133']['selected'] == 1
    assert result['185']['selected'] is None


@pytest.mark.parametrize('far', (False, True))
def test_human_mallet_reacts_late_and_strikes_reproducibly(parent, far):
    agent, config = parent
    env = ScriptedRallyEnv(agent, config, opponent='human')
    stroke = Stroke(.7, 9., .10)
    options = dict(learner_far=far, shot='direct', stroke=stroke, goal_x=.3282,
                   opening=(.33, .32), defender=False)

    def trace():
        env.reset(seed=512, options=options)
        script = env.script
        body = 'mallet' if far else 'opponent'
        learner = 'opponent' if far else 'mallet'
        assert env.physics.model.actuator(f'{body}_x_target').gainprm[0] == 0.
        assert env.physics.model.actuator(f'{learner}_x_target').gainprm[0] > 0.
        assert REACTION_SECONDS[0] <= script.delay <= REACTION_SECONDS[1]
        states = []
        for _ in range(100):
            before = env.physics.data.time
            env.step(np.zeros(2))
            force = np.linalg.norm(env.physics.data.qfrc_applied[script.drive_dofs])
            assert force <= script.mass * stroke.acceleration + 1e-10
            assert script.position()[1] < env.flight.midfield
            if before + env.frame_skip * env.table.dt < script.delay:
                assert script.mode == 'wait'
                assert force == pytest.approx(0.)
            states.append((*script.position(), *env.physics.data.body('puck').xpos[:2]))
            if env.first_shot_speed is not None:
                assert env.opening_hit
                return np.array(states), env.first_shot_speed
        pytest.fail('The human-side mallet never physically struck the puck')

    try:
        first, first_speed = trace()
        second, second_speed = trace()
        np.testing.assert_array_equal(first, second)
        assert first_speed == second_speed
    finally:
        env.close()


def test_aggressive_bank_feed_and_post_opening_meter(parent):
    agent, config = parent
    env = ScriptedRallyEnv(agent, config, opponent='aggressive_human')
    meter = AttackObserver(env.tables[0].physics.model_path)
    try:
        speed_range = (3.5, 4.25)
        feed = controlled_attempt(env, np.random.default_rng(402), True, 'right_bank',
                                  region=1, arrival_range=speed_range)
        assert speed_range[0] <= feed['arrival_speed'] <= speed_range[1]
        assert env.flight.early_bank('right_bank')
        side = env.script.side
        meter.reset(side, env.table.dt)
        center = (env.mid_x, .4)
        velocity = (0., 2.)
        meter.record(side.position(center), side.velocity(velocity), True, False)
        meter.record(side.position(center), side.velocity(velocity), False, True)
        meter.record(side.position(center), side.velocity(velocity), True, True)
        assert (meter.openings, meter.attempts) == (1, 1)
        assert meter.seconds == pytest.approx(2 * env.table.dt)
    finally:
        meter.close()
        env.close()


def test_aggressive_campaign_array_sizes_and_metric_order():
    spec = dict(smoke=False)
    assert len(tasks(spec, screening=True)) == 72
    assert len(tasks(spec, screening=False)) == 9
    assert len(FEEDS) == 16
    metrics = [dict(goal_differential=g, median_outgoing_speed=s, rejection_rate=r)
               for g, s, r in ((1, 1.2, .05), (1, 1.1, 0.), (1, 1.2, .06), (0, 2., 0.))]
    assert sorted(metrics, key=ranking_key) == [metrics[0], metrics[2], metrics[1], metrics[3]]


def test_jonah_bank_rewards_on_both_ends(parent):
    from decision_making.rl.scripted_curriculum import BankCurriculumEnv

    agent, config = parent
    env = BankCurriculumEnv(agent, config)
    try:
        for far in (False, True):
            env.reset(seed=55, options=dict(learner_far=far, shot='direct', stroke=Stroke(.35, 5., .05),
                                            opening=(.32, .32), goal_x=.3282))
            env.pending_aim = env.pending_speed = True
            local = (sum(env.goal_mouth) / 2, env.mid_y)
            x, y = env.controller.side.position(local)
            vx, vy = env.controller.side.velocity((0., 2.75))
            state = dict(puck_x=x, puck_y=y, puck_vx=vx, puck_vy=vy,
                         **{f'{env.body}_x': .32, f'{env.body}_y': .3})
            assert env.shaping(state) == pytest.approx(3.5)
            assert env.shaping(state) == pytest.approx(0.)
            env.mallet_stall.seconds = 5.
            assert env.stalls() == (False, False)
            env.table.steps = round(15 / env.table.dt) - 1
            _, outcome = env.advance(np.zeros(2))
            assert outcome == 'timeout'
    finally:
        env.close()


def test_jonah_bank_schedule_and_boundaries():
    from collections import Counter
    from decision_making.rl.human_opponent_pilot import in_arrival_band
    from decision_making.rl.scripted_curriculum import BANK_MIXTURES
    from decision_making.rl.train_jonah_banks import BANDS, FEED_CELLS, SEEDS, tasks
    from decision_making.rl.train_scripted import evaluation_schedule

    assert len(tasks(dict(smoke=False), screening=True)) == 72
    assert len(tasks(dict(smoke=False), screening=False)) == 9
    assert len(FEED_CELLS) == 32
    for i, edge in enumerate((2., 2.75, 3.5)):
        assert not in_arrival_band(edge, BANDS[i])
        assert in_arrival_band(edge, BANDS[i + 1])
    assert in_arrival_band(4.25, BANDS[-1])
    spec = dict(seeds=SEEDS, live_per_phase=dict(held_out=150), mixtures=BANK_MIXTURES)
    schedule = evaluation_schedule(spec, [], 'held_out')
    for phase in range(4):
        counts = Counter(option['shot'] for level, _, option, _ in schedule if phase == level)
        assert counts == {'direct': 38, 'left_bank': 56, 'right_bank': 56}

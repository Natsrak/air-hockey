# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Task 185 starts, stall attribution, and shared viewer/reinforcement learning rules."""
from collections import Counter
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from decision_making.rl.corner_starts import SPEED_BANDS, START_TYPES
from decision_making.rl.rollout_buffer import RolloutBuffer
from decision_making.rl.self_play_env import CornerSelfPlayEnv
from decision_making.rl.train_ppo import DEFAULT_CONFIG, collect_rollout, load_config, make_env
from decision_making.rl.train_self_play import FOLLOWUP, rally_schedule
from decision_making.rl import train_self_play
from decision_making.visualization.interactive_puck import (
    LiveTrainingTable, TableView, rink_pointer, self_play_viewports,
)


class Policy:
    def predict(self, _obs):
        return np.array([0., -.5])


@pytest.fixture
def rally():
    config = load_config(DEFAULT_CONFIG.parent / 'interception_2d.json')
    env = CornerSelfPlayEnv(Policy(), config, Policy(), config)
    try:
        yield env
    finally:
        env.close()


def test_task185_uses_one_opponent_and_paired_evaluation_mix():
    assert len(FOLLOWUP.tasks) == 192
    assert {task['opponent'] for task in FOLLOWUP.tasks} == {185}
    assert set(Counter(task['recipe'] for task in FOLLOWUP.tasks).values()) == {24}
    for repeats in (20, 120):
        schedule = list(rally_schedule(123, repeats, FOLLOWUP))
        near, far = schedule[:2*repeats], schedule[2*repeats:]
        assert [(seed, row['start']) for seed, row in near] == [(seed, row['start']) for seed, row in far]
        assert Counter(row['start'] for _, row in near) == {
            'serve': int(repeats * 1.30), 'side_rail': repeats // 4,
            'end_rail': repeats // 4, 'stationary_corner': repeats // 5,
        }


@pytest.mark.parametrize('candidate_rate, eligible', [(.25, False), (.30, False), (.20, True)])
def test_selection_requires_lower_learner_stall_rate(monkeypatch, candidate_rate, eligible):
    monkeypatch.setattr(train_self_play, 'rally_metrics',
                        lambda *args, **kwargs: {'learner_stall_rate': candidate_rate})
    monkeypatch.setattr(train_self_play, 'slow_contacts',
                        lambda *args, **kwargs: {kind: {'rate': 1.} for kind in ('slow', 'very_slow')})
    metrics = train_self_play.assess(None, None, {}, sweep=FOLLOWUP,
                                     baseline={'learner_stall_rate': .25})
    assert metrics['eligible'] is eligible


def test_corner_starts_are_legal_and_follow_wall_in_both_frames(rally):
    for kind, far, right, band in product(START_TYPES[1:], (False, True), (False, True), range(4)):
        _, info = rally.reset(seed=512, options=dict(start=kind, learner_far=far, corner_right=right, speed_band=band))
        assert info['start'] == kind
        state = rally.physics.get_state()
        x, y = rally.controller.side.position((state['puck_x'], state['puck_y']))
        vx, vy = rally.controller.side.velocity((state['puck_vx'], state['puck_vy']))
        wall_gap = rally.width - x if right else x
        radius = rally.physics.model.geom('puck_geom').size[0]
        assert not any(hit.dist < 0. and rally.puck_geom in (hit.geom1, hit.geom2)
                       for hit in rally.physics.data.contact)
        assert rally.physics.check_goal() is None
        if kind == 'stationary_corner':
            assert radius < wall_gap < .05 and y == pytest.approx(wall_gap)
            assert vx == vy == 0.
        elif kind == 'side_rail':
            assert wall_gap == pytest.approx(radius, abs=.0002)
            assert .10 < y < rally.mid_y and vx == 0. and vy < 0.
        else:
            assert y == pytest.approx(radius, abs=.0002)
            assert .10 < wall_gap < rally.mid_x and vy == 0. and (vx > 0.) == right
        if kind != 'stationary_corner':
            low, high = SPEED_BANDS[band]
            assert low <= np.hypot(vx, vy) < high


def test_stationary_puck_does_not_end_rally(rally):
    rally.reset(seed=1, options={'start': 'stationary_corner'})
    for _ in range(110):
        _, reward, terminated, truncated, info = rally.step(np.array([0., -.5]))
        assert not terminated and not truncated and info['outcome'] is None
    assert rally.physics.data.time > 2.


def test_random_wall_starts_avoid_the_corner_rail_nubs(rally):
    for seed, kind in product(range(128), ('side_rail', 'end_rail')):
        rally.reset(seed=seed, options=dict(start=kind, learner_far=bool(seed % 2),
                                           corner_right=bool((seed // 2) % 2)))
        assert not any(hit.dist < 0. and rally.puck_geom in (hit.geom1, hit.geom2)
                       for hit in rally.physics.data.contact)


def test_corner_starts_ignore_the_regular_serve_side(rally):
    for start, far, serve_far in product(START_TYPES[1:], (False, True), (False, True)):
        rally.reset(seed=8, options=dict(start=start, learner_far=far, serve_far=serve_far))
        puck_y = rally.physics.data.body('puck').xpos[1]
        assert (puck_y > rally.mid_y) == far


def test_ppo_retains_transition_and_bootstraps_an_opponent_stall(rally):
    obs, _ = rally.reset(seed=200, options={'learner_far': False})
    opponent_corner = (rally.width - .09, rally.length - .11)
    rally.physics.reset(puck_position=(rally.mid_x, rally.mid_y), opponent_position=opponent_corner)
    rally.table.opponent.motion.reset((.09, .11))
    rally.opponent_stall.anchor = opponent_corner
    rally.opponent_stall.seconds = 1.999
    action = np.zeros(2, dtype=np.float32)
    buffer = RolloutBuffer(1)
    agent = SimpleNamespace(buffer=buffer, store_transition=buffer.add, value=lambda _obs: .625,
                            action_select=lambda _obs: SimpleNamespace(
                                action=action, raw_action=action, log_prob=0., value=0.))
    _, _, _, completed = collect_rollout(agent, rally, obs, 0., 0, 1)
    transition = buffer.transitions[0]
    assert transition.truncated and not transition.terminated
    assert transition.reward == 0. and transition.next_value == .625
    assert completed[0]['outcome'] == 'opponent_stall'


@pytest.mark.parametrize('far', [False, True])
@pytest.mark.parametrize('ending', ['stall', 'opponent_stall', 'both', 'goal'])
def test_corner_stall_attribution_and_goal_precedence(rally, far, ending):
    rally.reset(seed=1, options={'learner_far': far, 'start': 'stationary_corner'})
    corner = (.09, .11)
    far_corner = (rally.width - corner[0], rally.length - corner[1])
    rally.physics.reset(puck_position=(rally.mid_x, rally.mid_y),
                        mallet_position=corner, opponent_position=far_corner)
    rally.table.robot.motion.reset(corner)
    rally.table.opponent.motion.reset(corner)
    rally.mallet_stall.anchor = corner
    rally.opponent_stall.anchor = corner if far else far_corner
    rally.mallet_stall.seconds = 1.999 if ending != 'opponent_stall' else 0.
    rally.opponent_stall.seconds = 1.999 if ending != 'stall' else 0.
    if ending == 'goal':
        y, speed = (-.026, -2.) if far else (rally.length + .026, 2.)
        rally.table.set_puck((rally.mid_x, y), (0., speed))
    _, reward, terminated, truncated, info = rally.step(np.zeros(2))
    if ending == 'opponent_stall':
        assert not terminated and truncated and info['outcome'] == 'opponent_stall'
        assert -.001 < reward <= 0.  # Ordinary corner shaping only.
    elif ending == 'goal':
        assert terminated and not truncated and info['outcome'] == 'scored'
        assert reward == pytest.approx(10., abs=.002)
    else:
        assert terminated and not truncated and info['outcome'] == 'stall'
        assert reward == pytest.approx(-7., abs=.002)


def test_viewer_uses_training_reset_and_can_hold_puck(rally):
    config = rally.tables[0].robot.env.training_config
    env, opponent_env = make_env(config), make_env(config)
    live = LiveTrainingTable(Policy(), env, 512, Policy(), opponent_env)
    try:
        for start in START_TYPES:
            live.reset(seed=512, start=start, learner_far=True)
            rally.reset(seed=512, options=dict(start=start, learner_far=True,
                                              serve_far=bool((live.env.episode_index - 1) // 2 % 2)))
            assert live.start == start and live.far
            np.testing.assert_array_equal(live.puck.position, rally.physics.data.body('puck').xpos[:2])
        live.reset(start='stationary_corner')
        assert live.far and live.puck.position[1] > rally.mid_y
        np.testing.assert_allclose(live.physics.model.geom('opponent_geom').rgba, live.learner_color)
        view = TableView(live.physics.model, live.puck)
        for window in ((420, 520), (760, 900)):
            for scale in (1, 2):
                framebuffer = tuple(scale * value for value in window)
                rink, _, _ = self_play_viewports(framebuffer, window)
                view.fit((rink.width, rink.height))
                xy = [rink.left + rink.width / 2, framebuffer[1] - rink.bottom - rink.height / 2]
                np.testing.assert_allclose(rink_pointer(view, np.asarray(xy) / scale, window,
                                                        framebuffer, rink), view.camera.lookat[:2])
        live.puck.press(live.puck.position, 0.)
        live.step()
        assert live.physics.data.time == 0.
    finally:
        live.env.close()
        env.close()
        opponent_env.close()

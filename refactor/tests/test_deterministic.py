from collections import deque
import math
from pathlib import Path
from time import monotonic

import pytest

from refactor.air_hockey_control.planner import (
    Candidate, Planner, PlanningTimeout, Play, Table, clears_puck, outgoing, predict, rank, stationary,
)
from refactor.air_hockey_control.runtime import Deterministic
from refactor.air_hockey_control.scoring import ScoreEvent, ScoreTrials


CONFIG = Path(__file__).resolve().parents[1] / 'refactor-intercept/deterministic.json'
RINK = dict(width_mm=660.4, length_mm=1348.74)


@pytest.fixture
def planner():
    config = Deterministic(CONFIG, RINK, False)
    return config.play(config.meta).planner


def test_provisional_geometry_blocks_powered_mode():
    with pytest.raises(ValueError, match='Confirm the physical deterministic geometry'):
        Deterministic(CONFIG, RINK, True)


def test_incoming_rank_and_strategy_fallback(planner):
    puck, mallet = (.33, .55, 0., -.7), (.33, .207, 0., 0.)
    direct = planner.choose(puck, mallet)
    assert direct.family == 'direct'
    assert direct == planner.choose(puck, mallet)
    planner.selector = lambda *args: 'left_bank'
    bank = planner.choose(puck, mallet)
    assert bank.family == 'left_bank'
    for selected in (direct, bank):
        move = selected.moves[0]
        assert move.duration == selected.contact_s
        assert math.dist(move.target, selected.puck_at_contact) == pytest.approx(planner.table.contact_radius)
        assert planner.preview(mallet, move.target, move.velocity, move.duration) is not None
    planner.selector = lambda *args: 'unavailable'
    assert planner.choose(puck, mallet) == direct
    assert planner.choose(puck, mallet, age=1.5) is None


def test_deadline_interrupts_search_and_center_goal_still_works(planner, monkeypatch):
    from refactor.air_hockey_control import planner as planner_module

    clock = iter((0., 0., 1.))
    monkeypatch.setattr(planner_module.time, 'monotonic', lambda: next(clock))
    with pytest.raises(PlanningTimeout):
        planner.choose((.33, .55, 0., -.7), (.33, .207, 0., 0.), deadline=.5)
    mallet = (.33, .207, 0., 0.)
    incoming = planner.choose((.33, .55, 0., -.7), mallet, center_only=True)
    stalled = planner.choose((.33, .43, 0., 0.), mallet, stalled=True, center_only=True)
    assert incoming.goal_x == stalled.goal_x == planner.goal_targets[0]
    assert len(stalled.moves) == 2
    assert any(stalled.moves[-1].velocity)


def test_bank_tie_uses_true_shortest_candidate():
    direct = Candidate('direct', (), .100, .2, (), None)
    left = direct._replace(family='left_bank', path_m=.1009)
    right = direct._replace(family='right_bank', path_m=.1011)
    assert rank([right, direct, left]) == left
    assert rank([right, direct]) == direct


def test_bank_projection_compensates_for_rail_restitution(planner):
    table = planner.table
    puck, goal = (.25, .35), .35
    vx, vy = outgoing(table, puck, goal, 'left_bank', 1.25)
    wall_x = table.puck_radius
    wall_y = puck[1] + (wall_x - puck[0]) * vy / vx
    assert table.rail_keepout < wall_y < table.length - table.rail_keepout
    assert wall_x + (table.length - wall_y) * (-vx * table.rail_restitution[0]) / vy == pytest.approx(goal)
    assert outgoing(table._replace(drag=2.), puck, goal, 'left_bank', 1.25) is None
    first, second, *_ = predict(table, (.13, .84, -.5, -.55), 1.2)
    assert first.at(first.end)[0][0] == pytest.approx(wall_x)
    assert second.velocity[0] == pytest.approx(-first.at(first.end)[1][0] * table.rail_restitution[0])


def test_motion_rejects_braking_past_boundary_and_early_contact(planner):
    assert planner.preview((.33, .45, 0., 0.), (.33, .62), (0., .8), .5) is None
    puck = (.33, .40)
    mallet = (.33, .26, 0., 0.)
    target = (.33, .52)
    c = planner.preview(mallet, target, (0., 0.), .7)
    assert c is not None
    assert not clears_puck(c, 0., .7, stationary(puck, .7), planner.table.contact_radius)


def test_goal_return_has_forward_mallet_speed_from_new_defensive_line(planner):
    mallet = (.33147, .100, 0., 0.)
    for puck in ((.33, .55, 0., -.7), (.33, .65, 0., -1.8)):
        shot = planner.choose(puck, mallet)
        assert shot.family == 'direct'
        assert shot.moves[-1].velocity[1] >= .20


def test_stalled_position_tolerates_velocity_jitter_and_retries_rejected_stage(planner):
    play = Play(planner)
    mallet = (.33, .100, 0., 0.)
    for frame in range(12):
        sign = -1 if frame % 2 else 1
        puck = (.33 + sign*.001, .43, sign*.095, 0.)
        play.observe(puck, frame*.02)
    now = .22
    assert play.is_stalled(now)
    candidate, index, contact_at = play.decide(puck, mallet, now, now, 0., 1.5, lambda _: False)
    assert index == 0 and contact_at is None
    assert candidate.moves[-1].velocity[1] > 0.
    play.sent(candidate, index, contact_at, now, puck, now)
    play.rejected()
    retry, _, _ = play.decide(puck, mallet, .24, .24, 0., 1.5, lambda _: False)
    assert retry.moves[0].target != candidate.moves[0].target
    play.observe((.35, .46, 0., .2), .26)
    assert not play.is_stalled(.26)


def test_stalled_stages_then_updates_strike_from_fresh_measurement(planner):
    play = Play(planner)
    puck, mallet = (.33, .43, 0., 0.), (.33, .207, 0., 0.)
    play.observe(puck, 0.)
    assert play.decide(puck, mallet, .19, .19, 0., 1.5, lambda _: True) is None
    candidate, index, contact = play.decide(puck, mallet, .21, .21, 0., 1.5, lambda _: True)
    assert len(candidate.moves) == 2 and index == 0 and contact is None
    play.sent(candidate, index, contact, .21, puck, .21)
    assert play.decide(puck, mallet, .22, .22, 0., 1.5, lambda _: False) is None
    slightly_moved = (.331, .431, 0., 0.)
    t = .23 + candidate.moves[0].duration
    play.observe(slightly_moved, t)
    refreshed, index, _ = play.decide(slightly_moved, (*candidate.moves[0].target, 0., 0.),
                                      t, t, 0., 1.5, lambda _: True)
    assert index == 1 and refreshed.puck_at_contact == slightly_moved[:2]
    assert refreshed.moves[index].target != candidate.moves[index].target
    moving = (.34, .435, .2, .2)
    play.observe(moving, t+.01)
    assert play.decide(moving, mallet, t+.01, t+.01, 0., 1.5, lambda _: True) is None


class ScoreSource:
    def __init__(self):
        self.events = deque()
        self.closed = False

    def poll(self):
        while self.events:
            yield self.events.popleft()

    def close(self):
        self.closed = True


def test_score_window_includes_goal_after_return_and_invalidates_reset():
    source = ScoreSource()
    outcomes = []
    score = ScoreTrials(source, lambda **fields: outcomes.append(fields['outcome']))
    start = monotonic()
    source.events.append(ScoreEvent(start, 'connected'))
    score.tick(start)
    score.start(start + 1)
    score.release(start + 2)
    source.events.append(ScoreEvent(start + 3, 'robot_goal'))
    score.tick(start + 5)
    score.start(start + 6)
    source.events.extend((ScoreEvent(start + 7, 'reset'), ScoreEvent(start + 8, 'opponent_goal')))
    score.release(start + 8)
    score.tick(start + 11)
    score.start(start + 12)
    score.release(start + 13)
    score.tick(start + 16)
    score.close()
    assert outcomes == ['goal_scored', 'unmeasured', 'no_goal']
    assert source.closed

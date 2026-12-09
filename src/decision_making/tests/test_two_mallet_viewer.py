# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Exercise shared physics, mirrored observations, and both pointer targets."""

import numpy as np
import pytest

from decision_making.rl.interception_2d_env import Interception2DEnv
from decision_making.visualization.interactive_puck import LiveTwoMalletTable


class RecordingPolicy:
    def __init__(self, action=(0., 0.)):
        self.observations = []
        self.action = np.array(action)

    def predict(self, observation):
        self.observations.append(observation)
        return self.action


def test_both_policies_observe_the_same_step_and_move_in_their_own_frame():
    near = RecordingPolicy((.6, .4))
    far = RecordingPolicy((.6, .4))
    env = Interception2DEnv(frame_skip=2)
    opponent_env = Interception2DEnv(frame_skip=2)
    live = LiveTwoMalletTable(near, env, 402, opponent_agent=far, opponent_env=opponent_env)
    live.table.set_puck(live.table.center + [.04, .10], [.1, -.5])
    for _ in range(20):
        live.step()
    near_obs, far_obs = np.array(near.observations), np.array(far.observations)
    assert near_obs.shape == far_obs.shape == (10, 8)
    np.testing.assert_allclose(far_obs[:, :2], 2 * live.table.center - near_obs[:, :2], atol=1e-7)
    np.testing.assert_allclose(far_obs[:, 2:4], -near_obs[:, 2:4], atol=1e-7)
    np.testing.assert_allclose(far_obs[:, 4:], near_obs[:, 4:], atol=1e-7)
    assert (near_obs[-1, 4:6] > near_obs[0, 4:6]).all()
    data = live.physics.data
    np.testing.assert_allclose(data.body('opponent').xpos[:2],
                               2 * live.table.center - data.body('mallet').xpos[:2], atol=1e-7)
    assert data.time == pytest.approx(20 * live.dt)


@pytest.mark.parametrize('release', [False, True], ids=['held_drag', 'release'])
def test_manual_mallet_hits_puck_and_mouse_can_switch_to_puck(release):
    env = Interception2DEnv()
    live = LiveTwoMalletTable(RecordingPolicy(), env, 402)
    assert live.drag is live.mallet
    start = live.mallet.position
    puck_start = start - [0., .16]
    live.table.set_puck(puck_start)
    live.mallet.press(start, 0.)
    live.mallet.move(start - [0., .06], .04)
    for _ in range(21):
        live.step()
    np.testing.assert_allclose(live.puck.position, puck_start)
    assert live.physics.get_state()['puck_vy'] == 0.
    target = start - [0., .13]
    if release:
        live.mallet.release(target, .08)
    else:
        live.mallet.move(target, .08)
    for _ in range(28):
        live.step()
    assert live.mallet.held is not release
    assert live.physics.get_state()['puck_vy'] < -.4
    assert live.mallet.position[1] >= live.mallet.limits[1, 0]

    live.toggle_drag()
    assert live.drag is live.puck
    position = live.puck.position
    live.drag.press(position, .1)
    live.drag.move(position + [.05, 0.], .14)
    live.drag.release(position + [.1, 0.], .18)
    np.testing.assert_allclose(live.puck.position, position + [.1, 0.])
    assert live.physics.get_state()['puck_vx'] > 0.
    live.toggle_drag()
    assert live.drag is live.mallet


@pytest.mark.parametrize('self_play', [False, True], ids=['manual_mallet', 'self_play'])
def test_goals_respawn_at_random_clear_positions(self_play):
    opponent = dict(opponent_agent=RecordingPolicy(), opponent_env=Interception2DEnv()) if self_play else {}
    live = LiveTwoMalletTable(RecordingPolicy(), Interception2DEnv(), 402, **opponent)
    x, middle = live.table.center
    table = live.physics.model.geom('table')
    spawns = []
    for goal_line, direction in [(0., -1), (2 * middle, 1)]:
        live.table.set_puck((x, goal_line - .01 * direction), (0., 2. * direction))
        for _ in range(12):
            live.step()
            if live.table.last_scorer:
                break
        position = live.puck.position
        assert np.all(table.size[:2] - abs(position - table.pos[:2]) >= .12 + live.puck.radius)
        for mallet in ('mallet', 'opponent'):
            center = live.physics.data.body(mallet).xpos[:2]
            radius = live.physics.model.geom(f'{mallet}_geom').size[0]
            assert np.linalg.norm(position - center) >= radius + live.puck.radius + .02
        if self_play:
            assert_slow_serve(live, -direction)
        else:
            assert live.physics.get_state()['puck_vy'] == 0.
        spawns.append(position)
    assert not np.allclose(*spawns)
    assert live.score == {'robot': 1, 'opponent': 1}


def assert_slow_serve(live, direction):
    state = live.physics.get_state()
    x, y, vx, vy = (state[f'puck_{key}'] for key in ('x', 'y', 'vx', 'vy'))
    middle = live.table.center[1]
    assert .22 <= (middle - y) * direction <= .34
    assert vy * direction > 0
    assert np.hypot(vx, vy) == pytest.approx(.16)
    end_y = middle * (1 + direction)
    projected_x = x + vx * (end_y - y) / vy
    goal = 'rail_end_pos' if direction > 0 else 'rail_end_neg'
    left, right = live.physics.goal_puck_center_bounds(goal)
    assert projected_x < left or projected_x > right


def test_self_play_stall_serve_respects_puck_control():
    live = LiveTwoMalletTable(RecordingPolicy(), Interception2DEnv(), 402,
                              opponent_agent=RecordingPolicy(), opponent_env=Interception2DEnv())
    assert live.drag is live.puck
    assert_slow_serve(live, -1.)
    position = live.puck.position
    live.drag.press(position, 0.)
    live.drag.move(position + [.1, 0.], .04)
    live.still_seconds = 3.
    live.step()
    np.testing.assert_allclose(live.puck.position, position + [.1, 0.])
    assert live.still_seconds == 0.
    live.drag.cancel()
    live.still_seconds = 3. - live.dt / 2
    live.step()
    assert_slow_serve(live, 1.)
    assert live.score == {'robot': 0, 'opponent': 0}

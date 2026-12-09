# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
from types import SimpleNamespace

import numpy as np
import pytest

from decision_making.cluster import return_shot_diagnostic as replay
from decision_making.cluster.return_near_miss_diagnostic import metrics


def test_captures_opening_wall_before_refire_without_changing_outcome(monkeypatch):
    class Environment:
        return_y = .68

        def __init__(self):
            self.refire_count = self.steps = 0
            self.physics = SimpleNamespace(_qpos={'puck_y': 0}, _dof={'puck_x':0,'puck_y':1},
                data=SimpleNamespace(qpos=[.6], qvel=np.array([.3, .4]), time=0.),
                goal_puck_center_bounds=lambda rail: (.25,.4), check_goal=lambda: None)

        def _advance(self):
            self.steps += 1
            data = self.physics.data
            data.time = self.steps / 10
            data.qpos[0] = 1.3 if self.steps > 1 else .7
            if self.steps == 2:
                data.qvel[:] = [0., -.2]
            return dict(time=data.time, puck_x=.45 if self.steps == 2 else .9,
                        puck_y=data.qpos[0], puck_vy=data.qvel[1])

        def _contact(self):
            return self.steps == 1

        def _back_wall_contact(self):
            return self.steps >= 2

    def episode(agent, env, seed, options):
        env._advance()
        env._advance()
        env.refire_count += 1
        env._advance()
        return 10., 3, True, False, dict(outcome='goal_scored', goals_scored=1,
                                         goals_conceded=0, command_count=3,
                                         rejected_commands=0, refire_count=1)

    monkeypatch.setattr(replay,'_episode',episode)
    env = Environment()
    result = replay.observe_opening(None,env,0,{},track_end_wall=True)
    wall = result.pop('opening_end_wall')
    assert wall == pytest.approx(dict(seconds=.2,x_m=.45,speed_m_s=.5,goal_distance_m=.05))
    assert result == replay.observe_opening(None,Environment(),0,{})
    assert result['first_refire_seconds'] == .2 and not result['opening_goal']
    assert '_advance' not in vars(env)


def test_near_miss_fraction_uses_only_unconverted_opening_returns():
    row = dict(opening_return_seconds=1., opening_goal=False, opening_end_wall=None)
    rows = [row, dict(row, opening_goal=True), dict(row, opening_return_seconds=None)]
    rows += [dict(row, opening_end_wall=dict(goal_distance_m=distance, speed_m_s=.5))
             for distance in (.100,.101)]
    result = metrics(rows)
    assert result['returns'] == 4 and result['unconverted'] == 3
    assert result['outcomes'] == dict(opening_goal=1,near_miss=1,wide_miss=1,no_end_wall=1)
    assert result['near_miss_fraction'] == 1/3

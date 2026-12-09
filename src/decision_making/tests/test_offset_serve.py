# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
import math

import numpy as np
import pytest

from decision_making.cluster.offset_serve import Approach, attempt, cases, fixed_timing
from decision_making.rl.match_2d_env import Match2DEnv


def test_geometry_and_fixed_stroke():
    env = Match2DEnv(action_mode='xy_velocity_time', command_interval_ms=20, vary_serves=True)
    try:
        rows = cases(env)
        assert len(rows) == 900
        for left, right in zip(rows[::2], rows[1::2]):
            assert left['puck'] == right['puck'] and left['paddle'] == right['paddle']
            assert left['defender'][0]+right['defender'][0] == pytest.approx(2*env.center_x)
            dx, dy = np.subtract(left['puck'], left['paddle'])
            assert math.degrees(math.atan2(dx, dy)) == pytest.approx(left['bearing'])
            assert math.hypot(dx, dy) == pytest.approx(.0642+left['gap_cm']/100)
        timing = fixed_timing(env, [r['paddle'] for r in rows[::18]])
        env.events = Approach(env)
        hit = attempt(None, env, rows[14], timing)
        miss = attempt(None, env, rows[16], timing)
        assert hit['contact'] and hit['crossing'] and hit['angle_deg'] is not None
        assert not miss['contact'] and miss['angle_deg'] is None
        assert abs(miss['approach_x']) < 1e-8
    finally:
        env.close()


def test_decision_pairs_keep_every_offset_attempt():
    from decision_making.cluster.offset_serve_report import metrics
    panel, baseline = [], []
    for _ in range(50):
        for _ in range(3):
            for bearing in (-1, 0, 1):
                for side in (1, -1):
                    hit = side==1 or bearing==0
                    panel.append(dict(approach_x=.01*bearing, goal=int(hit), contact=int(hit),
                                      angle_deg=10*side if hit else None))
                    baseline.append(dict(goal=0))
    draws = np.random.default_rng(0).integers(50, size=(100, 50))
    result = metrics(panel, baseline, draws)
    assert result['transferable']
    assert result['goals_pp'] == [50.,50.,50.]
    assert result['contact_pp'] == [-50.,-50.,-50.]
    assert result['paired_shots'] == 150 and result['angle_deg'] == [20.,20.,20.]
    assert not metrics(panel, panel, draws)['transferable']

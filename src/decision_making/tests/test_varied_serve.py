# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
import numpy as np

from decision_making.cluster.varied_serve import contact_delta
from decision_making.rl.match_2d_env import Match2DEnv


def test_varied_placement_preserves_practice_and_defender_rng():
    common = dict(vary_serves=True, action_mode='xy_velocity_time', command_interval_ms=20,
                  serve_curriculum=True, drill_schedule=dict(branch_step=256000, phase_steps=81920,
                                                             speeds=[0.]*3, start_probability=.75))
    control, treatment = [Match2DEnv(**common, practice_placement=dict(
        varied=varied, bearing_deg=35., max_gaps_m=[.05,.08,.12])) for varied in (False, True)]
    try:
        for env in (control, treatment):
            env.training_step = 501759
        for index in range(40):
            for env in (control, treatment):
                env.reset(seed=601 if index==0 else None)
            assert control.practice == treatment.practice
            if control.practice:
                a, b = control.practice_geometry, treatment.practice_geometry
                assert a['paddle_x'] == b['paddle_x'] and a['defender_x'] == b['defender_x']
                assert a['gap_m'] == .01 and a['bearing_deg'] == 0.
                assert .01 <= b['gap_m'] <= .12 and abs(b['bearing_deg']) <= 35.
    finally:
        control.close()
        treatment.close()


def test_primary_contact_uses_both_sides_with_all_defenders():
    a = np.zeros((50, 3, 3, 2), dtype=int)
    b = a.copy()
    b[:, 0, :, :] = 1
    b[:, 2, 0, 0] = 1
    b[:, 2, 2, :] = 1
    actual = contact_delta([dict(contact=int(x)) for x in a.flat], [dict(contact=int(x)) for x in b.flat])
    np.testing.assert_array_equal(actual, np.tile([.5, 1.], (50, 1)))

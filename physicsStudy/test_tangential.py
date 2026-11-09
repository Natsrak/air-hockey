"""Normal/tangential wall response, including ill-conditioned ratios."""
import unittest
import numpy as np
from study_analysis import tangential_metrics
from review_trials import measure_trial


class TangentialTests(unittest.TestCase):
    metadata = dict(table_width_mm=660.4, table_length_mm=1348.74, puck_radius_mm=28)

    def bounce(self, wall='top', vt_in=.2, vt_out=.1):
        rows = []
        for i, t in enumerate(np.arange(0, .8, .01)):
            tau = t-.4
            normal = .028+(-tau if tau <= 0 else .8*tau)
            tangent = (.6 if wall in ('top', 'bottom') else .3)+(vt_in if tau <= 0 else vt_out)*tau
            if wall in ('bottom', 'right'):
                normal = (self.metadata['table_width_mm'] if wall == 'bottom' else self.metadata['table_length_mm'])/1000-normal
            x, y = (normal, tangent) if wall in ('top', 'bottom') else (tangent, normal)
            rows.append(dict(frame=str(i+1), t_s=str(t), status='ok', segment='0', x_mm=str(x*1000), y_mm=str(y*1000)))
        return measure_trial(rows, 1, 80, self.metadata, wall=wall)

    def test_all_four_walls_use_correct_tangential_axis(self):
        for wall in ('top', 'bottom', 'left', 'right'):
            with self.subTest(wall=wall):
                result = self.bounce(wall)
                self.assertEqual(result['status'], 'accepted', result)
                self.assertAlmostEqual(result['normal_restitution'], .8, places=6)
                self.assertAlmostEqual(result['tangential_coefficient'], .5, places=6)
                self.assertEqual(result['tangential_axis'], 'y' if wall in ('top', 'bottom') else 'x')
                self.assertAlmostEqual(result['tangential_velocity_change_m_s'], -.1, places=6)
                self.assertAlmostEqual(result['translational_energy_loss_fraction'], 1-(.8**2+.1**2)/(1+.2**2), places=6)

    def test_smooth_wall_keeps_tangential_velocity(self):
        result = self.bounce(vt_in=.2, vt_out=.2)
        self.assertAlmostEqual(result['tangential_coefficient'], 1, places=6)
        self.assertAlmostEqual(result['tangential_velocity_change_m_s'], 0, places=6)

    def test_tangential_reversal_keeps_negative_sign(self):
        result = self.bounce(vt_in=-.2, vt_out=.1)
        self.assertAlmostEqual(result['tangential_coefficient'], -.5, places=6)

    def test_head_on_does_not_reject_normal_measurement(self):
        result = self.bounce(vt_in=0, vt_out=.02)
        self.assertEqual(result['status'], 'accepted')
        self.assertAlmostEqual(result['normal_restitution'], .8, places=6)
        self.assertIsNone(result['tangential_coefficient'])
        self.assertEqual(result['tangential_coefficient_status'], 'incoming_tangential_too_small')
        self.assertAlmostEqual(result['tangential_velocity_change_m_s'], .02, places=6)

    def test_fit_uncertainty_raises_denominator_threshold(self):
        result = tangential_metrics(.1, .05, .04, .01)
        self.assertAlmostEqual(result['tangential_min_incoming_m_s'], .12)
        self.assertIsNone(result['tangential_coefficient'])

    def test_zero_outgoing_has_finite_standard_error(self):
        result = tangential_metrics(.2, 0, .01, .02)
        self.assertEqual(result['tangential_coefficient'], 0)
        self.assertAlmostEqual(result['tangential_coefficient_fit_se'], .1)

    def test_old_vectors_do_not_invent_uncertainty(self):
        result = tangential_metrics(.2, .1)
        self.assertAlmostEqual(result['tangential_coefficient'], .5)
        self.assertIsNone(result['tangential_coefficient_fit_se'])
        self.assertEqual(result['tangential_coefficient_status'], 'ok_fit_se_unavailable')


if __name__ == '__main__':
    unittest.main()

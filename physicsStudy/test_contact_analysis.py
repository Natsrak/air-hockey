"""Ground-truth manual paddle and corner impacts (no cameras or motors)."""
import unittest
import numpy as np
from contact_analysis import measure_contact


class ContactTests(unittest.TestCase):
    metadata = dict(table_width_mm=660.4, table_length_mm=1348.74, puck_radius_mm=28)

    def paddle(self, moving=False):
        rows, centers = [], {}
        for i, t in enumerate(np.arange(0, .81, .01)):
            tau = t-.4
            x = .3+(-tau if tau <= 0 else (1.16 if moving else .8)*tau)
            rows.append(dict(frame=str(i+1), t_s=t, status='ok', segment='0', x_mm=x*1000, y_mm=600))
            centers[str(i+1)] = dict(x_mm=(.2225+(.2*tau if moving else 0))*1000, y_mm=600)
        settings = dict(collision='paddle', paddle_mode='moving' if moving else 'stationary', paddle_radius_mm=49.5)
        return rows, centers, settings

    def test_stationary_paddle(self):
        rows, centers, settings = self.paddle()
        result = measure_contact(rows, 1, 81, 41, self.metadata, settings, {'41': centers['41']})
        self.assertEqual(result['status'], 'accepted', result)
        self.assertAlmostEqual(result['normal_restitution'], .8, places=6)
        self.assertAlmostEqual(result['normal_x'], 1, places=6)

    def test_moving_paddle_uses_relative_velocity(self):
        rows, centers, settings = self.paddle(moving=True)
        result = measure_contact(rows, 1, 81, 41, self.metadata, settings, centers)
        self.assertEqual(result['status'], 'accepted', result)
        self.assertAlmostEqual(result['normal_restitution'], .8, places=6)
        self.assertAlmostEqual(result['paddle_vx_in_m_s'], .2, places=6)
        self.assertGreater(result['speed_out_m_s'], result['speed_in_m_s'])
        self.assertLess(result['translational_energy_loss_fraction'], 0)

    def test_missing_paddle_marks_rejected(self):
        rows, _, settings = self.paddle(moving=True)
        self.assertEqual(measure_contact(rows, 1, 81, 41, self.metadata, settings)['status'], 'rejected')

    def test_wrong_contact_geometry_rejected(self):
        rows, centers, settings = self.paddle()
        centers['41']['x_mm'] = 600
        self.assertEqual(measure_contact(rows, 1, 81, 41, self.metadata, settings, {'41': centers['41']})['status'], 'rejected')

    def test_corner_combined_does_not_invent_restitution(self):
        rows = []
        for i, t in enumerate(np.arange(0, .81, .01)):
            tau = t-.4
            p = np.array([.028, .028])+np.array([-1, -1] if tau <= 0 else [.8, .6])*tau
            rows.append(dict(frame=str(i+1), t_s=t, status='ok', segment='0', x_mm=p[0]*1000, y_mm=p[1]*1000))
        settings = dict(collision='corner', corner='top-left')
        result = measure_contact(rows, 1, 81, 41, self.metadata, settings)
        self.assertEqual(result['status'], 'accepted', result)
        self.assertIsNone(result['normal_restitution'])
        self.assertAlmostEqual(result['translational_energy_loss_fraction'], .5, places=6)
        settings['normal'] = [1, 1]
        result = measure_contact(rows, 1, 81, 41, self.metadata, settings)
        self.assertAlmostEqual(result['normal_restitution'], .7, places=6)

    def test_velocity_change_finds_impact_without_i(self):
        rows, centers, settings = self.paddle()
        result = measure_contact(rows, 1, 81, None, self.metadata, settings, centers)
        self.assertEqual(result['status'], 'accepted', result)
        self.assertEqual(result['impact_method'], 'velocity_change')
        self.assertAlmostEqual(result['normal_restitution'], .8, places=6)


if __name__ == '__main__':
    unittest.main()

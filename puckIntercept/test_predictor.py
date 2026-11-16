import math
import unittest
from puckIntercept.predictor import Predictor, minimum_duration


class PredictionTests(unittest.TestCase):
    def predictor(self):
        return Predictor(674.37, 207.645, 135.128, 525.272)

    def test_crossing_velocity_time_and_target(self):
        p = self.predictor()
        self.assertIsNone(p.update(10, (300, 700)))
        self.assertIsNone(p.update(10.02, (302, 680)))
        result = p.update(10.04, (304, 660))
        self.assertAlmostEqual(result['vx_mm_s'], 100)
        self.assertAlmostEqual(result['vy_mm_s'], -1000)
        self.assertAlmostEqual(result['crossing_x_mm'], 349.2355)
        self.assertAlmostEqual(result['arrival_monotonic_s'], 10.492355)
        self.assertFalse(result['outside_workspace'])
        self.assertIsNone(p.update(10.06, (306, 640)))

    def test_away_from_goal_does_not_trigger(self):
        p = self.predictor()
        for t, y in [(1, 650), (1.02, 670), (1.04, 690)]:
            self.assertIsNone(p.update(t, (300, y)))

    def test_loss_gap_and_nonmonotonic_reset(self):
        for bad_t, xy in [(1.03, None), (1.5, (300, 660)), (.9, (300, 660)), (1.03, (math.nan, 660))]:
            p = self.predictor()
            p.update(1, (300, 710))
            p.update(1.02, (300, 690))
            self.assertIsNone(p.update(bad_t, xy))
            self.assertIsNone(p.update(1.52, (300, 640)))

    def test_outside_workspace_clamps_but_reports_miss(self):
        p = self.predictor()
        p.update(1, (480, 710))
        p.update(1.02, (500, 690))
        result = p.update(1.04, (520, 670))
        self.assertTrue(result['outside_workspace'])
        self.assertEqual(result['target_x_mm'], 525.272)

    def test_exact_center_line_triggers_once(self):
        p = self.predictor()
        p.update(1, (300, 700))
        p.update(1.02, (300, 690))
        self.assertIsNotNone(p.update(1.04, (300, 674.37)))
        self.assertIsNone(p.update(1.06, (300, 650)))

    def test_first_frame_after_crossing_uses_straddling_pair(self):
        p = self.predictor()
        self.assertIsNone(p.update(1, (300, 680)))
        result = p.update(1.01, (302, 670))
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result['vx_mm_s'], 200)
        self.assertAlmostEqual(result['vy_mm_s'], -1000)
        self.assertIsNone(p.update(1.02, (304, 660)))

    def test_corexy_cubic_limits(self):
        # For a cubic rest-to-rest: max velocity=1.5D/T, max accel=6D/T².
        duration = minimum_duration(100, 50, 300, 3000)
        self.assertAlmostEqual(duration, .75)
        for motor_distance in (150, 50):
            self.assertLessEqual(1.5*motor_distance/duration, 300)
            self.assertLessEqual(6*motor_distance/duration**2, 3000)
        self.assertEqual(minimum_duration(0, 0, 300, 3000), 0)
        with self.assertRaises(ValueError):
            minimum_duration(100, 0, 0, 3000)

    def test_workspace_allows_target_outside_dot_span(self):
        p = Predictor(674.37, 207.645, 59.864, 603.076)
        p.update(1, (100, 690))
        result = p.update(1.02, (100, 670))
        self.assertEqual(result['target_x_mm'], 100)
        self.assertFalse(result['outside_workspace'])

    def test_center_jitter_does_not_retrigger_but_new_trial_does(self):
        p = self.predictor()
        p.update(1, (300, 690))
        self.assertIsNotNone(p.update(1.02, (300, 670)))
        for t, y in [(1.04, 675), (1.06, 673), (1.08, 676), (1.10, 672)]:
            self.assertIsNone(p.update(t, (300, y)))
        self.assertIsNone(p.update(4, (300, 690)))
        self.assertIsNotNone(p.update(4.02, (300, 670)))

    def test_impossible_jump_does_not_make_crossing(self):
        p = self.predictor()
        p.update(1, (150, 690))
        self.assertIsNone(p.update(1.01, (500, 670)))

    def test_inconsistent_fit_rejects_crossing(self):
        p = self.predictor()
        p.update(1, (300, 710))
        p.update(1.02, (340, 690))
        self.assertIsNone(p.update(1.04, (300, 670)))

    def test_completed_trial_reset_requires_new_approach(self):
        p = self.predictor()
        p.update(1, (300, 690))
        self.assertIsNotNone(p.update(1.02, (300, 670)))
        p.reset()
        self.assertIsNone(p.update(1.04, (300, 660)))
        self.assertIsNone(p.update(1.06, (300, 650)))
        self.assertIsNone(p.update(2, (320, 690)))
        self.assertIsNotNone(p.update(2.02, (320, 670)))

    def test_axis_limit_extends_y_arrival_prediction(self):
        from puckIntercept.predictor import minimum_duration
        import math
        self.assertAlmostEqual(minimum_duration(0, 50, 1500, 11000, 11000, 7000), math.sqrt(300/7000))
        self.assertAlmostEqual(minimum_duration(50, 0, 1500, 11000, 11000, 7000), math.sqrt(300/11000))
        self.assertAlmostEqual(minimum_duration(50, 50, 1500, 11000, 11000, 7000), math.sqrt(600/11000))


if __name__ == '__main__':
    unittest.main()

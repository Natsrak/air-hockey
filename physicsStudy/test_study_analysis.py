"""Ground-truth checks independent of the estimator's polynomial implementation."""
import csv
from pathlib import Path
import tempfile
import unittest
import numpy as np
from study_analysis import analyze, fit_motion, load_samples


class StudyTests(unittest.TestCase):
    def test_oblique_bounce(self):
        t = np.arange(0, .8, .01)
        # Hit the far Y wall at t=.4; tangential velocity remains unchanged.
        p = np.column_stack([.25+.1*t, np.where(t <= .4, .92+t, 1.32-.8*(t-.4))])
        events, _, _ = analyze([np.column_stack([t, p])], .66, 1.35, .03)
        self.assertEqual(len(events), 1)
        e = events[0]
        self.assertEqual(e['wall'], 'y_max')
        self.assertAlmostEqual(e['normal_restitution'], .8, places=6)
        self.assertAlmostEqual(e['t_s'], .4, places=6)
        self.assertAlmostEqual(e['translational_energy_loss_fraction'], 1-(.8**2+.1**2)/(1+.1**2), places=6)

    def test_multiple_rapid_trials(self):
        groups = []
        for start in [0, 1, 2]:
            t = np.arange(0, .8, .01)
            y = np.where(t <= .4, .92+t, 1.32-.8*(t-.4))
            groups.append(np.column_stack([t+start, np.full(len(t), .3), y]))
        events, _, _ = analyze(groups, .66, 1.35, .03)
        self.assertEqual(len(events), 3)

    def test_continuous_track_multiple_walls(self):
        t = np.arange(0, 4, .01)
        y = .03+1.29-np.abs(np.mod(t, 2.58)-1.29)
        group = np.column_stack([t, np.full(len(t), .3), y])
        events, _, _ = analyze([group], .66, 1.35, .03)
        self.assertEqual([e['wall'] for e in events], ['y_max', 'y_min', 'y_max'])
        for event in events:
            self.assertAlmostEqual(event['normal_restitution'], 1, places=6)

    def test_corner_rejected(self):
        t = np.arange(0, .8, .01)
        y = np.where(t <= .4, .92+t, 1.32-.8*(t-.4))
        events, _, _ = analyze([np.column_stack([t, np.full(len(t), .04), y])], .66, 1.35, .03)
        self.assertEqual(events, [])

    def test_no_false_bounce_in_interior(self):
        t = np.arange(0, .8, .01)
        y = np.where(t <= .4, .2+t, .6-.8*(t-.4))
        events, _, _ = analyze([np.column_stack([t, np.full(len(t), .3), y])], .66, 1.35, .03)
        self.assertEqual(events, [])

    def test_constant_deceleration(self):
        t = np.arange(0, .8, .01)
        p = np.column_stack([np.full(len(t), .3), .15+.7*t-.5*.2*t*t])
        _, slides, _ = analyze([np.column_stack([t, p])], .66, 1.35, .03)
        self.assertEqual(len(slides), 1)
        self.assertAlmostEqual(slides[0]['deceleration_m_s2'], .2, places=6)
        self.assertAlmostEqual(slides[0]['effective_mu'], .2/9.80665, places=6)

    def test_missing_frames_and_segments_split(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'positions.csv'
            with path.open('w') as f:
                writer = csv.writer(f)
                writer.writerow(['t_s', 'status', 'segment', 'x_mm', 'y_mm'])
                writer.writerows([[0, 'ok', 0, 100, 100], [.01, 'missing', 1, '', ''],
                                  [.02, 'ok', 1, 100, 110], [.03, 'ok', 2, 100, 120]])
            self.assertEqual(len(load_samples(path)), 3)

    def test_noisy_fit_and_constant_speed(self):
        rng = np.random.RandomState(459)
        t = np.arange(0, .8, .01)
        p = np.column_stack([np.full(len(t), .3), .15+.7*t])
        fit = fit_motion(t, p+rng.normal(0, .0003, p.shape), degree=2)
        self.assertLess(np.linalg.norm(fit['acceleration']), .02)
        self.assertGreater(fit['acceleration_se'][1], 0)


if __name__ == '__main__':
    unittest.main()

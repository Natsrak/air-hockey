"""Known signed velocities and clean manual trial selection."""
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch
import subprocess
import numpy as np
from review_trials import measure_trial, choose_name, find_plot_python


class ManualTrialTests(unittest.TestCase):
    metadata = dict(table_width_mm=660.4, table_length_mm=1348.74, puck_radius_mm=28)

    def rows(self, axis=0, moving=True):
        rows = []
        for i, t in enumerate(np.arange(0, .8, .01)):
            normal = .028+(.4-t if t <= .4 else .8*(t-.4)) if moving else .3
            position = [normal, .6+.1*t] if axis == 0 else [.3+.1*t, normal]
            rows.append(dict(frame=str(i+1), t_s=str(t), status='ok', segment='0',
                             x_mm=str(position[0]*1000), y_mm=str(position[1]*1000)))
        return rows

    def test_negative_incoming_positive_outgoing(self):
        result = measure_trial(self.rows(), 1, 80, self.metadata)
        self.assertEqual(result['status'], 'accepted')
        self.assertAlmostEqual(result['incoming_minus_vx_m_s'], 1, places=6)
        self.assertAlmostEqual(result['outgoing_plus_vx_m_s'], .8, places=6)
        self.assertAlmostEqual(result['normal_restitution'], .8, places=6)
        self.assertAlmostEqual(result['translational_energy_loss_fraction'], 1-(.64+.01)/(1+.01), places=6)

    def test_incomplete_interval_rejected(self):
        self.assertEqual(measure_trial(self.rows(), 1, 35, self.metadata)['status'], 'rejected')

    def test_stationary_not_a_trial(self):
        self.assertEqual(measure_trial(self.rows(moving=False), 1, 80, self.metadata)['status'], 'rejected')

    def test_wrong_wall_rejected(self):
        result = measure_trial(self.rows(axis=1), 1, 80, self.metadata)
        self.assertEqual(result['status'], 'rejected')
        self.assertIn('top', result['reason'])

    def test_other_three_walls(self):
        for wall, axis in [('bottom', 0), ('left', 1), ('right', 1)]:
            rows = self.rows(axis=axis)
            if wall in ('bottom', 'right'):
                key = 'x_mm' if axis == 0 else 'y_mm'
                limit = self.metadata['table_width_mm' if axis == 0 else 'table_length_mm']
                for row in rows:
                    row[key] = str(limit-float(row[key]))
            result = measure_trial(rows, 1, 80, self.metadata, wall=wall)
            self.assertEqual(result['status'], 'accepted', result)
            self.assertAlmostEqual(result['normal_restitution'], .8, places=6)
            self.assertAlmostEqual(result['incoming_normal_m_s'], 1, places=6)
            self.assertAlmostEqual(result['outgoing_normal_m_s'], .8, places=6)

    def test_plot_python_skips_incompatible_interpreter(self):
        def probe(command, **kwargs):
            return subprocess.CompletedProcess(command, 0 if command[0] == '/usr/local/bin/python3' else 1)
        with patch('review_trials.sys.executable', '/broken/python3'), \
             patch('review_trials.shutil.which', side_effect=lambda candidate: candidate), \
             patch('review_trials.subprocess.run', side_effect=probe):
            self.assertEqual(find_plot_python(), '/usr/local/bin/python3')
            with self.assertRaises(ValueError):
                find_plot_python('/broken/python3')

    def test_names_increment_and_protect_existing_results(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            self.assertEqual(choose_name(directory, 'top'), 'trial1_top')
            (directory/'trial1_top.csv').touch()
            (directory/'trial2_bottom.png').touch()
            self.assertEqual(choose_name(directory, 'left'), 'trial3_left')
            self.assertEqual(choose_name(directory, 'top', 'my_test'), 'my_test')
            with self.assertRaises(ValueError):
                choose_name(directory, 'top', '../escape')
            with self.assertRaises(ValueError):
                choose_name(directory, 'top', 'trial1_top')
            self.assertEqual(choose_name(directory, 'top', previous='trial1_top'), 'trial1_top')

    def test_occluded_impact_not_bridged(self):
        rows = self.rows()
        for row in rows[35:45]:
            row['status'] = 'missing'
        self.assertEqual(measure_trial(rows, 1, 80, self.metadata)['status'], 'rejected')


if __name__ == '__main__':
    unittest.main()

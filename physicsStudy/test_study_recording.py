"""Verify offline decoding preserves capture timing and missing-frame boundaries."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from process_study import main, puck_sized_candidates
from nano.vision import analyze_red


class RecordingTests(unittest.TestCase):
    def test_red_puck_and_larger_paddle_are_separated_by_physical_size(self):
        image = np.zeros((400, 600, 3), np.uint8)
        cv2.circle(image, (150, 150), 28, (0, 0, 255), -1)
        cv2.circle(image, (400, 150), 50, (0, 0, 255), -1)
        contours, _ = analyze_red(image)
        accepted = [c for c in contours if c['accepted']]
        self.assertEqual(len(accepted), 2)
        selected = puck_sized_candidates(accepted, np.eye(3), 28)
        self.assertEqual(len(selected), 1)
        self.assertAlmostEqual(selected[0]['x_px'], 150, delta=1)

    def test_offline_positions_keep_capture_timestamps(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            image = np.zeros((400, 600, 3), np.uint8)
            cv2.circle(image, (200, 100), 16, (0, 0, 255), -1)
            ok, encoded = cv2.imencode('.jpg', image)
            self.assertTrue(ok)
            payload = encoded.tobytes()
            (run/'frames.mjpg').write_bytes(payload+payload)
            with (run/'frames.csv').open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['frame', 'read_start_s', 't_s', 'ok', 'offset', 'nbytes'])
                writer.writerows([[1, 0, .001, 1, 0, len(payload)], [2, .008, .009, 0, '', 0],
                                  [3, .016, .018, 1, len(payload), len(payload)]])
            camera = dict(source='test', width=600, height=400, fps=120, fourcc='MJPG')
            (run/'metadata.json').write_text(json.dumps(dict(camera=camera, puck_radius_mm=28, recorded_fps=120)))
            profile = dict(schema_version=2, units='mm', frame_name='table_top_left_x_width_y_length',
                           matrix=[[0, 1, 0], [1, 0, 0], [0, 0, 1]], image_size=[600, 400],
                           table_width_mm=400, table_length_mm=600, camera=camera)
            calibration = run/'input_calibration.json'
            calibration.write_text(json.dumps(profile))
            with patch.object(sys, 'argv', ['process_study.py', str(run), '--calibration', str(calibration)]):
                main()
            with (run/'positions.csv').open() as f:
                positions = list(csv.DictReader(f))
            self.assertEqual([float(row['t_s']) for row in positions], [.001, .009, .018])
            self.assertEqual([row['status'] for row in positions], ['ok', 'decode_failed', 'ok'])
            self.assertAlmostEqual(float(positions[0]['x_mm']), 100, delta=1)
            self.assertAlmostEqual(float(positions[0]['y_mm']), 200, delta=1)
            self.assertNotEqual(positions[0]['segment'], positions[2]['segment'])
            self.assertEqual(json.loads((run/'metadata.json').read_text())['recorded_fps'], 120)


if __name__ == '__main__':
    unittest.main()

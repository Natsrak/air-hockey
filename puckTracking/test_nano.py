"""Offline checks for the portable calibration and tracker tools."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / 'nano'))
from geometry import build_calibration, load_calibration, project
from track_puck import measurement, settings
import calibrate_rink
import track_puck

POINTS = [[500, 100], [500, 300], [100, 100], [100, 300], [300, 200]]


class NanoTests(unittest.TestCase):
    def test_round_trip_export_and_axis_directions(self):
        data = build_calibration(POINTS, [600, 400])
        matrix = np.array(data['matrix'])
        np.testing.assert_allclose(project(matrix, [[300, 200]]), [[0, 0]], atol=1e-6)
        self.assertGreater(project(matrix, [[300, 250]])[0, 0], 0)
        self.assertGreater(project(matrix, [[250, 200]])[0, 1], 0)
        cm = [[10, 10], [-10, -10]]
        pixels = project(np.linalg.inv(matrix), cm)
        np.testing.assert_allclose(project(matrix, pixels), cm, atol=1e-6)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'calibration.json').write_text(json.dumps(data))
            config = dict(calibration='calibration.json', camera=dict(source='/dev/video2'))
            (root/'runtime.json').write_text(json.dumps(config))
            args, loaded, _, _, output = settings(root/'runtime.json')
            self.assertEqual(args.source, '/dev/video2')
            self.assertEqual((args.width, args.height), (600, 400))
            self.assertEqual(output, (root/'latest_puck.json').resolve())
            self.assertEqual(loaded['schema_version'], 1)

    def test_puck_measurement_and_absence(self):
        matrix = build_calibration(POINTS, [600, 400])['matrix']
        frame = np.zeros((400, 600, 3), np.uint8)
        cv2.circle(frame, (300, 200), 20, (0, 0, 255), -1)
        result, puck = measurement(frame, matrix)
        self.assertTrue(result['detected'])
        self.assertAlmostEqual(result['x_cm'], 0, places=3)
        self.assertAlmostEqual(result['y_cm'], 0, places=3)
        result, _ = measurement(np.zeros_like(frame), matrix)
        self.assertFalse(result['detected'])
        self.assertIsNone(result['x_cm'])

    def test_reject_invalid_geometry_and_file(self):
        with self.assertRaises(ValueError):
            build_calibration([[0, 0]]*5, [600, 400])
        with self.assertRaises(ValueError):
            build_calibration(POINTS, [600, 400], width_cm=-1)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'bad.json'
            path.write_text(json.dumps(dict(schema_version=1, matrix=[[0]*3]*3, image_size=[600, 400])))
            with self.assertRaises(ValueError):
                load_calibration(path)

    def test_headless_runtime_publishes_then_marks_stopped(self):
        class FakeCamera:
            closed = False
            def __init__(self, args): pass
            def open(self): pass
            def read(self):
                frame = np.zeros((400, 600, 3), np.uint8)
                cv2.circle(frame, (300, 200), 20, (0, 0, 255), -1)
                return frame
            def close(self): FakeCamera.closed = True
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'calibration.json').write_text(json.dumps(build_calibration(POINTS, [600, 400])))
            (root/'runtime.json').write_text(json.dumps(dict(calibration='calibration.json')))
            stdout = io.StringIO()
            with patch.object(sys, 'argv', ['track_puck.py', '--config', str(root/'runtime.json'), '--seconds', '30']),                  patch.object(track_puck, 'Camera', FakeCamera),                  patch.object(track_puck.signal, 'signal'),                  patch.object(track_puck.time, 'monotonic', side_effect=[0, 0, .1, 31]),                  contextlib.redirect_stdout(stdout):
                track_puck.main()
            result = json.loads(stdout.getvalue())
            self.assertEqual(result['status'], 'tracking')
            self.assertTrue(result['detected'])
            self.assertEqual(json.loads((root/'latest_puck.json').read_text())['status'], 'stopped')
            self.assertTrue(FakeCamera.closed)

    def test_image_calibration_gui_export_flow(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = root/'frame.png'
            cv2.imwrite(str(image), np.full((400, 600, 3), 120, np.uint8))
            output = root/'calibration.json'
            callback = None
            first = True
            def register(name, function):
                nonlocal callback
                callback = function
            def key(delay):
                nonlocal first
                if first:
                    first = False
                    for x, y in POINTS:
                        callback(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
                    return -1
                return 13
            argv = ['calibrate_rink.py', '--image', str(image), '--output', str(output)]
            with patch.object(sys, 'argv', argv), patch.object(cv2, 'namedWindow'), \
                 patch.object(cv2, 'setMouseCallback', side_effect=register), \
                 patch.object(cv2, 'imshow'), patch.object(cv2, 'waitKey', side_effect=key), \
                 patch.object(cv2, 'destroyAllWindows'), contextlib.redirect_stdout(io.StringIO()):
                calibrate_rink.main()
            data, _ = load_calibration(output)
            self.assertEqual(data['image_size'], [600, 400])
            self.assertTrue(output.with_suffix('.preview.png').exists())


if __name__ == '__main__':
    unittest.main()

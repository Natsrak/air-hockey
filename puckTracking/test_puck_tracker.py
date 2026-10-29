import argparse
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from puck_tracker import Camera, detect, table_transform


class TrackerTests(unittest.TestCase):
    def test_perspective_coordinates(self):
        corners = [[40, 30], [550, 70], [510, 430], [80, 400]]
        matrix = table_transform(corners, 100, 200)
        actual = cv2.perspectiveTransform(np.float32([corners]), matrix)[0]
        np.testing.assert_allclose(actual, [[0, 0], [100, 0], [100, 200], [0, 200]], atol=1e-4)
        with self.assertRaises(ValueError):
            table_transform([[0, 0]] * 4, 100, 200)

    def test_detection_and_table_exclusion(self):
        frame = np.zeros((300, 400, 3), np.uint8)
        cv2.circle(frame, (180, 140), 25, (0, 0, 255), -1)
        puck, _ = detect(frame)
        self.assertIsNotNone(puck)
        self.assertAlmostEqual(puck[1], 180, delta=1)
        self.assertAlmostEqual(puck[2], 140, delta=1)
        self.assertIsNone(detect(frame, [[0, 0], [60, 0], [60, 60], [0, 60]])[0])
        self.assertIsNone(detect(np.zeros_like(frame))[0])

    def test_failed_open_is_released_and_retried(self):
        class Capture:
            def __init__(self, opened):
                self.opened = opened
                self.released = False
            def isOpened(self): return self.opened
            def release(self): self.released = True
            def read(self): return True, np.zeros((10, 20, 3), np.uint8)
            def getBackendName(self): return 'fake'
            def get(self, prop): return 30
        first, second = Capture(False), Capture(True)
        args = argparse.Namespace(source='0', backend='any', attempts=2, warmup=1,
                                  retry_delay=0, width=None, height=None, fps=None, read_failures=2)
        camera = Camera(args)
        with patch('puck_tracker.cv2.VideoCapture', side_effect=[first, second]):
            camera.open()
            self.assertTrue(first.released)
            self.assertEqual(camera.read().shape, (10, 20, 3))
            camera.close()
            self.assertTrue(second.released)


if __name__ == '__main__':
    unittest.main()

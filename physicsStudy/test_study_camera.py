"""Offline calibration and camera integration checks; no physical camera opened."""
from pathlib import Path
import unittest
import cv2
import numpy as np
from study_camera import automatic_profile, TRACKING
from auto_calibrate import detect_landmarks


class CalibrationTests(unittest.TestCase):
    def test_known_frame(self):
        image = cv2.imread(str(TRACKING/'configs/table_calibration.raw.png'))
        if image is None:
            self.skipTest('Reference image is only retained on Mac')
        profile, preview, mask = automatic_profile(image, TRACKING/'configs/rink_measurements.json')
        self.assertLess(profile['center_error_mm'], 1)
        self.assertEqual(profile['image_size'], list(image.shape[1::-1]))
        self.assertEqual(preview.shape, image.shape)
        self.assertFalse(profile['reviewed'])

    def test_low_saturation_glare_does_not_merge_dot(self):
        hsv = np.zeros((900, 1500, 3), np.uint8)
        hsv[:, :, 2] = 220
        # Pale blue reflection connects one genuine dot to an unrelated region.
        cv2.rectangle(hsv, (200, 120), (275, 210), (105, 40, 210), -1)
        cv2.rectangle(hsv, (100, 100), (220, 140), (105, 40, 210), -1)
        points = [[1250, 200], [1250, 700], [250, 200], [250, 700], [750, 450]]
        for i, point in enumerate(points):
            cv2.circle(hsv, tuple(point), 18 if i < 4 else 24, (105, 220, 80), -1)
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        found, _, _ = detect_landmarks(frame, min_saturation=80)
        np.testing.assert_allclose(found, points, atol=.2)

    def test_empty_frame_rejected(self):
        with self.assertRaises(ValueError):
            automatic_profile(np.zeros((720, 1280, 3), np.uint8), TRACKING/'configs/rink_measurements.json')


if __name__ == '__main__':
    unittest.main()

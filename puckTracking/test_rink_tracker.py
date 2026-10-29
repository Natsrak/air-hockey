import unittest
import cv2
import numpy as np
from rink_tracker import blue_dots, order_five, match_dots, fit_calibration, coordinates, TARGETS, estimate_dots, rink_landmarks, infer_three_zones


class RinkTests(unittest.TestCase):
    def setUp(self):
        self.points = np.float32([[500, 100], [500, 300], [100, 100], [100, 300], [300, 200]])

    def test_dot_detection_identity_and_coordinates(self):
        frame = np.full((400, 600, 3), 180, np.uint8)
        for p in self.points:
            cv2.circle(frame, tuple(p.astype(int)), 20, (0, 0, 0), -1)
            cv2.circle(frame, tuple(p.astype(int)), 7, (255, 0, 0), -1)
        candidates, _ = blue_dots(frame)
        ordered = order_five(candidates)
        np.testing.assert_allclose(ordered, self.points, atol=.2)
        matrix, error = fit_calibration(ordered)
        self.assertAlmostEqual(error, 0, places=4)
        np.testing.assert_allclose(coordinates(matrix, ordered), TARGETS, atol=1e-4)

    def test_reject_blue_shapes_that_are_not_filled_circles(self):
        frame = np.zeros((320, 640, 3), np.uint8)
        blue = (255, 0, 0)
        cv2.circle(frame, (45, 80), 18, blue, -1)
        cv2.rectangle(frame, (100, 60), (140, 100), blue, -1)
        cv2.rectangle(frame, (180, 60), (260, 75), blue, -1)
        cv2.fillPoly(frame, [np.int32([[300, 60], [340, 100], [280, 100]])], blue)
        cv2.circle(frame, (400, 80), 22, blue, 5)
        cv2.circle(frame, (490, 80), 22, blue, -1)
        cv2.rectangle(frame, (490, 50), (520, 110), (0, 0, 0), -1)
        cv2.ellipse(frame, (570, 210), (35, 35), 0, 0, 180, blue, -1)
        points, _ = blue_dots(frame)
        self.assertEqual(len(points), 1)
        np.testing.assert_allclose(points[0], [45, 80], atol=.2)

    def test_estimates_allow_intermittent_visibility_and_manual_fallback(self):
        history = [(10 + i*.2, i, point) for i, point in enumerate(self.points)]
        estimates, quality = estimate_dots(history, 11)
        np.testing.assert_allclose(estimates, self.points)
        self.assertEqual(len(quality), 5)
        self.assertIsNone(estimate_dots(history, 15)[0])
        estimates, quality = estimate_dots(history, 15, self.points, True)
        np.testing.assert_allclose(estimates, self.points)
        self.assertEqual(quality, ['manual guess']*5)

    def test_zone_dots_require_black_circles_and_center_is_largest(self):
        frame = np.full((400, 600, 3), 190, np.uint8)
        for p in self.points[:4]:
            location = tuple(p.astype(int))
            cv2.circle(frame, location, 24, (0, 0, 0), 3)
            cv2.circle(frame, location, 9, (255, 0, 0), -1)
        cv2.circle(frame, (300, 200), 32, (120, 120, 120), -1)
        cv2.circle(frame, (300, 200), 14, (255, 0, 0), -1)
        # Small neutral-zone dots, plus a prominent un-enclosed blue circle.
        for location in [(270, 160), (330, 160), (270, 240), (330, 240)]:
            cv2.circle(frame, location, 4, (255, 0, 0), -1)
        cv2.circle(frame, (50, 200), 11, (255, 0, 0), -1)
        cv2.ellipse(frame, (570, 200), (25, 25), 0, 90, 270, (255, 0, 0), -1)
        features, _ = blue_dots(frame, details=True)
        selected = rink_landmarks(features)
        self.assertEqual(len(selected), 5)
        ordered = order_five(selected, center_index=-1)
        np.testing.assert_allclose(ordered, self.points, atol=.2)
        features = [dict(point=[i, i], area=area, black_circle=black)
                    for i, (area, black) in enumerate([(500, False), (200, True),
                    (190, True), (195, True), (205, True), (20, True)])]
        self.assertEqual(len(rink_landmarks(features)), 5)

    def test_three_zone_inference_for_each_missing_corner(self):
        for missing in range(4):
            slots = [None if i == missing else point for i, point in enumerate(self.points[:4])]
            inferred = infer_three_zones(slots)
            np.testing.assert_allclose(inferred, self.points, atol=1e-4)
            matrix, _ = fit_calibration(inferred)
            np.testing.assert_allclose(coordinates(matrix, inferred), TARGETS, atol=1e-4)
        with self.assertRaises(ValueError):
            infer_three_zones([None, None, self.points[2], self.points[3]])

    def test_obscuration_and_ambiguity(self):
        visible = match_dots(self.points[:4], self.points, 15)
        self.assertIsNone(visible[4])
        ambiguous = np.vstack([self.points, self.points[0]+[3, 0]])
        self.assertIsNone(match_dots(ambiguous, self.points, 15)[0])
        self.assertIsNone(order_five(ambiguous))

    def test_center_adjustment_and_invalid_layout(self):
        shifted = self.points.copy()
        shifted[4] += [3, 1]
        matrix, error = fit_calibration(shifted)
        self.assertGreater(error, 0)
        np.testing.assert_allclose(coordinates(matrix, [shifted[4]]), [[0, 0]], atol=1e-4)
        shifted[4] = [900, 200]
        with self.assertRaises(ValueError):
            fit_calibration(shifted)
        with self.assertRaises(ValueError):
            fit_calibration(self.points[[0, 3, 2, 1, 4]])


if __name__ == '__main__':
    unittest.main()

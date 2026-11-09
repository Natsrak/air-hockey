import unittest
import numpy as np
from puckIntercept.processing import tracking_matrix, detector_settings, trigger_y
from puckIntercept.predictor import Predictor


class ProcessingTests(unittest.TestCase):
    def test_downsample_preserves_full_frame_coordinate_mapping(self):
        matrix = np.array([[.5,.1,20],[.2,1.2,30],[.0001,.0002,1]])
        for divisor in (1,2,4,8):
            reduced = np.array([100,50,1])
            full = np.array([(100+.5)*divisor-.5, (50+.5)*divisor-.5,1])
            a = tracking_matrix(matrix, divisor) @ reduced
            b = matrix @ full
            np.testing.assert_allclose(a/a[2], b/b[2])

    def test_detector_threshold_area_scales_with_pixels(self):
        settings = dict(min_area_px2=300, kernel_size=5, min_circularity=.65)
        reduced = detector_settings(settings, 2)
        self.assertEqual(reduced['min_area_px2'],75)
        self.assertEqual(reduced['kernel_size']%2,1)
        self.assertEqual(settings['min_area_px2'],300)

    def test_shifted_trigger_fires_before_center(self):
        y = trigger_y(674.37,101.6,1348.74)
        self.assertAlmostEqual(y,775.97)
        p = Predictor(y,207.645,59.864,603.076)
        self.assertIsNone(p.update(1,(330,790)))
        result = p.update(1.02,(330,770))
        self.assertIsNotNone(result)
        self.assertGreater(770,674.37)
        self.assertAlmostEqual(result['vy_mm_s'],-1000)
        with self.assertRaises(ValueError):
            trigger_y(674.37,-101.6,1348.74)

    def test_second_trigger_shift(self):
        y = trigger_y(674.37,203.2,1348.74)
        self.assertAlmostEqual(y,877.57)
        p = Predictor(y,207.645,59.864,603.076)
        self.assertIsNone(p.update(1,(330,890)))
        self.assertIsNotNone(p.update(1.02,(330,870)))


if __name__ == '__main__':
    unittest.main()

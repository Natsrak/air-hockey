import unittest
from unittest.mock import MagicMock, patch
import cv2
import numpy as np
import time
from puckIntercept.camera import LatestCamera, decode_packet


class CameraTests(unittest.TestCase):
    def test_full_mjpeg_mode_set_before_capture(self):
        cap = MagicMock()
        cap.isOpened.return_value = True
        values = {cv2.CAP_PROP_FRAME_WIDTH: 1280, cv2.CAP_PROP_FRAME_HEIGHT: 720,
                  cv2.CAP_PROP_FPS: 120, cv2.CAP_PROP_FOURCC: cv2.VideoWriter_fourcc(*'MJPG')}
        cap.get.side_effect = lambda prop: values[prop]
        with patch('puckIntercept.camera.cv2.VideoCapture', return_value=cap), patch('puckIntercept.camera.threading.Thread'):
            camera = LatestCamera('/dev/video0')
            camera.open()
            self.assertEqual(cap.set.call_args_list[0].args[0], cv2.CAP_PROP_FOURCC)
            cap.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set.assert_any_call(cv2.CAP_PROP_FPS, 120)

    def test_rejected_mode_fails_instead_of_silent_fallback(self):
        cap = MagicMock()
        cap.get.return_value = 30
        with patch('puckIntercept.camera.cv2.VideoCapture', return_value=cap):
            with self.assertRaises(RuntimeError):
                LatestCamera('/dev/video0').open()
            cap.release.assert_called_once()

    def test_native_reduced_decode_keeps_whole_image_dimensions(self):
        image = np.zeros((720,1280,3), dtype=np.uint8)
        image[:360,:640] = (0,0,255)
        ok, jpeg = cv2.imencode('.jpg', image)
        self.assertTrue(ok)
        for divisor in (1,2,4,8):
            camera = LatestCamera('/dev/fake')
            camera.latest = (jpeg, time.monotonic())
            camera.sequence = 1
            decoded = camera.read(divisor)
            self.assertEqual(decoded.shape, (720//divisor,1280//divisor,3))
            self.assertGreater(int(decoded[10,10,2]),200)
            self.assertLess(int(decoded[-10,-10,2]),20)

    def test_jetpack_ignored_reduced_flag_falls_back_to_resize(self):
        full = np.zeros((720,1280,3),dtype=np.uint8)
        full[:360,:640] = (0,0,255)
        with patch('puckIntercept.camera.cv2.imdecode', return_value=full):
            small, strategy = decode_packet(None,2)
            self.assertEqual(small.shape,(360,640,3))
            self.assertEqual(strategy,'full_decode_then_resize')
            self.assertGreater(int(small[10,10,2]),200)
            self.assertLess(int(small[-10,-10,2]),20)


if __name__ == '__main__':
    unittest.main()

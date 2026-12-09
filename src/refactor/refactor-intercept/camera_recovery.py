"""Reopen and calibrate the gameplay camera outside the motion loop."""

from threading import Event, Lock, Thread

import cv2


class CameraReconnect:
    def __init__(self, camera, open_camera, calibrate):
        self.cancelled = Event()
        self.lock = Lock()
        self.candidate = self.result = None
        self.error = None
        self.thread = Thread(target=self._run, args=(camera, open_camera, calibrate), daemon=True)
        self.thread.start()

    def _run(self, camera, open_camera, calibrate):
        try:
            while not self.cancelled.is_set():
                if camera is not None:
                    camera.close(timeout=.20)
                    if camera.cap is not None:
                        continue  # The native read still owns the device.
                if self.cancelled.is_set():
                    break
                camera = self.candidate = open_camera()
                try:
                    camera.open()
                    profile = calibrate(camera)
                except (OSError, RuntimeError, ValueError, cv2.error) as error:
                    self.error = str(error)
                    self.cancelled.wait(.25)
                    continue
                with self.lock:
                    if not self.cancelled.is_set():
                        self.result = camera, profile
                        camera = None
                return
        finally:
            if camera is not None:
                camera.close(timeout=.20)

    def receiving(self):
        camera = self.candidate
        return camera is not None and camera.has_fresh_frame()

    def take(self):
        with self.lock:
            result, self.result = self.result, None
            return result

    def close(self):
        with self.lock:
            self.cancelled.set()
            result, self.result = self.result, None
        if result is not None:
            result[0].close(timeout=.20)

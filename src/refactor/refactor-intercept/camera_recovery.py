"""Reopen and calibrate the gameplay camera outside the motion loop."""

from threading import Event, Lock, Thread

import cv2


class CameraReconnect:
    def __init__(self, camera, open_camera, calibrate):
        """Start a background thread that reopens and recalibrates the camera."""
        self.cancelled = Event()
        self.lock = Lock()
        self.candidate = self.result = None
        self.error = None
        self.thread = Thread(target=self._run, args=(camera, open_camera, calibrate), daemon=True)
        self.thread.start()

    def _run(self, camera, open_camera, calibrate):
        """Retry opening and calibrating the camera until it works or is cancelled."""
        try:
            # Keep retrying until a calibrated camera is ready or close() is called.
            while not self.cancelled.is_set():
                # Release the old camera before opening a new one; retry while it is busy.
                if camera is not None:
                    camera.close(timeout=.20)
                    if camera.cap is not None:
                        continue  # The native read still owns the device.
                if self.cancelled.is_set():  # Cancelled while closing.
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
                    # Hand the camera over only if nobody cancelled meanwhile.
                    if not self.cancelled.is_set():
                        self.result = camera, profile
                        camera = None
                return
        finally:
            if camera is not None:  # Close a camera that was never handed over.
                camera.close(timeout=.20)

    def receiving(self):
        """Return whether the camera being opened is already delivering frames."""
        camera = self.candidate
        return camera is not None and camera.has_fresh_frame()

    def take(self):
        """Return the (camera, calibration) result once, or None if not ready."""
        with self.lock:
            result, self.result = self.result, None
            return result

    def close(self):
        """Cancel the reconnect and close any camera it had already opened."""
        with self.lock:
            self.cancelled.set()
            result, self.result = self.result, None
        if result is not None:  # A finished camera nobody took.
            result[0].close(timeout=.20)

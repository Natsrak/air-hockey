"""Latest full-frame V4L2 capture: request physicsStudy's 1280x720 MJPEG/120 mode."""
import threading
import time
import cv2


class CameraCaptureStalled(TimeoutError):
    pass


def decode_packet(packet, divisor, width=1280, height=720):
    flags = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2,
             4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}
    decoded = cv2.imdecode(packet, flags[divisor])
    expected = ((width+divisor-1)//divisor, (height+divisor-1)//divisor)
    strategy = 'native_reduced_decode' if divisor > 1 else 'full_decode'
    # JetPack's patched JPEG decoder may ignore OpenCV's reduced-decode flag.
    if decoded is not None and divisor > 1 and decoded.shape[1::-1] == (width,height):
        decoded = cv2.resize(decoded, expected, interpolation=cv2.INTER_AREA)
        strategy = 'full_decode_then_resize'
    if decoded is None or decoded.shape[1::-1] != expected:
        raise RuntimeError('Camera JPEG decode failed or image size changed')
    return decoded, strategy


class LatestCamera:
    def __init__(self, source, width=1280, height=720, fps=120):
        self.source, self.width, self.height, self.fps = source, width, height, fps
        self.cap = None
        self.reconnects = 0
        self.received = None
        self.condition = threading.Condition()
        self.latest = None
        self.sequence = self.consumed = 0
        self.error = None
        self.stopping = False
        self.worker = None
        self.decode_ms = 0
        self.decode_strategy = None

    def open(self):
        source = int(self.source) if str(self.source).isdigit() else self.source
        self.cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        for prop, value in [(cv2.CAP_PROP_FOURCC, fourcc), (cv2.CAP_PROP_FRAME_WIDTH, self.width),
                            (cv2.CAP_PROP_FRAME_HEIGHT, self.height), (cv2.CAP_PROP_FPS, self.fps)]:
            self.cap.set(prop, value)
        actual = [self.cap.get(p) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT,
                                           cv2.CAP_PROP_FPS, cv2.CAP_PROP_FOURCC)]
        if not self.cap.isOpened() or any(abs(a-b) > .5 for a, b in zip(actual, [self.width, self.height, self.fps, fourcc])):
            self.close()
            raise RuntimeError('Camera did not negotiate full requested MJPEG mode: '+str(actual))
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.set(cv2.CAP_PROP_CONVERT_RGB, 0):
            raise RuntimeError('Camera backend must deliver native MJPEG packets')
        print('CAMERA {}x{} MJPEG @ {} FPS requested/reported; full frame, no crop'.format(self.width, self.height, self.fps), flush=True)
        self.worker = threading.Thread(target=self._capture, daemon=True)
        self.worker.start()

    def _capture(self):
        try:
            while not self.stopping:
                ok, frame = self.cap.read()
                received = time.monotonic()
                if not ok or frame is None or frame.size < 2 or frame.flat[0] != 255 or frame.flat[1] != 216:
                    raise RuntimeError('Camera did not deliver a native MJPEG packet')
                with self.condition:
                    self.latest = (frame, received)
                    self.sequence += 1
                    self.condition.notify_all()
        except Exception as error:
            with self.condition:
                self.error = error
                self.condition.notify_all()

    def read(self, divisor=1):
        if divisor not in (1, 2, 4, 8):
            raise ValueError('JPEG decode divisor must be 1, 2, 4 or 8')
        with self.condition:
            deadline = time.monotonic()+2
            while self.sequence == self.consumed and self.error is None:
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise CameraCaptureStalled('Camera capture stalled')
                self.condition.wait(remaining)
            if self.error:
                raise self.error
            frame, self.received = self.latest
            self.consumed = self.sequence
            if time.monotonic()-self.received > .12:
                raise RuntimeError('Stale camera frame')
        started = time.monotonic()
        decoded, self.decode_strategy = decode_packet(frame, divisor, self.width, self.height)
        self.decode_ms = (time.monotonic()-started)*1000
        return decoded

    def close(self):
        self.stopping = True
        if self.worker:
            self.worker.join(timeout=2)
            if self.worker.is_alive():
                return  # Do not release a capture concurrently with a blocked native read.
        if self.cap is not None:
            self.cap.release()
            self.cap = None

"""Record native rink camera packets without doing disk I/O in the camera thread."""
import csv
import json
from queue import Empty, Full, Queue
from threading import Event, Thread
from uuid import uuid4


class VideoRecorder:
    def __init__(self, directory, width, height, fps, queue_size=64):
        self.capture_id = uuid4().hex
        self.frames = Queue(maxsize=queue_size)
        self.stopping = Event()
        self.written = self.dropped = 0
        self.error = None
        directory.mkdir()
        (directory / 'metadata.json').write_text(json.dumps(dict(
            version=1, capture_id=self.capture_id, width=width, height=height, fps=fps,
        )) + '\n')
        video = (directory / 'frames.mjpg').open('xb')
        try:
            index = (directory / 'frames.csv').open('x', newline='', encoding='utf-8')
        except BaseException:
            video.close()
            raise
        self.thread = Thread(target=self._write, args=(video, index), daemon=True)
        self.thread.start()

    def offer(self, segment, frame, received, packet):
        if self.error is not None:
            self.dropped += 1
            return
        try:
            self.frames.put_nowait((segment, frame, received, packet))
        except Full:
            self.dropped += 1

    def _write(self, video, index):
        try:
            with video, index:
                writer = csv.writer(index)
                writer.writerow(('segment', 'frame', 'monotonic_s', 'offset', 'nbytes'))
                while not self.stopping.is_set() or not self.frames.empty():
                    try:
                        segment, frame, received, packet = self.frames.get(timeout=.05)
                    except Empty:
                        continue
                    payload = packet.tobytes()
                    offset = video.tell()
                    video.write(payload)
                    writer.writerow((segment, frame, received, offset, len(payload)))
                    self.written += 1
        except Exception as error:
            self.error = str(error)

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=2)
        return dict(written_frames=self.written, dropped_frames=self.dropped,
                    pending_frames=self.frames.qsize(),
                    error='video writer did not finish' if self.thread.is_alive() else self.error)

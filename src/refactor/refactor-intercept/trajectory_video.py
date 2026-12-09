"""Sample rink frames and write a JPEG archive off the camera thread."""
import csv
import json
import math
from queue import Empty, Full, Queue
import shutil
from threading import Event, Thread
from uuid import uuid4

import cv2


DISK_RESERVE_BYTES = 64_000_000


class VideoRecorder:
    def __init__(self, directory, width, height, fps, queue_size=64, *, camera_format='MJPG', seconds=0, max_fps=30):
        """Check disk space, create the capture files and start the writer thread."""
        self.fps = min(fps, max_fps)
        self.started = None
        self.last_slot = -1
        # At 720p, allow about twice the measured JPEG size for YUYV recordings.
        # The camera's native MJPEG mode has separate padding.
        packet_bytes_720p = 200_000 if camera_format == 'YUYV' else 262_008
        estimated_packet_bytes = math.ceil(packet_bytes_720p * width * height / (1280 * 720))
        required = (math.ceil(seconds * self.fps) + 1) * estimated_packet_bytes + DISK_RESERVE_BYTES
        # Refuse to start a capture that would fill the disk.
        if shutil.disk_usage(directory.parent).free < required:
            raise ValueError(f'Free at least {required / 1_000_000:.0f} MB in the trajectory capture directory')
        self.capture_id = uuid4().hex
        self.frames = Queue(maxsize=queue_size)
        self.stopping = Event()
        self.written = self.dropped = 0
        self.error = None
        directory.mkdir()
        (directory / 'metadata.json').write_text(json.dumps(dict(
            version=2, capture_id=self.capture_id, width=width, height=height, fps=self.fps,
            source_fps=fps, camera_format=camera_format,
        )) + '\n')
        video = (directory / 'frames.mjpg').open('xb')
        try:
            index = (directory / 'frames.csv').open('x', newline='', encoding='utf-8')
        except BaseException:
            video.close()
            raise
        self.thread = Thread(target=self._write, args=(video, index, directory, width, height, camera_format),
                             daemon=True)
        self.thread.start()

    def offer(self, segment, frame, received, packet):
        """Queue a camera frame if it lands in a new output-rate slot; never blocks."""
        if self.started is None:  # First frame sets the recording clock.
            self.started = received
        slot = math.floor((received - self.started) * self.fps + 1e-7)
        if slot <= self.last_slot:  # Downsample to the recording frame rate.
            return
        self.last_slot = slot
        if self.error is not None:  # Writer has failed; count frames as dropped.
            self.dropped += 1
            return
        try:
            self.frames.put_nowait((segment, frame, received, packet))
        except Full:
            self.dropped += 1

    def _write(self, video, index, directory, width, height, camera_format):
        """Writer thread: append queued frames as JPEGs and index each one in the CSV."""
        try:
            with video, index:
                writer = csv.writer(index)
                writer.writerow(('segment', 'frame', 'monotonic_s', 'offset', 'nbytes'))
                # Drain the queue until stopped and empty.
                while not self.stopping.is_set() or not self.frames.empty():
                    try:
                        segment, frame, received, packet = self.frames.get(timeout=.05)
                    except Empty:
                        continue
                    # Raw YUYV frames are converted and JPEG-encoded here, off the camera thread.
                    if camera_format == 'YUYV':
                        image = cv2.cvtColor(packet.reshape(height, width, 2), cv2.COLOR_YUV2BGR_YUY2)
                        ok, packet = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        if not ok:  # Encoding failed.
                            raise ValueError('Could not encode trajectory video frame')
                    payload = packet.tobytes()
                    # Stop before the disk reserve is used up.
                    if shutil.disk_usage(directory).free < DISK_RESERVE_BYTES + len(payload):
                        raise ValueError('Insufficient disk space for trajectory video')
                    offset = video.tell()
                    video.write(payload)
                    writer.writerow((segment, frame, received, offset, len(payload)))
                    self.written += 1
        except Exception as error:
            self.error = str(error)

    def close(self):
        """Stop the writer, wait briefly, and return frame counts and any error."""
        self.stopping.set()
        self.thread.join(timeout=2)
        return dict(written_frames=self.written, dropped_frames=self.dropped,
                    pending_frames=self.frames.qsize(),
                    error='video writer did not finish' if self.thread.is_alive() else self.error)

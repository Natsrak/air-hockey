"""Capture a puck-free K6 run on the Jetson with the gantry homed once."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sys
from tempfile import mkdtemp
import time

from arrival_benchmark import checked_state, collect_move, open_gantry, preflight
from benchmark_io import REFACTOR, read_pair
from movement_benchmark import ROUTE

for folder in ('refactor-vision', 'refactor-intercept'):
    sys.path.insert(0, str(REFACTOR / folder))
import homing
import movement
from trajectory_video import VideoRecorder
import vision


REFERENCE = (330., 200.)
APPROACH = (290., 200.)
POINTS = dict(A=(220., 230.), B=(440., 230.), C=(440., 470.), D=(220., 470.))
CHECK_POINTS = (*POINTS.values(), (330., 350.))
DURATION_MS = 1500


def panel_event(event, **fields):
    print(json.dumps(dict(event=event, **fields)), flush=True)


def clock_samples(client):
    rows = []
    for _ in range(12):
        start = time.monotonic_ns()
        reply = movement.query(client, 'BENCH_CLOCK', 'BENCH_CLOCK')
        finish = time.monotonic_ns()
        if type(reply.get('pico_us')) is not int or reply['pico_us'] < 0:
            raise RuntimeError(f'Invalid Pico clock response: {reply}')
        rows.append(dict(host_send_ns=start, host_receive_ns=finish, pico_us=reply['pico_us']))
    if any(b['pico_us'] <= a['pico_us'] for a, b in zip(rows, rows[1:])):
        raise RuntimeError('Pico clock reset during synchronization')
    return rows


class Capture:
    def __init__(self, camera, recorder, emit, client, timeout, panel):
        self.camera = camera
        self.recorder = recorder
        self.emit = emit
        self.client = client
        self.timeout = timeout
        self.segment = 0
        self.previous = None
        self.panel = panel

    def state(self):
        state = checked_state(self.client, 'switch_homing')
        if self.previous and state['t_ms'] < self.previous['t_ms']:
            raise RuntimeError('Pico reset during trajectory run')
        self.previous = state
        return state

    def record(self, kind, action, **fields):
        self.segment += 1
        segment = self.segment
        self.camera.set_packet_sink(
            lambda frame, received, packet: self.recorder.offer(segment, frame, received, packet))
        try:
            result = action()
        finally:
            self.camera.set_packet_sink(None)
        self.emit(kind, segment=segment, **fields, **result)

    def move(self, target, trace=False):
        reply, _ = collect_move(self.client, target, self.timeout, DURATION_MS, trace=trace)
        state = self.state()
        if max(abs(state[key] - value) for key, value in zip(('x_mm', 'y_mm'), target)) > .1:
            raise RuntimeError(f'Pico did not reach commanded endpoint: {state}')
        return dict(id=reply['id'], trajectory=reply.get('trajectory'), state=state)

    def stationary(self):
        # The archive may sample a faster camera down to 30 fps. Leave margin
        # for frame phase and occasional drops when collecting 30 frames.
        time.sleep(36 / self.recorder.fps)
        return dict(state=self.state())

    def return_to_reference(self, name):
        self.move(APPROACH)
        self.move(REFERENCE)
        if self.panel:
            panel_event('benchmark_prompt', mode='continue', title='Reference capture',
                        detail='Clear the mallet front and tap Capture.')
            input()
        else:
            input('Keep the whole mallet front visible, then press Enter to capture the reference. ')
        self.record('reference', self.stationary, name=name, desired_mm=REFERENCE)

    def run(self):
        for index, point in enumerate(CHECK_POINTS, 1):
            self.move(point)
            if self.panel:
                panel_event('benchmark_prompt', mode='xy', title=f'Calibration {index}/5',
                            detail='Measure center in mm. Clear the view before Continue.')
                actual = read_pair('')
            else:
                actual = read_pair('Measure the actual mallet center independently, enter x y in mm (or quit): ')
            if actual is None:
                raise KeyboardInterrupt
            self.record('validation', self.stationary, desired_mm=point, ground_truth_mm=actual)
        for index in range(3):
            self.return_to_reference(f'before_{index + 1}')
        self.move(POINTS['A'])
        before = clock_samples(self.client)
        self.emit('clock', phase='before', samples=before)
        if self.panel:
            panel_event('benchmark_phase', phase='trajectory')
        for start, end in zip(ROUTE, ROUTE[1:]):
            self.record('move', lambda: self.move(POINTS[end], trace=True), route=start + end)
        after = clock_samples(self.client)
        if after[0]['pico_us'] <= before[-1]['pico_us']:
            raise RuntimeError('Pico reset during video capture')
        self.emit('clock', phase='after', samples=after)
        self.return_to_reference('after')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='auto')
    parser.add_argument('--source', help='Camera device override')
    parser.add_argument('--root', type=Path, default=Path.home() / 'benchmark-captures')
    parser.add_argument('--panel', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--motor-power-on', required=True, action='store_true',
                        help='Confirm the table is clear and authorize homing and powered motion')
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix='k6.', dir=str(root)))
    print(f'Saving K6 capture to {directory}', flush=True)
    settings = vision.load_settings(vision.DEFAULT_CONFIG)
    options = settings['camera']
    camera = vision.LatestCamera(args.source or options['source'], options['width'], options['height'],
                                 options['fps'], options['stall_timeout_s'], options['max_age_ms'] / 1000,
                                 camera_format=options['format'])
    if camera.decoded_capture:
        raise RuntimeError('Capture requires the Jetson native V4L2 camera path')
    client, motors = open_gantry(args.port)
    with closing(client), closing(camera), (directory / 'capture.jsonl').open('x', buffering=1) as log:
        def emit(event, **fields):
            log.write(json.dumps(dict(event=event, **fields), allow_nan=False) + '\n')

        config, workspace, home = preflight(client, motors, 'benchmark_clock')
        if config.get('trajectory_trace_version') != 1:
            raise RuntimeError('Pico trajectory traces are required')
        for x, y in (*CHECK_POINTS, REFERENCE, APPROACH):
            if not (workspace['xmin'] <= x <= workspace['xmax'] and workspace['ymin'] <= y <= workspace['ymax']):
                raise RuntimeError('K6 course is outside the configured workspace')
        if args.panel:
            panel_event('benchmark_phase', phase='calibrating')
        camera.open()
        profile, _, _ = vision.calibrate(camera, settings)
        emit('config', firmware=config, profile=profile, camera=options, red_hsv=settings['hsv']['ranges'])
        recorded_s = (len(ROUTE) - 1) * (DURATION_MS / 1000 + .2) + 9 * 36 / min(options['fps'], 30)
        recorder = VideoRecorder(directory / 'rink-video', options['width'], options['height'], options['fps'],
                                 camera_format=options['format'], seconds=recorded_s)
        try:
            if args.panel:
                panel_event('benchmark_phase', phase='homing')
            homing.home(client, workspace, home)
            Capture(camera, recorder, emit, client, motors['park_timeout_s'], args.panel).run()
        except (Exception, KeyboardInterrupt) as error:
            emit('invalid', reason=str(error), limit_recovery_seen=client.limit_recovery_seen,
                 last_safety_error=client.last_safety_error)
            client.stop()
            raise
        finally:
            camera.set_packet_sink(None)
            result = recorder.close()
            emit('video_finished', **result)
        if result['error'] or result['pending_frames']:
            raise RuntimeError(f'Video recorder failed: {result}')
        emit('complete', limit_recovery_seen=client.limit_recovery_seen)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as error:
        sys.exit(f'K6 capture failed: {error}')

"""K6 capture: puck-free mallet tracking against the Pico's trajectories, plus a lost-step check.

Sequence (gantry homed once, motor power ON, no puck, no other red objects):
  1. 9 validation stops on a 3x3 grid. The operator enters each independently
     measured mallet center (ground truth for the detector and its rim-plane correction).
  2. 3 reference returns to (330, 200) mm, then the operator marks the rim.
  3. Scheduled course: square + diagonals, 1,500 ms per move.
  4. Fast course: automatic-timing (fastest) moves across the workspace, near the limits.
  5. Stress: >= 60 s of fast feasible moves, not recorded on video.
  6. 1 final reference return, a camera capture and the operator's caliper offset from the marks.
Analyze with analyze_trajectory.py (the touchscreen runs it automatically).
Runs on the Jetson's Python 3.6.
"""
import argparse
from contextlib import closing
import json
import sys
import time

from benchmark_io import REFACTOR, add_run_arguments, open_run, read_numbers, read_pair, write_meta
from gantry_bench import ROUTE, checked_state, collect_move, fault_count, open_gantry, preflight

# Make the Jetson runtime's vision and intercept modules importable.
for folder in ('refactor-vision', 'refactor-intercept'):
    sys.path.insert(0, str(REFACTOR / folder))
import homing  # noqa: E402
import movement  # noqa: E402
from trajectory_video import VideoRecorder  # noqa: E402
import vision  # noqa: E402


REFERENCE = (330., 200.)
APPROACH = (290., 200.)
POINTS = dict(A=(220., 230.), B=(440., 230.), C=(440., 470.), D=(220., 470.))
# 3x3 validation grid, spread toward the walls so the rim-plane (parallax) correction is tested.
CHECK_POINTS = tuple((x, y) for y in (120., 345., 580.) for x in (110., 330., 550.))
# Fast course corners: inside the workspace with margin for the planner's braking.
FAST_POINTS = ((110., 110.), (550., 110.), (550., 580.), (110., 580.), (330., 345.))
FAST_ROUTE = (0, 1, 2, 3, 0, 2, 4, 1, 3, 4, 0)
DURATION_MS = 1500
STRESS_S = 60.
STATIONARY_FRAMES = 36


def monotonic_ns():
    """Host monotonic clock in integer nanoseconds."""
    # time.monotonic_ns() needs Python 3.7. The Jetson runs 3.6, and its float
    # monotonic clock has sub-microsecond resolution at any realistic uptime.
    return int(time.monotonic() * 1e9)


def panel_event(event, **fields):
    """Print one JSON event line for the touchscreen."""
    print(json.dumps(dict(event=event, **fields)), flush=True)


def clock_samples(client):
    """12 host/Pico clock pairs (send, receive, pico_us) for mapping Pico time to the host."""
    rows = []
    for _ in range(12):  # each sample brackets one BENCH_CLOCK round trip
        start = monotonic_ns()
        reply = movement.query(client, 'BENCH_CLOCK', 'BENCH_CLOCK')
        finish = monotonic_ns()
        if type(reply.get('pico_us')) is not int or reply['pico_us'] < 0:  # malformed reply
            raise RuntimeError('Invalid Pico clock response: {}'.format(reply))
        rows.append(dict(host_send_ns=start, host_receive_ns=finish, pico_us=reply['pico_us']))
    if any(b['pico_us'] <= a['pico_us'] for a, b in zip(rows, rows[1:])):  # Pico clock must only increase
        raise RuntimeError('Pico clock reset during synchronization')
    return rows


def caliper_offset(readings):
    """Mallet drift from the four tape marks placed touching the rim before the run.

    Each reading is the gap that opened between a mark and the rim, 0 where the rim
    still touches or covers the mark. A +X drift of d opens d at the -X mark (L), so
    dx = L - R and dy = N - F. (K4's (R - L)/2 is for distances from a center line;
    here it would flip the sign and halve the size.) Two readings are dx dy directly.
    """
    if len(readings) == 2:  # dx dy entered directly
        return list(readings)
    left, right, near, far = readings
    return [left - right, near - far]


class Capture:
    """Runs the K6 sequence, recording video segments and logging each step's events."""
    def __init__(self, camera, recorder, emit, client, timeout, panel, stress_s=STRESS_S):
        """Hold the camera, video recorder, log writer and gantry connection."""
        self.camera = camera
        self.recorder = recorder
        self.emit = emit
        self.client = client
        self.timeout = timeout
        self.segment = 0
        self.previous = None
        self.panel = panel
        self.stress_s = stress_s
        self.faults_start = None

    def state(self):
        """Checked homed STATE; fails if the Pico clock went backwards (a reset)."""
        state = checked_state(self.client, 'switch_homing')
        if self.previous and state['t_ms'] < self.previous['t_ms']:  # Pico rebooted
            raise RuntimeError('Pico reset during trajectory run')
        self.previous = state
        return state

    def record(self, kind, action, **fields):
        """Run action while its camera frames go to a new video segment, then log the result."""
        self.segment += 1
        segment = self.segment
        self.camera.set_packet_sink(
            lambda frame, received, packet: self.recorder.offer(segment, frame, received, packet))
        try:
            result = action()
        finally:
            self.camera.set_packet_sink(None)
        self.emit(kind, segment=segment, **dict(fields, **result))

    def move(self, target, trace=False, duration_ms=DURATION_MS):
        """MOVE to target (mm), verify the Pico ended within 0.1 mm, return the move record."""
        reply, _ = collect_move(self.client, target, self.timeout, duration_ms, trace=trace)
        state = self.state()
        # The Pico's own position must match the commanded endpoint.
        if max(abs(state[key] - value) for key, value in zip(('x_mm', 'y_mm'), target)) > .1:
            raise RuntimeError('Pico did not reach commanded endpoint: {}'.format(state))
        return dict(id=reply['id'], trajectory=reply.get('trajectory'), state=state,
                    requested_duration_ms=duration_ms, accepted_t_ms=reply.get('t_ms'))

    def stationary(self):
        """Hold still long enough to record STATIONARY_FRAMES frames; return the state."""
        # The archive samples the camera down to 30 fps. Leave margin for frame
        # phase and occasional drops when collecting 30 frames.
        time.sleep(STATIONARY_FRAMES / self.recorder.fps)
        return dict(state=self.state())

    def prompt_continue(self, title, detail, terminal):
        """Wait for the operator to continue, on the touchscreen or the terminal."""
        if self.panel:  # touchscreen prompt, else terminal
            panel_event('benchmark_prompt', mode='continue', title=title, detail=detail)
            input()
        else:
            input(terminal)

    def prompt_numbers(self, title, detail, labels, terminal, counts):
        """Ask the operator for numbers; quitting aborts the capture."""
        if self.panel:  # touchscreen prompt, else terminal
            panel_event('benchmark_prompt', mode='xy', labels=labels, title=title, detail=detail)
            values = read_numbers('', (len(labels),))
        else:
            values = read_numbers(terminal, counts)
        if values is None:  # operator quit
            raise KeyboardInterrupt
        return values

    def return_to_reference(self, name):
        """Approach the reference point from -X, then record a stationary reference segment."""
        self.move(APPROACH)
        self.move(REFERENCE)
        self.prompt_continue('Reference capture', 'Clear the mallet front and tap Capture.',
                             'Keep the whole mallet front visible, then press Enter to capture the reference. ')
        self.record('reference', self.stationary, name=name, desired_mm=REFERENCE)

    def validation(self):
        """Visit the 3x3 grid, recording each stop with the operator's measured center."""
        for index, point in enumerate(CHECK_POINTS, 1):  # one stop per grid point
            self.move(point)
            if self.panel:  # touchscreen prompt, else terminal
                panel_event('benchmark_prompt', mode='xy', title='Calibration {}/{}'.format(index, len(CHECK_POINTS)),
                            detail='Measure center in mm. Clear the view before Continue.')
                actual = read_pair('')
            else:
                actual = read_pair('Validation {}/{} at commanded ({:g}, {:g}). Measure the mallet center '
                                   'independently, enter x y in mm (or quit): '.format(
                                       index, len(CHECK_POINTS), *point))
            if actual is None:  # operator quit
                raise KeyboardInterrupt
            self.record('validation', self.stationary, desired_mm=point, ground_truth_mm=actual)

    def scheduled_course(self):
        """Record the square-and-diagonals route as traced 1,500 ms moves."""
        self.move(POINTS['A'])
        if self.panel:  # update the touchscreen phase
            panel_event('benchmark_phase', phase='trajectory')
        for start, end in zip(ROUTE, ROUTE[1:]):  # one recorded segment per leg
            self.record('move', lambda: self.move(POINTS[end], trace=True), route=start + end, phase='scheduled')

    def fast_course(self):
        """Record the fast course as traced fastest-time moves."""
        self.move(FAST_POINTS[FAST_ROUTE[0]])
        if self.panel:  # update the touchscreen phase
            panel_event('benchmark_phase', phase='fast course')
        for start, end in zip(FAST_ROUTE, FAST_ROUTE[1:]):  # one recorded segment per leg
            target = FAST_POINTS[end]
            self.record('move', lambda: self.move(target, trace=True, duration_ms=0),
                        route='F{}{}'.format(start, end), phase='fast')

    def stress(self):
        """Fast feasible moves for stress_s seconds, off camera, between the reference returns."""
        if self.panel:  # update the touchscreen phase
            panel_event('benchmark_phase', phase='stress')
        started = time.monotonic()
        moves = 0
        # Repeat whole fast-course laps until the stress time is up.
        while time.monotonic() - started < self.stress_s:
            for index in FAST_ROUTE[1:]:
                self.move(FAST_POINTS[index], duration_ms=0)
                moves += 1
        self.emit('stress', seconds=time.monotonic() - started, moves=moves, state=self.state())

    def run(self):
        """Run the full K6 sequence from the module docstring, logging faults at both ends."""
        self.faults_start = fault_count(self.state())
        self.validation()
        for index in range(3):  # three reference returns before the courses
            self.return_to_reference('before_{}'.format(index + 1))
        self.prompt_continue('Mark the mallet', 'Tape marks touching the rim at -X, +X, -Y and +Y. Then tap Capture.',
                             'Place tape marks touching the rim at -X, +X, -Y, +Y, then press Enter. ')
        before = clock_samples(self.client)
        self.emit('clock', phase='before', samples=before)
        self.scheduled_course()
        self.fast_course()
        after = clock_samples(self.client)
        if after[0]['pico_us'] <= before[-1]['pico_us']:  # Pico clock restarted
            raise RuntimeError('Pico reset during video capture')
        self.emit('clock', phase='after', samples=after)
        self.stress()
        self.return_to_reference('after')
        readings = self.prompt_numbers(
            'Caliper drift', 'Gap opened at each mark, mm. 0 if the rim covers it.', ['L', 'R', 'N', 'F'],
            'Caliper: gap opened between the -X, +X, -Y, +Y marks and the rim as "L R N F" '
            '(0 where the rim touches or covers a mark), or "dx dy" (or quit): ', (2, 4))
        offset = caliper_offset(readings)
        self.emit('caliper_drift', readings_mm=readings, offset_mm=offset)
        state = self.state()
        self.emit('faults', start=self.faults_start, end=fault_count(state))


def main():
    """Set up camera, gantry and video recorder, home, and run the K6 capture to capture.jsonl."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', default='auto')
    parser.add_argument('--source', help='Camera device override')
    parser.add_argument('--stress-s', type=float, default=STRESS_S)
    parser.add_argument('--panel', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--motor-power-on', required=True, action='store_true',
                        help='Confirm the table is clear and authorize homing and powered motion')
    add_run_arguments(parser)
    args = parser.parse_args()
    directory = open_run(args, 'k6', motor_power='on')
    settings = vision.load_settings(vision.DEFAULT_CONFIG)
    options = settings['camera']
    mallet = settings.get('mallet', {})
    bands = mallet.get('ranges') or settings['hsv']['ranges']
    camera = vision.LatestCamera(args.source or options['source'], options['width'], options['height'],
                                 options['fps'], options['stall_timeout_s'], options['max_age_ms'] / 1000,
                                 camera_format=options['format'])
    if camera.decoded_capture:  # video packets need the raw V4L2 path
        raise RuntimeError('Capture requires the Jetson native V4L2 camera path')
    client, motors = open_gantry(args.port)
    with closing(client), closing(camera), (directory / 'capture.jsonl').open('x', buffering=1) as log:
        def emit(event, **fields):
            """Append one JSON event to capture.jsonl."""
            log.write(json.dumps(dict(event=event, **fields), allow_nan=False) + '\n')

        config, workspace, home = preflight(client, motors, 'benchmark_clock')
        if config.get('trajectory_trace_version') != 1:  # firmware must trace trajectories
            raise RuntimeError('Pico trajectory traces are required')
        # Every course point must lie inside the soft walls.
        for x, y in CHECK_POINTS + FAST_POINTS + tuple(POINTS.values()) + (REFERENCE, APPROACH):
            if not (workspace['xmin'] <= x <= workspace['xmax'] and workspace['ymin'] <= y <= workspace['ymax']):
                raise RuntimeError('K6 course point ({}, {}) is outside the configured workspace'.format(x, y))
        if args.panel:  # update the touchscreen phase
            panel_event('benchmark_phase', phase='calibrating')
        camera.open()
        profile, _, _ = vision.calibrate(camera, settings)
        emit('config', firmware=config, profile=profile, camera=options, negotiated=getattr(camera, 'negotiated', None),
             red_hsv=bands, mallet_hsv_source='mallet' if mallet.get('ranges') else 'puck',
             points=dict(check=CHECK_POINTS, fast=FAST_POINTS, square=POINTS, reference=REFERENCE))
        write_meta(directory, pico_config=config, workspace=workspace, camera=getattr(camera, 'negotiated', None),
                   camera_format=options['format'], calibration_center_error_xy_mm=profile.get('center_error_xy_mm'),
                   mallet_hsv=bands)
        recorded_moves = len(ROUTE) - 1 + len(FAST_ROUTE) - 1
        recorded_s = recorded_moves * (DURATION_MS / 1000 + .2) + (len(CHECK_POINTS) + 4) * \
            STATIONARY_FRAMES / min(options['fps'], 30)
        recorder = VideoRecorder(directory / 'rink-video', options['width'], options['height'], options['fps'],
                                 camera_format=options['format'], seconds=recorded_s)
        try:
            if args.panel:  # update the touchscreen phase
                panel_event('benchmark_phase', phase='homing')
            homing.home(client, workspace, home)
            Capture(camera, recorder, emit, client, motors['park_timeout_s'], args.panel, args.stress_s).run()
        except (Exception, KeyboardInterrupt) as error:
            emit('invalid', reason=str(error), limit_recovery_seen=client.limit_recovery_seen,
                 last_safety_error=client.last_safety_error)
            client.stop()
            raise
        finally:
            camera.set_packet_sink(None)
            result = recorder.close()
            emit('video_finished', **result)
        if result['error'] or result['pending_frames']:  # video incomplete
            raise RuntimeError('Video recorder failed: {}'.format(result))
        emit('complete', limit_recovery_seen=client.limit_recovery_seen)
    return 0


if __name__ == '__main__':  # run as a script; exit 130 on Ctrl-C
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as error:
        sys.exit('K6 capture failed: {}'.format(error))

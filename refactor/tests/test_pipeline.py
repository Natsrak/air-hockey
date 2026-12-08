"""Exercise the portable runtime with synthetic frames and a scripted Pico."""
from collections import deque
import csv
import errno
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'refactor-intercept'))
import intercept
from transport import SerialGantry
from score_feed import ScoreJournal
from worker import Controller
from stall import PuckStall, recovery_waypoints
from tools.compare_trajectories import compare


WORKSPACE = dict(xmin=54.864, xmax=608.076, ymin=55.245, ymax=639.445)
STATE = dict(type='state', moving=False, homing=False, homed=True, position_source='switch_homing',
             x_mm=59.864, y_mm=60.245, vx_mm_ms=0., vy_mm_ms=0., limit_recovery_phase='complete')


class SerialPeer:
    def __init__(self, trace=False):
        self.timeout = .1
        self.sent = []
        self.replies = deque()
        self.streaming = False
        self.state = dict(STATE)
        self.scoreboard = dict(version=1, seq=0, t_ms=0, state='playing',
                               robot=0, opponent=0, kind='snapshot')
        self.config = dict(status='CONFIG', firmware='gantry', homing_enabled=True, limit_interrupt=True,
                           limit_recovery='home_only', limit_safety_revision=2,
                           limit_debounce_us=intercept.movement.load_settings()['limit_debounce_us'],
                           x_min=WORKSPACE['xmin'], x_max=WORKSPACE['xmax'],
                           y_min=WORKSPACE['ymin'], y_max=WORKSPACE['ymax'])
        if trace:
            self.config['trajectory_trace_version'] = 1

    def write(self, data):
        packet = json.loads(data)
        self.sent.append(packet)
        command = packet['cmd']
        token = packet.get('id')
        if command == 'STREAM':
            self.streaming = packet['hz'] > 0
            self.reply(dict(status='ACCEPTED', id=token))
        elif command == 'CONFIG':
            self.reply(dict(self.config, id=token))
        elif command == 'SWITCHES':
            self.reply(dict(status='SWITCHES', id=token,
                            switches=[dict(name='top_middle', enabled=True, pressed=False)]))
        elif command == 'HOME':
            self.reply(dict(status='DONE', id=token))
        elif command == 'STATE':
            self.reply(dict(self.state, id=token))
        elif command == 'SCORE_STATE':
            self.reply(dict(self.scoreboard, id=token, type='scoreboard'))
        elif command == 'SCORE_SET':
            robot, opponent = packet['robot'], packet['opponent']
            self.scoreboard.update(robot=robot, opponent=opponent, seq=self.scoreboard['seq'] + 1,
                                   state='won' if max(robot, opponent) == 9 else 'playing')
            self.reply(dict(status='ACCEPTED', id=token))
        elif command == 'SCORE_RESET':
            self.scoreboard.update(state='playing', robot=0, opponent=0, seq=self.scoreboard['seq'] + 1)
            self.reply(dict(status='ACCEPTED', id=token))
        elif command == 'STOP' and token is not None:
            self.reply(dict(status='ACCEPTED', id=token))
        elif command == 'LIMITS':
            self.config.update({key: value for key, value in packet.items() if key.endswith(('ms', 'ms2'))})
            self.reply(dict(status='ACCEPTED', id=token))
        elif command == 'MOVE':
            response = dict(status='ACCEPTED', id=token, t_ms=25)
            if packet.get('trace_trajectory'):
                start = [self.state['x_mm'], self.state['y_mm']]
                end = [packet['x_mm'], packet['y_mm']]
                seconds = .023
                delta = [b-a for a, b in zip(start, end)]
                pieces = [
                    struct.pack('>10f', 0., seconds, *start, 0., 0.,
                                *(3*d/seconds**2 for d in delta),
                                *(-2*d/seconds**3 for d in delta)).hex(),
                    struct.pack('>10f', seconds, 1e30, *end, *([0.]*6)).hex(),
                ]
                response['trajectory'] = dict(version=1, rx_us=1000, start_us=3000, pieces=pieces)
            self.state.update(x_mm=packet['x_mm'], y_mm=packet['y_mm'])
            self.reply(response)
            self.reply(dict(status='DONE', id=token))
        return len(data)

    def reply(self, packet):
        self.replies.append((json.dumps(packet) + '\n').encode())

    def readline(self):
        if self.replies:
            return self.replies.popleft()
        time.sleep(min(self.timeout, .01))
        if self.streaming:
            return (json.dumps(self.state) + '\n').encode()
        return b''

    def reset_input_buffer(self):
        self.replies.clear()

    def flush(self):
        pass

    def close(self):
        pass


def client_with(peer):
    with patch.dict(sys.modules, serial=type('SerialModule', (), {'Serial': lambda **kw: peer})), \
            patch('transport.time.sleep'):
        return intercept.movement.connect(intercept.movement.load_settings())


class SyntheticCamera:
    def __init__(self):
        self.max_age_s = .12
        self.cap = None
        self.consumed = 0
        self.packet_sink = None
        image = np.zeros((720, 1280, 3), np.uint8)
        for point in [(275, 195), (1005, 195), (275, 525), (1005, 525), (640, 360)]:
            cv2.circle(image, point, 19, (255, 0, 0), -1)
        cv2.circle(image, (610, 270), 20, (0, 0, 255), -1)
        _, self.packet = cv2.imencode('.jpg', image)

    def open(self):
        self.cap = object()

    def read(self, divisor=1):
        time.sleep(.01)
        self.received = time.monotonic()
        self.consumed += 1
        if self.packet_sink is not None:
            self.packet_sink(self.consumed, self.received, self.packet)
        return intercept.vision.decode_packet(self.packet, divisor)[0]

    def set_packet_sink(self, sink):
        self.packet_sink = sink

    def close(self, *, timeout=2):
        self.cap = None


class PipelineTests(unittest.TestCase):
    def test_detection_timing_with_camera_only_loop(self):
        class SkippingCamera(SyntheticCamera):
            def read(self, divisor=1):
                self.consumed += 1
                return super().read(divisor)

        events = []
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'detection.jsonl'
            argv = ['vision.py', '--two-dimensional', '--trace-detection-timing',
                    '--seconds', '.35', '--log', str(output)]
            with patch.object(sys, 'argv', argv), \
                 patch.object(intercept.vision, 'LatestCamera', return_value=SkippingCamera()), \
                 patch.object(intercept.vision, 'DETECTION_WARMUP_S', .02):
                self.assertIn(intercept.vision.main(), (0, 2))
            events = [json.loads(line) for line in output.read_text().splitlines()]
        samples = [entry for entry in events if entry['event'] == 'detection_timing_sample']
        summary = next(entry for entry in events if entry['event'] == 'detection_timing_summary')
        self.assertTrue(summary['complete'])
        self.assertGreater(len(samples), 1)
        self.assertEqual(summary['processed'], len(samples))
        self.assertEqual(summary['superseded_frames'], len(samples) - 1)
        self.assertEqual(summary['detected'] + summary['no_puck_fix'], len(samples))
        self.assertTrue(all(row['result_monotonic_s'] >= row['received_monotonic_s']
                            for row in samples))

    def test_detection_timing_excludes_miss_latency_from_deadline(self):
        trace = intercept.vision.DetectionTiming(1., 2.)
        trace.samples = [(1, 1., 1.01, True), (2, 1.1, 1.2, False), (3, 1.2, 1.216, True)]
        events = {}
        self.assertTrue(trace.report(lambda event, **fields: events.update({event: fields}), True))
        self.assertEqual(events['detection_timing_summary']['no_puck_fix'], 1)
        self.assertEqual(events['detection_timing_summary']['over_20_ms'], 0)
        self.assertAlmostEqual(events['detection_timing_summary']['mean_ms'], 13.)
        self.assertAlmostEqual(events['detection_timing_summary']['p95_ms'], 16.)

    def test_move_decision_benchmark_matches_replies_and_requires_pico_timing(self):
        from benchmarking.move_decision_benchmark import Benchmark

        class TimingPeer(SerialPeer):
            def write(self, data):
                packet = json.loads(data)
                self.reply(dict(type='state', t_ms=100))
                self.reply(dict(status='PREEMPTED', id=packet['id'] - 1))
                if packet['x_mm'] < 0:
                    self.reply(dict(status='ERROR', id=packet['id'], reason='out_of_bounds',
                                    decision_elapsed_us=3010))
                else:
                    self.reply(dict(status='ACCEPTED', id=packet['id']))
                return len(data)

        rows = []
        benchmark = Benchmark(client_with(TimingPeer()), SimpleNamespace(writerow=rows.append), WORKSPACE)
        ident, elapsed = benchmark.move('rejection', -1, 100, rejection=('out_of_bounds',))
        self.assertEqual((ident, elapsed), (100, 3010))
        self.assertEqual(rows[0][3:6], ('ERROR', 'out_of_bounds', 3010))
        with self.assertRaisesRegex(RuntimeError, 'Missing or invalid Pico decision timing'):
            benchmark.move('rest', 100, 100)

    def test_manual_rehome_stops_before_homing(self):
        from unittest.mock import Mock, call

        operations = Mock()
        client, workspace, settings = operations.client, {}, {'recovery_timeout_s': 15}
        with patch.object(intercept.movement, 'disable_stream', operations.disable_stream), \
             patch.object(intercept.movement, 'wait_stopped', operations.wait_stopped), \
             patch.object(intercept.homing, 'home', operations.home):
            intercept.manual_rehome(client, workspace, settings, {}, operations.emit)
        self.assertEqual(operations.mock_calls[:4], [
            call.emit('manual_rehome_started'), call.disable_stream(client),
            call.client.stop(), call.wait_stopped(client, 15),
        ])
        operations.home.assert_called_once()
        self.assertFalse(client.limit_recovery_seen)

    def test_gantry_uses_the_standalone_scoreboard_beam_filter(self):
        standalone = ROOT.parent / 'scoreboard/pico_scoreboard/goal_detector.h'
        gantry = ROOT / 'refactor-movement/gantry/goal_detector.h'
        self.assertEqual(gantry.read_bytes(), standalone.read_bytes())

    def test_scoreboard_commissioning_requires_two_separated_adc_bands(self):
        bands = dict(robot_off_edge=3000, robot_on_edge=1300, opponent_off_edge=3000, opponent_on_edge=1300)
        self.assertEqual(intercept.movement.scoreboard_bands({}), {})
        self.assertEqual(intercept.movement.scoreboard_bands({'scoreboard_power_adc': bands}), bands)
        for invalid in ({'robot_off_edge': 3000}, dict(bands, robot_on_edge=3000),
                        dict(bands, opponent_on_edge=4096)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                intercept.movement.scoreboard_bands({'scoreboard_power_adc': invalid})

    def test_scoreboard_interleaves_with_motion_and_resynchronizes_after_usb_reconnect(self):
        peer = SerialPeer()
        peer.config['scoreboard_version'] = 1
        peer.scoreboard.update(seq=4, t_ms=3000, robot=8, opponent=2)
        client = client_with(peer)
        events = []

        def emit(event, **fields):
            events.append(dict(event=event, **fields))

        intercept.sync_scoreboard(client, peer.config, emit)
        with patch.object(sys, 'argv', ['intercept.py']):
            args = intercept.parse_args()
        policy, _, _, _ = intercept.configure(args)
        controller = Controller(client, policy.meta, STATE, workspace=WORKSPACE)
        stale = dict(peer.scoreboard, seq=3, robot=7, kind='goal', side='robot')
        win = dict(peer.scoreboard, seq=5, t_ms=3100, robot=9, kind='win', side='robot', state='won')
        reset = dict(peer.scoreboard, seq=6, t_ms=5250, robot=0, opponent=0, kind='reset')
        now = time.monotonic()
        self.assertTrue(controller.target([.25, .22]))
        controller._service(now)
        controller._receive(dict(STATE, scoreboard=stale), now)
        controller._receive(dict(STATE, scoreboard=win), now)
        self.assertIsNotNone(controller.pending)
        controller._receive(json.loads(peer.readline()), now)
        self.assertIsNone(controller.pending)
        controller._receive(dict(STATE, scoreboard=reset), now)
        controller._receive(dict(STATE, scoreboard=reset), now)
        updates = controller.drain_events()
        self.assertIn('accepted', [e['event'] for e in updates])
        events.extend(e for e in updates if e['event'] == 'scoreboard')
        self.assertIsNone(controller.error)
        self.assertEqual([(e['kind'], e['robot'], e['opponent']) for e in events],
                         [('snapshot', 8, 2), ('win', 9, 2), ('reset', 0, 0)])
        self.assertGreaterEqual(events[2]['pico_ms'] - events[1]['pico_ms'], 2000)
        # Reconnecting to the same board returns its latest score, including offline goals.
        peer.scoreboard.update(seq=7, t_ms=6400, robot=1)
        intercept.sync_scoreboard(client_with(peer), peer.config, emit)
        self.assertEqual(events[-1]['robot'], 1)
        # A new Pico boot starts its sequence and score anew.
        peer.scoreboard.update(seq=1, t_ms=500, robot=0)
        intercept.sync_scoreboard(client_with(peer), peer.config, emit)
        self.assertEqual((events[-1]['seq'], events[-1]['robot']), (1, 0))
        self.assertEqual([packet['cmd'] for packet in peer.sent],
                         ['SCORE_STATE', 'MOVE', 'SCORE_STATE', 'SCORE_STATE'])

    def test_scoreboard_journal_keeps_previous_games(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'state' / 'scoreboard.jsonl'
            ScoreJournal(path).append(dict(kind='win', robot=9, opponent=3))
            ScoreJournal(path).append(dict(kind='reset', robot=0, opponent=0))
            entries = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([(entry['kind'], entry['robot']) for entry in entries], [('win', 9), ('reset', 0)])
        self.assertTrue(all(entry['received_utc'] for entry in entries))

    def test_powered_scoreboard_restores_saved_totals_and_resets_only_on_request(self):
        peer = SerialPeer()
        peer.config['scoreboard_version'] = 2
        peer.scoreboard.update(state='awaiting_restore', robot=None, opponent=None)
        events = []
        with tempfile.TemporaryDirectory() as directory:
            journal = ScoreJournal(Path(directory) / 'score.jsonl')
            journal.append(dict(kind='goal', robot=5, opponent=3))
            journal.append(dict(kind='power_unknown'))
            emit = lambda event, **fields: (journal.append(fields), events.append(fields))
            restored = intercept.sync_scoreboard(client_with(peer), peer.config, emit, journal)
            self.assertEqual((restored['robot'], restored['opponent']), (5, 3))
            self.assertEqual([packet['cmd'] for packet in peer.sent],
                             ['SCORE_STATE', 'SCORE_SET', 'SCORE_STATE'])
            reset = intercept.sync_scoreboard(client_with(peer), peer.config, emit, journal, reset=True)
            self.assertEqual((reset['robot'], reset['opponent']), (0, 0))
            self.assertEqual(journal.latest_totals(), (0, 0))
            self.assertEqual([packet['cmd'] for packet in peer.sent[-3:]],
                             ['SCORE_STATE', 'SCORE_RESET', 'SCORE_STATE'])
            journal.append(dict(kind='power_off', power='off'))
            self.assertIsNone(journal.latest_totals())
            peer.scoreboard.update(state='awaiting_restore', robot=None, opponent=None)
            unknown = intercept.sync_scoreboard(client_with(peer), peer.config, emit, journal)
            self.assertEqual(unknown['state'], 'awaiting_restore')
            self.assertEqual(peer.sent[-1]['cmd'], 'SCORE_STATE')

    def test_touchscreen_games_never_leave_the_scoreboard_waiting(self):
        class RejectsReset(SerialPeer):
            def write(self, data):
                packet = json.loads(data)
                if packet['cmd'] != 'SCORE_RESET':
                    return super().write(data)
                self.sent.append(packet)
                self.reply(dict(status='ERROR', reason='score_reset_rejected', id=packet['id']))
                return len(data)

        def sync(state, saved=None, reset_works=True, **options):
            peer = SerialPeer() if reset_works else RejectsReset()
            peer.config['scoreboard_version'] = 2
            known = state in ('playing', 'won')
            peer.scoreboard.update(state=state, robot=4 if known else None,
                                   opponent=(9 if state == 'won' else 2) if known else None)
            events = []
            with tempfile.TemporaryDirectory() as directory:
                journal = ScoreJournal(Path(directory) / 'score.jsonl')
                if saved:
                    journal.append(dict(kind='goal', robot=saved[0], opponent=saved[1]))
                update = intercept.sync_scoreboard(client_with(peer), peer.config,
                                                   lambda event, **fields: events.append(event),
                                                   journal, resolve=True, **options)
            score = update and (update['state'], update['robot'], update['opponent'])
            return score, [packet['cmd'] for packet in peer.sent], events

        # Pico rebooted with the display on: adopt the saved score, no reset.
        score, commands, events = sync('awaiting_restore', saved=(5, 3))
        self.assertEqual(score, ('playing', 5, 3))
        self.assertNotIn('SCORE_RESET', commands)
        # Nothing saved, or the display was power cycled: zero it instead of waiting for a tap.
        for state in ('awaiting_restore', 'awaiting_reset'):
            score, commands, events = sync(state)
            self.assertEqual(score, ('playing', 0, 0))
            self.assertEqual(commands, ['SCORE_STATE', 'SCORE_RESET', 'SCORE_STATE'])
            self.assertIn('scoreboard_auto_reset', events)
        # Mid-session a win stays, so the runner can end the game; a new game zeroes it.
        self.assertEqual(sync('won')[0], ('won', 4, 9))
        self.assertEqual(sync('won', new_game=True)[0], ('playing', 0, 0))
        self.assertEqual(sync('playing', new_game=True)[0], ('playing', 4, 2))
        # A failed reset is reported and play goes on without a score.
        score, commands, events = sync('awaiting_reset', reset_works=False)
        self.assertIsNone(score)
        self.assertEqual(events[-1], 'scoreboard_read_failed')

    def test_scoreboard_power_return_mid_game_zeroes_it_through_the_worker(self):
        with patch.object(sys, 'argv', ['intercept.py']):
            args = intercept.parse_args()
        policy, _, _, _ = intercept.configure(args)
        for request in (Event(), None):
            peer = SerialPeer()
            controller = Controller(client_with(peer), policy.meta, STATE, workspace=WORKSPACE,
                                    score_reset=request)
            now = time.monotonic()
            back_on = dict(peer.scoreboard, seq=1, state='awaiting_reset', kind='awaiting_reset',
                           robot=None, opponent=None)
            controller._receive(dict(STATE, scoreboard=back_on), now)
            controller._service(now)
            events = [e['event'] for e in controller.drain_events()]
            if request is None:  # not a touchscreen game: leave it waiting, as before
                self.assertEqual(peer.sent, [])
                self.assertNotIn('scoreboard_auto_reset', events)
            else:
                self.assertEqual([packet['cmd'] for packet in peer.sent], ['SCORE_RESET'])
                self.assertEqual(events, ['scoreboard', 'scoreboard_auto_reset', 'score_reset_sent'])

    def test_touchscreen_score_reset_is_sent_by_the_worker_without_faulting_play(self):
        with patch.object(sys, 'argv', ['intercept.py']):
            args = intercept.parse_args()
        policy, _, _, _ = intercept.configure(args)
        peer = SerialPeer()
        request = Event()
        controller = Controller(client_with(peer), policy.meta, STATE, workspace=WORKSPACE,
                                score_reset=request)
        now = time.monotonic()
        controller._service(now)
        self.assertEqual(peer.sent, [])
        request.set()
        self.assertTrue(controller.target([.25, .22]))
        controller._service(now)
        self.assertFalse(request.is_set())
        self.assertEqual([packet['cmd'] for packet in peer.sent], ['SCORE_RESET', 'MOVE'])
        request.set()
        controller._service(now)  # one reset at a time; this one waits for the reply
        self.assertEqual(len(peer.sent), 2)
        while peer.replies:
            controller._receive(json.loads(peer.readline()), now)
        events = [e['event'] for e in controller.drain_events()]
        self.assertEqual(events, ['score_reset_sent', 'score_reset_accepted', 'accepted'])

        # The queued second request goes out once the first is answered. A rejection,
        # e.g. with the scoreboard off, is reported and the game keeps running.
        def reject(data):
            peer.sent.append(json.loads(data))
            peer.reply(dict(status='ERROR', reason='score_reset_rejected', id=peer.sent[-1]['id']))
            return len(data)

        def no_reply(data):
            peer.sent.append(json.loads(data))
            return len(data)

        peer.write = reject
        controller._service(now)
        controller._receive(json.loads(peer.readline()), now)
        self.assertEqual(peer.sent[-1]['cmd'], 'SCORE_RESET')
        self.assertEqual([(e['event'], e.get('reason')) for e in controller.drain_events()],
                         [('score_reset_sent', None), ('score_reset_failed', 'score_reset_rejected')])
        self.assertIsNone(controller.error)

        # A reset with no reply is reported as failed without stopping the game.
        peer.write = no_reply
        request.set()
        controller._service(now)
        later = now + 1.1  # past SCORE_RESET_REPLY_S, with fresh heartbeat and telemetry
        controller.heartbeat_at = controller.state_at = later
        controller._service(later)
        self.assertEqual([e['event'] for e in controller.drain_events()],
                         ['score_reset_sent', 'score_reset_failed'])
        self.assertIsNone(controller.score_reset_sent)
        self.assertIsNone(controller.error)

    def test_accepted_score_reset_clears_the_saved_totals(self):
        with tempfile.TemporaryDirectory() as directory:
            diagnostics = intercept.Diagnostics(None, False)
            diagnostics.score_journal = ScoreJournal(Path(directory) / 'score.jsonl')
            diagnostics.emit('scoreboard', state='playing', robot=4, opponent=2)
            self.assertEqual(diagnostics.score_journal.latest_totals(), (4, 2))
            diagnostics.emit('score_reset_accepted')
            self.assertIsNone(diagnostics.score_journal.latest_totals())

    def test_winning_goal_stops_worker_and_discards_the_queued_move(self):
        class WinPeer(SerialPeer):
            def write(self, data):
                if json.loads(data)['cmd'] == 'STREAM':
                    self.reply(self.state)
                return super().write(data)

        peer = WinPeer()
        peer.state['scoreboard'] = dict(peer.scoreboard, seq=1, state='won',
                                       robot=3, opponent=9, kind='win', side='opponent')
        with patch.object(sys, 'argv', ['intercept.py']):
            args = intercept.parse_args()
        policy, _, _, _ = intercept.configure(args)
        controller = Controller(client_with(peer), policy.meta, STATE, workspace=WORKSPACE, stop_on_win=True)
        self.assertTrue(controller.target([.25, .22]))
        controller.start()
        self.assertTrue(controller.closed.wait(1))
        controller.close()
        self.assertIsNone(controller.error)
        self.assertTrue(controller.game_over)
        self.assertFalse(controller.target([.25, .22]))
        self.assertEqual([packet['cmd'] for packet in peer.sent], ['STREAM', 'STOP'])
        self.assertEqual(controller.drain_events()[0]['state'], 'won')

    def test_new_touchscreen_game_zeroes_last_games_win_then_homes(self):
        with patch.object(sys, 'argv', ['intercept.py', '--execute', '--scoreboard-game', '--seconds', '.3']):
            args = intercept.parse_args()
        policy, vision, motors, homing = intercept.configure(args)
        limits = intercept.movement.motion_limits(policy.meta)
        peer = SerialPeer()
        peer.config['scoreboard_version'] = 2
        peer.scoreboard.update(state='awaiting_restore', robot=None, opponent=None)
        events = []
        with tempfile.TemporaryDirectory() as directory:
            journal = ScoreJournal(Path(directory) / 'score.jsonl')
            journal.append(dict(kind='win', robot=4, opponent=9))
            with patch.object(intercept.movement, 'connect', return_value=client_with(peer)),                     patch.object(intercept, 'new_camera', return_value=SyntheticCamera()):
                intercept.run(args, policy, vision, motors, homing, limits,
                              lambda event, **fields: events.append((event, fields)), journal)
        commands = [packet['cmd'] for packet in peer.sent]
        # Restore the win the Pico forgot, see a finished game, zero it, then play.
        self.assertEqual([c for c in commands if c.startswith('SCORE')][:5],
                         ['SCORE_STATE', 'SCORE_SET', 'SCORE_STATE', 'SCORE_RESET', 'SCORE_STATE'])
        self.assertIn('HOME', commands)
        self.assertIn(('scoreboard_auto_reset', dict(state='won')), events)
        scores = [(f['state'], f['robot'], f['opponent']) for event, f in events if event == 'scoreboard']
        self.assertEqual(scores[0], ('playing', 0, 0))

    def test_game_stop_waits_for_idle_when_the_pico_must_finish_the_bounded_move(self):
        class BrakingPeer(SerialPeer):
            def write(self, data):
                packet = json.loads(data)
                if packet['cmd'] == 'STOP':
                    self.sent.append(packet)
                    self.state.update(moving=True, move_id=7)
                    self.reply(dict(status='ERROR', id=packet['id'], reason='stop_leaves_bounds'))
                    return len(data)
                result = super().write(data)
                self.state.pop('move_id', None)
                self.state['moving'] = False
                return result

        peer = BrakingPeer()
        client = client_with(peer)
        intercept.movement.stop_game_motion(client)
        state = intercept.movement.wait_stopped(client, 1)
        self.assertEqual(state, dict(STATE, id=peer.sent[-1]['id']))
        self.assertEqual([packet['cmd'] for packet in peer.sent], ['STOP', 'STATE', 'STATE'])

    def test_home_with_held_switch_and_transient_warning(self):
        class HeldSwitchPeer(SerialPeer):
            def write(self, data):
                packet = json.loads(data)
                if packet['cmd'] == 'HOME':
                    self.reply(dict(type='homing', id=packet['id'],
                                    event='unexpected_home_switch_cleared',
                                    unexpected_switches=[dict(name='top_right', gpio=13)]))
                    self.state = dict(STATE)
                return super().write(data)

        peer = HeldSwitchPeer()
        peer.state.update(limits=1 << 13, homed=False, position_source='unknown')
        client = client_with(peer)
        messages = []
        with patch('builtins.print') as printed:
            state = intercept.homing.home(client, WORKSPACE, dict(timeout_s=1), messages.append)
        self.assertTrue(state['homed'])
        self.assertFalse(client.safety_recovery_active)
        self.assertEqual([p['cmd'] for p in peer.sent], ['STATE', 'HOME', 'SWITCHES', 'STATE'])
        self.assertEqual(messages[0]['event'], 'unexpected_home_switch_cleared')
        self.assertIn('top_right', printed.call_args.args[0])

    def test_home_joins_existing_recovery_including_start_race(self):
        class RecoveringPeer(SerialPeer):
            def __init__(self, race):
                super().__init__()
                self.race = race
                self.state_queries = 0

            def write(self, data):
                packet = json.loads(data)
                if packet['cmd'] == 'STATE':
                    self.state_queries += 1
                    active_query = 2 if self.race else 1
                    if self.state_queries <= active_query:
                        active = self.state_queries == active_query
                        self.state.update(homed=False, position_source='unknown', moving=active,
                                          homing=active, limit_recovery_phase='settling' if active else 'idle')
                    else:
                        self.state = dict(STATE)
                if packet['cmd'] == 'HOME':
                    self.sent.append(packet)
                    self.reply(dict(id=packet['id'], status='ERROR', reason='homing_busy'))
                    return len(data)
                return super().write(data)

        for race in (False, True):
            with self.subTest(race=race):
                peer = RecoveringPeer(race)
                client = client_with(peer)
                state = intercept.homing.home(client, WORKSPACE, dict(timeout_s=1))
                self.assertTrue(state['homed'])
                self.assertFalse(client.safety_recovery_active)
                self.assertEqual(sum(p['cmd'] == 'HOME' for p in peer.sent), int(race))

    def test_motion_y_floor_clamps_targets_and_is_sent_to_pico(self):
        model = ROOT.parent / 'decision_making/hardware/models/good/good_npz/CAMPAIGN_1/xy_i05_seed202.npz'
        meta = intercept.Policy(model).meta
        limits = intercept.runtime_limits(meta, WORKSPACE, clamp=True)
        with self.assertRaisesRegex(RuntimeError, 'must support move_y_floor'):
            intercept.apply_motion_y_floor(limits, WORKSPACE, {}, 66)
        execution = intercept.apply_motion_y_floor(limits, WORKSPACE, {'move_y_floor': True}, 66)
        self.assertLess(limits['y_min'], .066)
        target = intercept.constrain_target([.33, .063], execution)
        self.assertEqual(target, [.33, .066])
        peer = SerialPeer()
        worker = Controller(client_with(peer), execution, STATE, workspace=WORKSPACE)
        self.assertTrue(worker.target(target))
        worker._service(worker.clock())
        self.assertEqual(peer.sent[-1]['min_y_mm'], 66)
        self.assertAlmostEqual(peer.sent[-1]['y_mm'], 66)

    def test_lower_firmware_y_ceiling_clamps_default_launch(self):
        args = ['intercept.py', '--execute', '--trigger-mode', 'continuous', '--seconds', '.4']
        with patch.object(sys, 'argv', args):
            args = intercept.parse_args()
        policy, vision, motors, homing = intercept.configure(args)
        peer = SerialPeer()
        peer.config['y_max'] = 629.445
        model_y_max = policy.meta['y_max']
        self.assertGreater(model_y_max, .629445)
        with patch.object(policy, 'predict', return_value=[.2, 1.]), \
                patch.object(intercept.movement, 'connect', return_value=client_with(peer)), \
                patch.object(intercept, 'new_camera', return_value=SyntheticCamera()):
            intercept.run(args, policy, vision, motors, homing,
                          intercept.movement.motion_limits(policy.meta), lambda *a, **kw: None)
        moves = [packet for packet in peer.sent if packet['cmd'] == 'MOVE']
        self.assertFalse(args.clamp_to_workspace)
        self.assertAlmostEqual(max(packet['y_mm'] for packet in moves), 629.445)
        self.assertEqual(policy.meta['y_max'], model_y_max)

    def test_pico_handles_workspace_rejection_after_boundary_telemetry(self):
        class BoundaryPeer(SerialPeer):
            def write(self, data):
                packet = json.loads(data)
                if packet['cmd'] == 'MOVE':
                    self.sent.append(packet)
                    self.reply(dict(id=packet['id'], status='ERROR', reason='out_of_bounds'))
                    return len(data)
                return super().write(data)

        with patch.object(sys, 'argv', ['intercept.py']):
            args = intercept.parse_args()
        policy, _, _, _ = intercept.configure(args)
        workspace = dict(WORKSPACE, ymax=629.445)
        limits = intercept.runtime_limits(policy.meta, workspace)
        peer = BoundaryPeer()
        peer.state.update(y_mm=629.65)
        client = client_with(peer)
        worker = Controller(client, limits, STATE, workspace=workspace)
        worker._receive(peer.state, worker.clock())
        position, _ = worker.snapshot(worker.clock())
        self.assertAlmostEqual(position[1], .62965)
        self.assertEqual(intercept.movement.idle_state(client, workspace)['y_mm'], 629.65)
        self.assertTrue(worker.target([.3, .6294]))
        worker._service(worker.clock())
        worker._receive(json.loads(peer.readline()), worker.clock())
        event, = worker.drain_events()
        self.assertEqual((event['event'], event['reason']), ('move_rejected', 'out_of_bounds'))
        with self.assertRaisesRegex(RuntimeError, 'out_of_bounds'):
            intercept.movement.move(client, [.3, .6294], workspace, 1.)
        with self.assertRaisesRegex(RuntimeError, 'Unsafe controller state'):
            worker._receive(dict(peer.state, homed=False), worker.clock())

    def test_lower_firmware_x_max_narrows_play_instead_of_refusing(self):
        with patch.object(sys, 'argv', ['intercept.py']):
            args = intercept.parse_args()
        policy, _, _, _ = intercept.configure(args)
        workspace = dict(WORKSPACE, xmax=598.076)
        self.assertGreater(policy.meta['x_max']*1000, workspace['xmax'])  # trained at 601.076
        limits = intercept.runtime_limits(policy.meta, workspace)
        self.assertAlmostEqual(limits['x_max'], .598076)
        self.assertAlmostEqual(policy.meta['x_max'], .601076)  # the model's own scaling is unchanged
        self.assertAlmostEqual(intercept.constrain_target([.65, .3], limits)[0], .598076)
        deterministic = dict(interface='deterministic_v1', action_size=4, x_min=.059864, x_max=.603076,
                             y_min=.060245, y_max=.634445, defense_y=.1)
        self.assertAlmostEqual(intercept.runtime_limits(deterministic, workspace)['x_max'], .598076)
        # A 1D policy decodes actions across its trained x range, so it still refuses.
        legacy = dict(x_min=.061864, x_max=.601076, defense_y=.1, action_size=1)
        with self.assertRaisesRegex(ValueError, 'does not contain the trained defensive segment'):
            intercept.runtime_limits(legacy, workspace)

    def test_match_v4_maps_two_actions_to_xy_motion(self):
        legacy_model = ROOT.parent / 'decision_making/hardware/models/good/good_npz/CAMPAIGN_1/xy_i05_seed202.npz'
        meta = dict(intercept.Policy(legacy_model).meta, interface='match_2d_v4',
                    action_size=2, observation_size=12, observation_schema='goal_v1', hidden_sizes=[])
        meta['defense_y'] = .066
        with tempfile.TemporaryDirectory() as temp:
            model = Path(temp) / 'match.npz'
            np.savez(model, metadata=json.dumps(meta), w0=np.zeros((2, 12)), b0=np.zeros(2))
            with patch.object(sys, 'argv', ['intercept.py', str(model), '--execute']):
                args = intercept.parse_args()
            policy, _, _, _ = intercept.configure(args)
        execution = intercept.runtime_limits(policy.meta, WORKSPACE)
        self.assertEqual(execution['defense_y'], .066)
        peer = SerialPeer()
        worker = Controller(client_with(peer), execution, STATE, workspace=WORKSPACE)
        observation = policy.observation((.3, .5, 0., -.5), (.3, .2, 0., 0.), None, 0.)
        np.testing.assert_array_equal(observation[-4:], np.zeros(4))
        xy = policy.target(policy.predict(observation))
        self.assertTrue(worker.target(xy))
        worker._service(worker.clock())
        self.assertAlmostEqual(peer.sent[-1]['x_mm'], 331.47)
        self.assertAlmostEqual(peer.sent[-1]['y_mm'], 347.345)
        self.assertEqual(peer.sent[-1]['v_mm_ms'], 0)

    def test_return_v4_uses_its_own_parking_line_and_twelve_observations(self):
        legacy_model = ROOT.parent / 'decision_making/hardware/models/good/good_npz/CAMPAIGN_1/xy_i05_seed202.npz'
        meta = dict(intercept.Policy(legacy_model).meta, interface='return_2d_v4', defense_y=.100,
                    action_size=2, observation_size=12, observation_schema='goal_v1', hidden_sizes=[])
        with tempfile.TemporaryDirectory() as temp:
            model = Path(temp) / 'return.npz'
            np.savez(model, metadata=json.dumps(meta), w0=np.zeros((2, 12)), b0=np.zeros(2))
            with patch.object(sys, 'argv', ['intercept.py', str(model), '--validate']):
                policy, camera, _, _ = intercept.configure(intercept.parse_args())
            self.assertEqual(policy.meta['defense_y'], .100)
            self.assertEqual(camera['zone_dots']['end_offset_mm'], 207.645)
            obs = policy.observation((.3, .5, 0., -.5), (.3, .1, 0., 0.), None, 0.)
            np.testing.assert_array_equal(obs[-4:], np.zeros(4))
            self.assertEqual(len(policy.target(policy.predict(obs))), 2)
            meta['action_size'] = 4
            np.savez(model, metadata=json.dumps(meta), w0=np.zeros((2, 12)), b0=np.zeros(2))
            with self.assertRaisesRegex(ValueError, 'requires goal_v1 observations and two actions'):
                intercept.Policy(model)

    def test_live_runner_rejects_model_that_requires_opponent_inputs(self):
        legacy_model = ROOT.parent / 'decision_making/hardware/models/good/good_npz/CAMPAIGN_1/xy_i05_seed202.npz'
        meta = dict(intercept.Policy(legacy_model).meta, interface='match_2d_velocity_v5',
                    action_size=4, observation_size=16, observation_schema='opponent_position_v1',
                    hidden_sizes=[])
        with tempfile.TemporaryDirectory() as temp:
            model = Path(temp) / 'opponent.npz'
            np.savez(model, metadata=json.dumps(meta), w0=np.zeros((4, 16)), b0=np.zeros(4))
            with patch.object(sys, 'argv', ['intercept.py', str(model), '--control-when-visible']):
                args = intercept.parse_args()
            with self.assertRaisesRegex(ValueError, 'Opponent-position inputs are disabled'):
                intercept.configure(args)

    def test_visible_search_begins_once_and_measured_puck_past_center_ends_trial(self):
        with patch.object(sys, 'argv', ['intercept.py', '--control-when-visible']):
            args = intercept.parse_args()
        policy, settings, _, _ = intercept.configure(args)
        self.assertAlmostEqual(args.visible_return_y_mm, 674.37)
        readings = [[.33, .61]]*3 + [None]*5 + [[.33, .61]]*2 + [[.33, .69]]
        clock = [10.]
        camera = SimpleNamespace(received=clock[0], max_age_s=.12)
        def read(divisor):
            clock[0] += .04
            camera.received = clock[0]
            return None
        camera.read = read
        controller = SimpleNamespace(
            heartbeat=lambda: None, check=lambda: None, drain_events=lambda: [],
            snapshot=lambda now: ((.33, .207645, 0., 0.), (0., 0., 0., 0.)),
            settled_at=lambda *a: False,
        )
        events = []
        from unittest.mock import Mock
        controller.target = Mock(return_value=True)
        controller.search_forward = Mock(return_value=[.33, .232645])
        with patch.object(intercept.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(intercept.vision, 'observe', side_effect=[
                    dict(puck_xy_m=puck, eligible_count=int(puck is not None)) for puck in readings
                ]):
            intercept.run_trials(args, policy, policy.meta, camera, {'matrix': np.eye(3)},
                                 settings, controller, lambda event, **fields: events.append((event, fields)),
                                 10.45, 10)
        controller.search_forward.assert_called_once_with(.025, 1)
        reasons = {fields.get('reason') for _, fields in events}
        self.assertIn('puck_past_return_line', reasons)
        self.assertIn('puck_search_reacquired', [name for name, _ in events])

    def test_continuous_policy_tracks_both_sides_and_resumes_after_loss(self):
        with patch.object(sys, 'argv', ['intercept.py', '--trigger-mode', 'continuous']):
            args = intercept.parse_args()
        policy, settings, _, _ = intercept.configure(args)
        policy.meta.update(episode_seconds=.12, control_period=.04)
        readings = [[.33, y] for y in (.98, .94, .72, .66, .66, .72, .91)]
        readings += [None] * 4 + [[.33, .95], [.34, .95]]
        steps = iter(enumerate(readings, 1))
        camera = SimpleNamespace(received=10., max_age_s=.12)

        def read(divisor):
            step, puck = next(steps)
            camera.received = 10. + step * .05
            return puck

        camera.read = read
        controller = unittest.mock.Mock()
        controller.drain_events.return_value = []
        controller.snapshot.return_value = ((.29, .35, 0., 0.), None)
        controller.target.return_value = True
        events = []
        with patch.object(intercept.time, 'monotonic', side_effect=lambda: camera.received), \
                patch.object(intercept.vision, 'observe', side_effect=lambda puck, *_, **kw: dict(puck_xy_m=puck)), \
                patch.object(policy, 'observation', wraps=policy.observation) as observation:
            intercept.run_trials(args, policy, policy.meta, camera, {'matrix': np.eye(3)},
                                 settings, controller, lambda **event: events.append(event), 10.65, 10.)
        decisions = [event for event in events if event['event'] == 'decision']
        self.assertEqual([round((event['monotonic_s'] - 10) / .05) for event in decisions],
                         [2, 3, 4, 5, 6, 7, 8, 9, 13])
        self.assertEqual([event['puck_extrapolated'] for event in decisions],
                         [False] * 6 + [True, True, False])
        self.assertGreater(decisions[-1]['elapsed_s'], policy.meta['episode_seconds'])
        self.assertEqual(observation.call_args.args[1], (.29, .35, 0., 0.))
        self.assertEqual(controller.target.call_count, len(decisions))
        controller.discard_unsent_target.assert_called_once()
        controller.search_forward.assert_not_called()
        self.assertEqual({event['event'] for event in events},
                         {'shot_started', 'decision', 'puck_tracking_lost'})

    def test_continuous_policy_retains_one_dimensional_detector_exclusion(self):
        model = ROOT.parent / 'decision_making/hardware/models/bad/interception_1d_banks_size_8.npz'
        with patch.object(sys, 'argv', ['intercept.py', str(model), '--trigger-mode', 'continuous']):
            args = intercept.parse_args()
        policy, settings, _, _ = intercept.configure(args)
        camera = SimpleNamespace(received=10., max_age_s=.12)
        y = policy.meta['defense_y'] + .115

        def read(divisor):
            camera.received += .04
            return None

        camera.read = read
        events = []
        with patch.object(intercept.time, 'monotonic', side_effect=lambda: camera.received), \
                patch.object(intercept.vision, 'observe', return_value=dict(puck_xy_m=[.33, y])) as observe:
            intercept.run_trials(args, policy, policy.meta, camera, {'matrix': np.eye(3)},
                                 settings, None, lambda **event: events.append(event), 10.11, 10.)
        self.assertAlmostEqual(observe.call_args.args[-1], policy.meta['defense_y'] + .100)
        self.assertEqual([event['event'] for event in events], ['shot_started', 'decision', 'decision'])

    def test_continuous_loss_recovery_waits_for_idle_and_rearms_for_both_controllers(self):
        corner = [.10, .58]
        # Two raw fixes amidst the misses yield one reliable position. The
        # longer middle segment lets a majority of reliable positions rearm.
        loss = [None]*13 + [[.14, .58]]*2 + [None]*13
        readings = [None]*22 + [corner]*4 + loss + [corner]*14 + loss + [corner]*4
        for mode in ('rl', 'deterministic'):
            with self.subTest(controller=mode):
                argv = ['intercept.py', '--controller', mode, '--trigger-mode', 'continuous']
                with patch.object(sys, 'argv', argv):
                    args = intercept.parse_args()
                policy, settings, _, _ = intercept.configure(args)
                policy.meta.update(episode_seconds=.12, control_period=.04)
                frames = iter(readings)
                camera = SimpleNamespace(received=0., max_age_s=.12)

                def read(divisor):
                    camera.received += .05
                    return next(frames)

                camera.read = read
                execution = dict(policy.meta, y_min=.2)
                controller = unittest.mock.Mock(workspace=WORKSPACE)
                controller.drain_events.return_value = []
                controller.snapshot.return_value = ((.30, .35, 0., 0.), None)
                controller.idle_position.side_effect = lambda t: (.30, .35) if t >= 2.48 else None
                controller.settled_at.side_effect = lambda target, t: t >= 2.60
                controller.target.return_value = True
                events = []
                if mode == 'deterministic':
                    play = policy.play(execution)
                    play.decide = unittest.mock.Mock(return_value=None)
                else:
                    play = None
                with patch.object(intercept.time, 'monotonic', side_effect=lambda: camera.received), \
                        patch.object(policy, 'play', return_value=play, create=True), \
                        patch.object(intercept.vision, 'observe',
                                     side_effect=lambda puck, *_, **kw: dict(puck_xy_m=puck)):
                    intercept.run_trials(
                        args, policy, execution, camera, {'matrix': np.eye(3)}, settings, controller,
                        lambda event, **fields: events.append((event, camera.received, fields)),
                        len(readings)*.05-.001, 10.,
                    )
                names = [name for name, _, _ in events]
                self.assertEqual(names.count('shot_started'), 1)
                self.assertEqual(names.count('stall_recovery_complete'), 2)
                self.assertNotIn('returning_to_center', names)
                self.assertNotIn('puck_search_started', names)
                recoveries = [(stamp, fields) for name, stamp, fields in events if name == 'stall_recovery_queued']
                self.assertEqual(len(recoveries), 2)
                self.assertAlmostEqual(recoveries[0][0], 2.5)
                for _, recovery in recoveries:
                    self.assertEqual(recovery['reason'], 'puck_lost')
                    x, y = recovery['target_m']
                    self.assertTrue(execution['x_min'] <= x <= execution['x_max'])
                    self.assertTrue(execution['y_min'] <= y <= execution['y_max'])
                    self.assertEqual(recovery['waypoints_m'], ((x, y),))
                if play:
                    self.assertGreater(play.decide.call_count, 2)
                    self.assertTrue(all(call.args[5] == 1.5 for call in play.decide.call_args_list))

    def test_repeat_stall_counts_requests_suppressed_by_controller(self):
        with patch.object(sys, 'argv', ['intercept.py', '--trigger-mode', 'continuous']):
            args = intercept.parse_args()
        policy, settings, _, _ = intercept.configure(args)
        camera = SimpleNamespace(received=0., max_age_s=.12)

        def read(divisor):
            camera.received += .05

        camera.read = read
        controller = unittest.mock.Mock(workspace=WORKSPACE)
        controller.drain_events.return_value = []
        controller.snapshot.return_value = ((.30, .35, 0., 0.), None)
        controller.idle_position.return_value = (.30, .35)
        controller.settled_at.side_effect = lambda target, stamp: stamp >= 1.35
        same_target = [.12, .22]
        controller.target.side_effect = lambda target, **options: target != same_target
        events = []

        def observe(*args, **kwargs):
            return dict(puck_xy_m=[.10 if camera.received < 1.4 else .125, .22])

        with patch.object(intercept.time, 'monotonic', side_effect=lambda: camera.received), \
                patch.object(policy, 'target', return_value=same_target), \
                patch.object(intercept.vision, 'observe', side_effect=observe):
            intercept.run_trials(args, policy, policy.meta, camera, {'matrix': np.eye(3)},
                                 settings, controller, lambda event, **kw: events.append((event, kw)), 2.3, 10.)
        self.assertTrue(all(not info['queued'] for event, info in events if event == 'decision'))
        [recovery] = [info for event, info in events if event == 'stall_recovery_queued']
        self.assertEqual(recovery['reason'], 'repeated_destination')
        self.assertEqual(recovery['waypoints_m'], (recovery['target_m'],))
        [arrival] = [info for event, info in events if event == 'stall_recovery_complete']
        self.assertEqual(arrival['hold_s'], .25)
        arrival_stamp = controller.settled_at.call_args.args[1]
        arrival_index = next(i for i, (event, _) in enumerate(events) if event == 'stall_recovery_complete')
        next_decision = next(info for event, info in events[arrival_index+1:] if event == 'decision')
        self.assertGreaterEqual(next_decision['monotonic_s'], arrival_stamp + .25)
        self.assertLess(next_decision['monotonic_s'], arrival_stamp + .31)

    def test_repeat_stall_requires_stationary_puck_and_rearms_on_movement(self):
        stall = PuckStall()
        for i in range(12):
            stamp = i/10
            stall.observe((.10+i*.022, .3), stamp)
            stall.request((.30, .30), stamp)
            self.assertIsNone(stall.reason(stamp))
        for start, puck in ((2., (.10, .3)), (5., (.125, .3))):
            for i in range(12):
                stamp = start+i/10
                stall.observe(puck, stamp)
                stall.request((.30+i*.0005, .30), stamp)
            self.assertEqual(stall.reason(stamp), 'repeated_destination')
            stall.handled('repeated_destination')
            stall.observe(puck, stamp+.1)
            self.assertIsNone(stall.reason(stamp+.1))

    def test_puck_loss_votes_over_the_window_for_the_last_reliable_puck_y(self):
        stall = PuckStall()
        stall.observe(None, 0.)
        self.assertIsNone(stall.reason(0.))
        for y, window in ((.149, .6), (.150, 1.)):
            stall = PuckStall()
            puck = (.10, y)
            stall.observe(puck, 0.)
            stall.observe(None, .2)
            stall.observe(puck, .4)
            stall.observe(None, window - .001)
            self.assertIsNone(stall.reason(window - .001))
            stall.observe(None, window)
            self.assertEqual(stall.reason(window), 'puck_lost')

    def test_puck_loss_requires_a_majority_and_rearms_after_a_majority_of_fixes(self):
        stall = PuckStall()
        puck = (.10, .12)
        for stamp, observation in ((0., puck), (.1, None), (.2, puck), (.3, None), (.6, puck)):
            stall.observe(observation, stamp)
        self.assertIsNone(stall.reason(.6))  # Two fixes and two misses.
        stall.observe(None, .61)
        self.assertEqual(stall.reason(.61), 'puck_lost')
        stall.handled('puck_lost')
        stall.observe(None, .7)
        stall.observe(None, .8)
        stall.observe(puck, .9)
        self.assertIsNone(stall.reason(.9))  # One fix leaves the episode handled.
        stall.observe(None, .95)
        self.assertIsNone(stall.reason(.95))
        for stamp in (1.1, 1.2, 1.3, 1.4):
            stall.observe(puck, stamp)
        self.assertIsNone(stall.reason(1.4))
        for stamp in (1.5, 1.6, 1.7, 1.8):
            stall.observe(None, stamp)
        self.assertEqual(stall.reason(1.8), 'puck_lost')

    def test_repeated_destination_still_waits_one_second_below_150_mm(self):
        stall = PuckStall()
        stall.observe((.10, .12), 0.)
        stall.request((.30, .30), 0.)
        puck = (.115, .12)
        target = (.315, .30)
        for stamp in (.6, .999):
            stall.observe(puck, stamp)
            stall.request(target, stamp)
            self.assertIsNone(stall.reason(stamp))
        stall.observe(puck, 1.)
        stall.request(target, 1.)
        self.assertEqual(stall.reason(1.), 'repeated_destination')

    def test_stationary_stall_ignores_intermittent_misses_and_restarts_on_movement(self):
        stall = PuckStall()
        stall.observe((.10, .12), 0.)
        stall.observe((.114, .12), 1.499)
        self.assertIsNone(stall.reason(1.499))
        stall.observe((.114, .12), 1.4995)
        stall.observe(None, 1.5)
        self.assertEqual(stall.reason(1.5), 'stationary_puck')
        stall.handled('stationary_puck')
        stall.observe((.114, .12), 4.)
        self.assertIsNone(stall.reason(4.))
        stall.observe((.114, .12), 5.5)
        self.assertEqual(stall.reason(5.5), 'stationary_puck')
        stall.handled('stationary_puck')

        stall.observe((.114, .12), 8.)
        stall.observe((.116, .12), 10.)
        stall.observe((.116, .12), 11.)
        self.assertIsNone(stall.reason(11.))
        stall.observe(None, 11.2)
        stall.observe((.116, .12), 11.4)
        stall.observe((.116, .12), 11.5)
        self.assertEqual(stall.reason(11.5), 'stationary_puck')

    def test_stationary_stall_yields_to_tracking_loss_even_after_loss_is_handled(self):
        stall = PuckStall()
        puck = (.10, .12)
        stall.observe(puck, 0.)
        stall.observe(puck, 1.25)
        for stamp in (1.3, 1.4, 1.5):
            stall.observe(None, stamp)
        self.assertEqual(stall.reason(1.5), 'puck_lost')
        stall.handled('puck_lost')
        self.assertIsNone(stall.reason(1.5))

    def test_stationary_stall_retries_ordered_sweeps_after_settle_and_hold_at_low_y(self):
        with patch.object(sys, 'argv', ['intercept.py', '--trigger-mode', 'continuous']):
            args = intercept.parse_args()
        policy, settings, _, _ = intercept.configure(args)
        camera = SimpleNamespace(received=0., max_age_s=.12)

        def read(divisor):
            camera.received += .05

        camera.read = read
        controller = unittest.mock.Mock(workspace=WORKSPACE)
        controller.drain_events.return_value = []
        start_position = (.30, .08)
        puck = (.10, .12)
        controller.snapshot.return_value = ((*start_position, 0., 0.), None)
        first_sweep = recovery_waypoints(puck, start_position, policy.meta, WORKSPACE, True,
                                         stationary_sweep=True)
        second_sweep = recovery_waypoints(puck, first_sweep[-1], policy.meta, WORKSPACE, True,
                                          stationary_sweep=True)
        controller.idle_position.side_effect = [start_position, first_sweep[-1]]
        sent = []

        def send_target(target, **options):
            if target in first_sweep or target in second_sweep:
                sent.append((target, camera.received))
                return True
            return False

        controller.settled_at.side_effect = lambda target, now: now >= sent[-1][1] + .5
        controller.target.side_effect = send_target
        events = []

        def observe(*args, **kwargs):
            visible = round(camera.received / .05) % 10 != 0
            return dict(puck_xy_m=puck if visible else None)

        with patch.object(intercept.time, 'monotonic', side_effect=lambda: camera.received), \
                patch.object(policy, 'target', side_effect=lambda action: [.2 if round(camera.received/.05) % 2 else .4, .22]), \
                patch.object(intercept.vision, 'observe', side_effect=observe):
            intercept.run_trials(args, policy, policy.meta, camera, {'matrix': np.eye(3)}, settings,
                                 controller, lambda event, **kw: events.append((event, camera.received, kw)),
                                 6.4, 10.)
        [start] = [stamp for event, stamp, _ in events if event == 'shot_started']
        first, second = [(stamp, info) for event, stamp, info in events if event == 'stall_recovery_queued']
        completed, _ = [stamp for event, stamp, _ in events if event == 'stall_recovery_complete']
        self.assertGreaterEqual(first[0] - start, 1.5)
        self.assertLess(first[0] - start, 1.55)
        self.assertGreaterEqual(second[0] - completed, 1.75)
        self.assertLess(second[0] - completed, 1.9)
        self.assertEqual([info['reason'] for _, info in (first, second)], ['stationary_puck'] * 2)
        self.assertEqual(tuple(info['waypoints_m'] for _, info in (first, second)), (first_sweep, second_sweep))
        self.assertEqual(tuple(goal for goal, _ in sent), first_sweep + second_sweep)
        self.assertTrue(all(second[1] >= first[1] + .5 for first, second in zip(sent, sent[1:])))

    def test_stationary_sweep_changes_y_then_x_toward_the_farther_bounds(self):
        limits = dict(x_min=.07, x_max=.64, y_min=.065, y_max=.65)
        far_x = WORKSPACE['xmax']/1000 - .005
        far_y = WORKSPACE['ymax']/1000 - .005
        near_x, near_y = limits['x_min'] + .005, limits['y_min'] + .005
        puck = (.10, .12)
        self.assertEqual(recovery_waypoints(puck, (.08, .08), limits, WORKSPACE, True, stationary_sweep=True),
                         ((.08, far_y), (far_x, far_y)))
        self.assertEqual(recovery_waypoints(puck, (far_x, far_y), limits, WORKSPACE, True, stationary_sweep=True),
                         ((far_x, near_y), (near_x, near_y)))

    def test_one_dimensional_recovery_moves_along_the_defensive_line(self):
        limits = dict(x_min=.02, x_max=.64, defense_y=.207645)
        position = (.33, limits['defense_y'])
        with patch('stall.random.uniform', return_value=.24):
            self.assertEqual(recovery_waypoints((.12, .4), position, limits, WORKSPACE, False), (.24,))
        high_x, = recovery_waypoints((.12, .13), position, limits, WORKSPACE, False)
        self.assertAlmostEqual(high_x, WORKSPACE['xmax']/1000 - .005)
        self.assertEqual(recovery_waypoints((.12, .4), position, limits, WORKSPACE, False,
                                            stationary_sweep=True), (high_x,))

    def test_low_stall_waypoints_use_the_opposite_rail_and_lowest_allowed_y(self):
        limits = dict(x_min=.07, x_max=.64, y_min=.065, y_max=.60)
        far_x = WORKSPACE['xmax']/1000 - .005
        self.assertEqual(recovery_waypoints((.07, .4), (.08, .07), limits, WORKSPACE, True),
                         ((.08, .075), (far_x, .075), (far_x, .065)))
        near_x = limits['x_min'] + .005
        self.assertEqual(recovery_waypoints((.59, .13), (.59, .16), limits, WORKSPACE, True),
                         ((near_x, .16), (near_x, .065)))
        raised = dict(limits, y_min=.12)
        self.assertEqual(recovery_waypoints((.07, .13), (.08, .12), raised, WORKSPACE, True),
                         ((.08, .125), (far_x, .125), (far_x, .12)))
        with patch('stall.random.uniform', side_effect=[.45, .35]):
            self.assertEqual(recovery_waypoints((.07, .15), (.08, .15), limits, WORKSPACE, True),
                             ((.45, .35),))

    def test_low_stall_resumes_policy_only_after_all_waypoints_settle(self):
        with patch.object(sys, 'argv', ['intercept.py', '--trigger-mode', 'continuous']):
            args = intercept.parse_args()
        policy, settings, _, _ = intercept.configure(args)
        execution = dict(policy.meta, y_min=.065)
        position = (.1, .07)
        puck = (.1, .12)
        waypoints = recovery_waypoints(puck, position, execution, WORKSPACE, True)
        self.assertEqual(len(waypoints), 3)
        camera = SimpleNamespace(received=0., max_age_s=.12)

        def read(divisor):
            camera.received += .05

        camera.read = read
        controller = unittest.mock.Mock(workspace=WORKSPACE)
        controller.drain_events.return_value = []
        controller.snapshot.return_value = ((*position, 0., 0.), None)
        controller.idle_position.return_value = position
        sent = []

        def target(goal, **options):
            if goal in waypoints:
                sent.append((goal, camera.received))
                return True
            return False

        controller.target.side_effect = target
        controller.settled_at.side_effect = lambda goal, now: now >= sent[-1][1] + .1
        events = []

        def observe(*args, **kwargs):
            return dict(puck_xy_m=puck if camera.received < 1.4 else (.125, .12))

        with patch.object(intercept.time, 'monotonic', side_effect=lambda: camera.received), \
                patch.object(policy, 'target', return_value=[.12, .22]), \
                patch.object(intercept.vision, 'observe', side_effect=observe):
            intercept.run_trials(args, policy, execution, camera, {'matrix': np.eye(3)}, settings,
                                 controller, lambda event, **kw: events.append((event, camera.received, kw)),
                                 2.3, 10.)
        self.assertEqual(tuple(goal for goal, _ in sent), waypoints)
        self.assertTrue(all(second[1] >= first[1] + .1 for first, second in zip(sent, sent[1:])))
        [completed] = [(stamp, info) for event, stamp, info in events if event == 'stall_recovery_complete']
        self.assertEqual(completed[1]['target_m'], waypoints[-1])
        self.assertGreaterEqual(completed[0], sent[-1][1] + .1)
        next_decision = next(stamp for event, stamp, _ in events if event == 'decision' and stamp > sent[0][1])
        self.assertGreaterEqual(next_decision, completed[0] + .25)

    def test_tracking_loss_discards_only_the_unsent_target(self):
        peer = SerialPeer()
        client = client_with(peer)
        policy = intercept.Policy(ROOT.parent / 'decision_making/hardware/models/good/good_npz/CAMPAIGN_1/xy_i05_seed202.npz')
        state = dict(STATE, x_mm=330., y_mm=policy.meta['defense_y'] * 1000.)
        controller = Controller(client, policy.meta, state)
        self.assertTrue(controller.target((.32, policy.meta['defense_y']), decision_id=7))
        controller.discard_unsent_target()
        self.assertIsNone(controller.queued)
        self.assertFalse(peer.sent)
        self.assertEqual(controller.drain_events(), [
            dict(event='trajectory_skip', decision_id=7, connection_generation=0,
                 reason='puck_tracking_lost'),
        ])
        controller.pending = dict(id=42, sent=10.)
        controller.discard_unsent_target()
        self.assertEqual(controller.pending, dict(id=42, sent=10.))
        self.assertFalse(peer.sent)

    def test_forward_search_uses_idle_state_and_caps_y(self):
        peer = SerialPeer()
        client = client_with(peer)
        clock = [10.]
        policy = intercept.Policy(ROOT.parent / 'decision_making/hardware/models/good/good_npz/CAMPAIGN_1/xy_i05_seed202.npz')
        state = dict(STATE, x_mm=330., y_mm=620.)
        worker = Controller(client, policy.meta, state, workspace=WORKSPACE, clock=lambda: clock[0])
        self.assertIsNone(worker.search_forward(.025, 1))
        clock[0] += .05
        worker.state_at = clock[0]
        target = worker.search_forward(.025, 1)
        self.assertAlmostEqual(target[1], policy.meta['y_max'])
        worker._service(clock[0])
        self.assertAlmostEqual(peer.sent[-1]['x_mm'], 330)
        self.assertAlmostEqual(peer.sent[-1]['t_ms'], 1000)
        self.assertEqual(peer.sent[-1]['v_mm_ms'], 0)

    def test_camera_timing_predicts_first_contact_and_rejects_misses(self):
        puck = (.33, .86, 0., -1.)
        self.assertAlmostEqual(intercept.contact_time(puck, (.33, .30), .06, 1.), .50)
        self.assertIsNone(intercept.contact_time(puck, (.50, .30), .06, 1.))
        self.assertIsNone(intercept.contact_time(puck, (.33, .30), .06, .4))
        self.assertIsNone(intercept.contact_time((.33, .86, 0., 1.), (.33, .30), .06, 1.))

    def test_camera_deadline_uses_dispatch_time_and_drops_expired_move(self):
        peer = SerialPeer()
        client = client_with(peer)
        clock = [10.]
        model = intercept.Policy(ROOT.parent / 'decision_making/hardware/models/good/good_npz/CAMPAIGN_1/xy_i05_seed202.npz')
        worker = Controller(client, model.meta, STATE, workspace=WORKSPACE, clock=lambda: clock[0])
        self.assertTrue(worker.target([.33, .30], goal=(.33, 1.35), arrival_speed=.2,
                                      arrival_deadline=10.30))
        clock[0] = 10.05
        worker._service(clock[0])
        self.assertAlmostEqual(peer.sent[-1]['t_ms'], 250)
        self.assertAlmostEqual(peer.sent[-1]['angle_rad'], math.pi/2)
        worker.pending = None
        self.assertTrue(worker.target([.33, .30], arrival_deadline=10.06))
        worker._service(clock[0])
        self.assertEqual(len(peer.sent), 1)
        self.assertEqual(worker.drain_events()[0]['event'], 'camera_timing_skipped')

    def test_pico_scan_selects_by_identity_and_rejects_ambiguity(self):
        devices = [
            SimpleNamespace(vid=0x1234, device='/dev/ttyACM0', serial_number='other'),
            SimpleNamespace(vid=0x2e8a, device='/dev/ttyACM1', serial_number='gantry'),
        ]
        ports = SimpleNamespace(comports=lambda: devices)
        with patch.dict(sys.modules, {'serial.tools': SimpleNamespace(list_ports=ports)}):
            self.assertEqual(intercept.movement.pico_port(), '/dev/ttyACM1')
            devices.append(SimpleNamespace(vid=0x2e8a, device='/dev/ttyACM2', serial_number='second'))
            with self.assertRaisesRegex(RuntimeError, 'Multiple Pico'):
                intercept.movement.pico_port()
            devices[1].device = '/dev/ttyACM3'
            self.assertEqual(intercept.movement.pico_port('gantry'), '/dev/ttyACM3')

    def test_missing_port_waits_before_startup(self):
        peer = SerialPeer()
        client = client_with(peer)
        events = []
        with patch.object(intercept.movement, 'connect', side_effect=[
            FileNotFoundError(errno.ENOENT, 'Missing tty'), client,
        ]), patch.object(intercept.movement.time, 'sleep'):
            result = intercept.movement.connect_when_available(
                intercept.movement.load_settings(), lambda event, **fields: events.append(event)
            )
        self.assertIs(result, client)
        self.assertEqual(events, ['waiting_for_pico_usb'])
        self.assertEqual(peer.sent, [])

    def test_reconnect_rejects_a_pico_that_lost_home(self):
        peer = SerialPeer()
        peer.state.update(homed=False, position_source='unknown', limit_recovery_phase='idle')
        client = client_with(peer)
        with self.assertRaisesRegex(RuntimeError, 'switch-homed'):
            intercept.prepare_recovery(client, WORKSPACE, intercept.movement.load_settings())
        self.assertNotIn('MOVE', [packet['cmd'] for packet in peer.sent])
        self.assertNotIn('HOME', [packet['cmd'] for packet in peer.sent])

    def test_reconnect_uptime_compares_state_samples(self):
        for before, after, expected in (
            (120000, 123000, 'uptime_continued'),
            (120000, 2400, 'likely_reset'),
            (1, 2500, 'inconclusive'),
            ((1 << 32) - 2000, 1000, 'inconclusive'),
            (None, 2500, 'inconclusive'),
        ):
            with self.subTest(before=before, after=after):
                peer = SerialPeer()
                peer.state['t_ms'] = after
                client = client_with(peer)
                events = []
                with patch.object(intercept.time, 'monotonic', return_value=13.):
                    intercept.report_reconnect_uptime(
                        client, before, 10.,
                        lambda event, **fields: events.append((event, fields)),
                    )
                [(event, fields)] = events
                self.assertEqual(event, 'pico_reconnect_uptime')
                self.assertEqual(fields['before_t_ms'], before)
                self.assertEqual(fields['after_t_ms'], after)
                self.assertEqual(fields['host_elapsed_ms'], 3000)
                self.assertEqual(fields['result'], expected)
                self.assertEqual([packet['cmd'] for packet in peer.sent], ['STATE'])

    def test_reset_rehome_runs_without_terminal_input(self):
        peer = SerialPeer()
        peer.state.update(homed=False, position_source='unknown', limit_recovery_phase='idle')
        client = client_with(peer)
        settings = intercept.homing.load_settings()
        events = []
        with patch.object(sys.stdin, 'isatty', return_value=False), \
                patch('builtins.input', side_effect=AssertionError('No operator input expected')), \
                patch.object(intercept.homing, 'home') as home:
            intercept.rehome_after_reset(client, WORKSPACE, settings, float('inf'),
                                         lambda event, **fields: events.append(event))
            home.assert_called_once()
        self.assertEqual(events, ['automatic_rehome', 'automatic_rehome_complete'])
        self.assertEqual([packet['cmd'] for packet in peer.sent], ['STATE', 'SWITCHES'])

    def test_reset_rehome_skips_firmware_limit_recovery_and_expired_session(self):
        peer = SerialPeer()
        peer.state.update(homed=False, position_source='unknown', limit_recovery_phase='failed')
        client = client_with(peer)
        settings = intercept.homing.load_settings()
        with patch.object(intercept.homing, 'home') as home:
            intercept.rehome_after_reset(client, WORKSPACE, settings, float('inf'),
                                         lambda *args, **kw: None)
            peer.state['limit_recovery_phase'] = 'idle'
            with self.assertRaisesRegex(RuntimeError, 'Session expired'):
                intercept.rehome_after_reset(client, WORKSPACE, settings, 0,
                                             lambda *args, **kw: None)
            home.assert_not_called()

    def test_partial_green_retains_recent_center_only_with_visible_support(self):
        vision = intercept.vision
        settings = vision.load_settings(vision.DEFAULT_CONFIG)
        detector = vision.PaddleReporter(settings['opponent_paddle'], 1)
        image = np.zeros((240, 320, 3), np.uint8)
        cv2.circle(image, (130, 120), 30, (0, 255, 0), -1)
        partial = image.copy()
        partial[:, 133:] = 0
        now = time.monotonic()
        with patch('builtins.print') as output:
            detector.report(image, np.eye(3), settings['table'], now-1, 2)
            self.assertIn('x=130.0 mm', output.call_args.args[0])
            detector.report(partial, np.eye(3), settings['table'], now, 2)
            self.assertIn('x=130.0 mm · y=120.0 mm · estimated (partial view)', output.call_args.args[0])
            detector.report(np.zeros_like(image), np.eye(3), settings['table'], now+.1, 2)
            self.assertIn('no green', output.call_args.args[0])

    def test_live_opponent_tracking_only_samples_when_enabled(self):
        vision = intercept.vision
        packet = SyntheticCamera().packet

        class Camera(vision.LatestCamera):
            def read(self, divisor=1):
                self.latest = packet, time.monotonic()
                self.sequence += 1
                return super().read(divisor)

        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / 'vision.json'
            enabled_config = json.loads(vision.DEFAULT_CONFIG.read_text())
            enabled_config['opponent_paddle']['enabled'] = True
            config.write_text(json.dumps(enabled_config))
            for flags, enabled in (([], False), (['--opponent-tracking'], True),
                                   (['--vision-config', str(config)], True),
                                   (['--vision-config', str(config), '--no-opponent-tracking'], False)):
                with self.subTest(flags=flags), patch.object(sys, 'argv', ['intercept.py', *flags]):
                    args = intercept.parse_args()
                    _, settings, _, _ = intercept.configure(args)
                    camera = Camera('0', 1280, 720, 120, 1, .12)
                    camera.decoded_capture = False
                    with patch.object(vision, 'PaddleReporter') as reporter:
                        vision.calibrate(camera, settings)
                        camera.read(2)
                        self.assertEqual(reporter.called, enabled)
                        self.assertEqual(reporter.return_value.sample.called, enabled)

    def test_reduced_decode_detects_geometry_changes_hidden_by_rounding(self):
        _, packet = cv2.imencode('.jpg', np.zeros((720, 1279, 3), np.uint8))
        with self.assertRaisesRegex(RuntimeError, 'Camera image size changed'):
            intercept.vision.decode_packet(packet, 2)

    def test_yuyv_negotiates_raw_capture_and_bypasses_jpeg_decode(self):
        vision = intercept.vision
        camera = vision.LatestCamera('/dev/video0', 4, 2, 120, camera_format='YUYV')
        camera.decoded_capture = False
        frame = np.tile(np.array([82, 90, 82, 240], np.uint8), (2, 2)).reshape(2, 4, 2)
        fourcc = cv2.VideoWriter_fourcc(*'YUYV')
        with patch.object(vision.cv2, 'VideoCapture') as capture, \
                patch.object(vision, 'decode_packet') as decode:
            backend = capture.return_value
            backend.get.side_effect = [4, 2, 120, fourcc]
            backend.read.side_effect = [(True, frame), (False, None)]
            camera._open_v4l2('/dev/video0')
            backend.set.assert_any_call(cv2.CAP_PROP_FOURCC, fourcc)
            backend.set.assert_any_call(cv2.CAP_PROP_CONVERT_RGB, 0)
            camera._capture()
            self.assertEqual(camera.sequence, 1)
            camera.error = None
            result = camera.read(2)
            self.assertEqual(result.shape, (1, 2, 3))
            self.assertGreater(int(result[0, 0, 2]), 240)
            self.assertEqual(camera.decode_strategy, 'yuyv-to-bgr')
            self.assertIsNotNone(camera.received)
            decode.assert_not_called()

    def test_trajectory_recorder_accepts_yuyv_without_reducing_camera_rate(self):
        argv = ['intercept.py', '--execute', '--trace-trajectories', '--log', 'test.jsonl',
                '--record-video', 'footage', '--camera-format', 'YUYV']
        with patch.object(sys, 'argv', argv):
            args = intercept.parse_args()
        _, settings, _, _ = intercept.configure(args)
        self.assertEqual(settings['camera']['format'], 'YUYV')
        self.assertEqual(settings['camera']['fps'], 120)

    def test_yuyv_trajectory_video_encodes_one_frame_per_60_fps_slot(self):
        with tempfile.TemporaryDirectory() as directory:
            capture = Path(directory) / 'recording'
            recorder = intercept.VideoRecorder(capture, 4, 2, 120, camera_format='YUYV', seconds=1.,
                                               max_fps=intercept.TRAJECTORY_VIDEO_FPS)
            packet = np.zeros((2, 4, 2), dtype=np.uint8)
            for index in range(120):
                recorder.offer(1, index + 1, 100. + index / 120, packet)
            self.assertEqual(recorder.close()['written_frames'], 60)
            metadata = json.loads((capture / 'metadata.json').read_text())
            self.assertEqual((metadata['source_fps'], metadata['fps']), (120, 60))
            with (capture / 'frames.csv').open() as stream:
                self.assertEqual([int(row['frame']) for row in csv.DictReader(stream)], list(range(1, 121, 2)))
            video = (capture / 'frames.mjpg').read_bytes()
            self.assertEqual(cv2.imdecode(np.frombuffer(video, np.uint8), cv2.IMREAD_COLOR).shape, (2, 4, 3))

    def test_full_startup_visible_policy_and_stop(self):
        args = ['intercept.py', '--execute', '--control-when-visible', '--seconds', '.45',
                '--aim-at-goal']
        with patch.object(sys, 'argv', args):
            args = intercept.parse_args()
        policy, vision, motors, homing = intercept.configure(args)
        limits = intercept.movement.motion_limits(policy.meta)
        peer = SerialPeer()
        client = client_with(peer)
        events = []
        with patch.object(intercept.movement, 'connect', return_value=client), \
                patch.object(intercept, 'new_camera', return_value=SyntheticCamera()):
            intercept.run(args, policy, vision, motors, homing, limits,
                          lambda event, **fields: events.append((event, fields)))
        names = [name for name, _ in events]
        self.assertFalse(any(name.startswith('detection_timing_') for name in names))
        self.assertLess(names.index('homed'), names.index('calibrated'))
        self.assertLess(names.index('ready'), names.index('shot_started'))
        self.assertIn('accepted', names)
        commands = [packet['cmd'] for packet in peer.sent]
        self.assertLess(commands.index('HOME'), commands.index('LIMITS'))
        self.assertLess(commands.index('LIMITS'), commands.index('MOVE'))
        self.assertEqual(commands[-1], 'STOP')
        moves = [item for item in peer.sent if item['cmd'] == 'MOVE']
        self.assertFalse(any('trace_trajectory' in packet for packet in moves))
        self.assertEqual(moves[0].get('v_mm_ms', 0), 0)
        goal_x, goal_y = vision['table']['width_mm']/2, vision['table']['length_mm']
        aimed = [item for item in moves[1:] if item.get('v_mm_ms', 0) > 0]
        self.assertTrue(aimed)
        for item in aimed:
            self.assertAlmostEqual(item['v_mm_ms'], .2)
            self.assertAlmostEqual(
                item['angle_rad'], math.atan2(goal_y-item['y_mm'], goal_x-item['x_mm'])
            )
        requests = {item['id']: item for item in aimed}
        for name, fields in events:
            if name == 'accepted' and fields['id'] in requests:
                self.assertAlmostEqual(fields['arrival_angle_rad'], requests[fields['id']]['angle_rad'])
                self.assertAlmostEqual(fields['arrival_speed_m_s'], .2)

    def test_live_policy_capture_records_committed_move_and_clamping(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / 'trace.jsonl'
            recording = root / 'footage'
            settings = json.loads((ROOT / 'refactor-intercept/settings.json').read_text())
            settings['model'] = str(ROOT.parent / 'decision_making/hardware/models/good/good_npz/CAMPAIGN_1/xy_i05_seed202.npz')
            settings['min_motion_y_mm'] = 200.
            settings_file = root / 'settings.json'
            settings_file.write_text(json.dumps(settings))
            args = ['intercept.py', '--execute', '--camera-format', 'MJPG', '--control-when-visible', '--seconds', '.32',
                    '--clamp-to-workspace', '--trace-trajectories', '--log', str(log),
                    '--record-video', str(recording), '--config', str(settings_file), '--paddle-only']
            with patch.object(sys, 'argv', args):
                args = intercept.parse_args()
            policy, vision, motors, homing = intercept.configure(args)
            policy.meta['best_success_rate'] = -math.inf
            limits = intercept.movement.motion_limits(policy.meta)
            peer = SerialPeer(trace=True)
            peer.config['move_y_floor'] = True
            client = client_with(peer)
            diagnostics = intercept.Diagnostics(log, False, True)
            try:
                with patch.object(policy, 'predict', return_value=[.2, -1.]), \
                        patch.object(intercept.movement, 'connect', return_value=client), \
                        patch.object(intercept, 'new_camera', return_value=SyntheticCamera()):
                    intercept.run(args, policy, vision, motors, homing, limits, diagnostics.emit)
            finally:
                diagnostics.close()
            comparisons = compare(log)
            events = [json.loads(line) for line in log.read_text().splitlines()]
            ready = next(event for event in events if event['event'] == 'ready')
            self.assertIsNone(ready['policy']['best_success_rate'])
            self.assertIsNone(ready['execution_limits']['best_success_rate'])
            self.assertEqual(policy.meta['best_success_rate'], -math.inf)
            with (recording / 'frames.csv').open() as stream:
                frames = {(int(row['segment']), int(row['frame'])) for row in csv.DictReader(stream)}
            self.assertTrue(frames)
            self.assertTrue((recording / 'frames.mjpg').read_bytes().startswith(b'\xff\xd8'))
            metadata = json.loads((recording / 'metadata.json').read_text())
            self.assertIn(metadata['capture_id'], {event.get('capture_id') for event in events})
            status = next(event for event in events if event['event'] == 'trajectory_video_finished')
            self.assertEqual(status['written_frames'], len(frames))
            self.assertEqual(status['dropped_frames'], 0)
            for item in comparisons:
                decision = item.decision
                self.assertEqual(decision['video_segment'], 1)
                self.assertGreaterEqual(decision['video_frame'], min(frame for _, frame in frames))
        accepted = next(item for item in comparisons if item.outcome == 'accepted')
        row = accepted.row()
        self.assertLess(row['model_y_mm'], 200)
        self.assertEqual(row['wire_y_mm'], 200)
        self.assertAlmostEqual(row['scheduled_y_mm'], 200)
        self.assertEqual(row['completion'], 'done')
        moves = [packet for packet in peer.sent if packet['cmd'] == 'MOVE']
        self.assertNotIn('trace_trajectory', moves[0])
        self.assertTrue(moves[1]['trace_trajectory'])
        self.assertTrue(any(item.skip_reason == 'unchanged_target' for item in comparisons))

    def test_trace_checks_firmware_before_home(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'trace.jsonl'
            args = ['intercept.py', '--execute', '--trace-trajectories', '--log', str(log)]
            with patch.object(sys, 'argv', args):
                args = intercept.parse_args()
            policy, vision, motors, homing = intercept.configure(args)
            peer = SerialPeer()
            with patch.object(intercept.movement, 'connect', return_value=client_with(peer)), \
                    patch.object(intercept, 'new_camera', return_value=SyntheticCamera()):
                with self.assertRaisesRegex(RuntimeError, 'trajectory trace version 1'):
                    intercept.run(args, policy, vision, motors, homing,
                                  intercept.movement.motion_limits(policy.meta), lambda *args, **kwargs: None)
        self.assertFalse(any(packet['cmd'] in ('HOME', 'MOVE') for packet in peer.sent))

    def test_limit_recovery_keeps_recording_on_the_same_camera(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / 'video'
            with patch.object(sys, 'argv', ['intercept.py', '--execute', '--camera-format', 'MJPG', '--trace-trajectories',
                                           '--record-video', str(video), '--log', str(root / 'log')]):
                args = intercept.parse_args()
            policy, vision, motors, homing = intercept.configure(args)
            peer = SerialPeer(trace=True)
            camera = SyntheticCamera()
            events = []
            prepare = intercept.prepare_recovery

            def recover(*recovery_args):
                for _ in range(8):
                    camera.read()
                prepare(*recovery_args)

            def trials(args, policy, execution, camera, profile, settings, controller, emit, *a, **kw):
                camera.read()
                if controller.connection_generation == 1:
                    peer.reply(dict(id=42, status='ERROR', reason='limit_switch', switch='top_right'))
                    deadline = time.monotonic() + .08
                    while time.monotonic() < deadline:
                        controller.check()
                        time.sleep(.005)
                    self.fail('The worker did not stop on the simulated limit trip')
                for _ in range(4):
                    camera.read()

            with patch.object(intercept.movement, 'connect', return_value=client_with(peer)), \
                    patch.object(intercept, 'new_camera', return_value=camera) as open_camera, \
                    patch.object(intercept, 'run_trials', side_effect=trials), \
                    patch.object(intercept, 'prepare_recovery', side_effect=recover):
                intercept.run(args, policy, vision, motors, homing, intercept.movement.motion_limits(policy.meta),
                              lambda event, **fields: events.append(dict(event=event, **fields)))
            open_camera.assert_called_once()
            trip, = [event for event in events if event['event'] == 'trajectory_limit_trip']
            self.assertEqual((trip['switch'], trip['move_id'], trip['video_segment']), ('top_right', 42, 1))
            self.assertGreaterEqual(trip['mallet_age_ms'], 0)
            self.assertGreater(trip['mallet_x_mm'], 0)
            resumed = next(event['monotonic_s'] for event in events if event.get('phase') == 'resumed')
            with (video / 'frames.csv').open() as stream:
                frames = list(csv.DictReader(stream))
            self.assertEqual({frame['segment'] for frame in frames}, {'1'})
            timestamps = [float(frame['monotonic_s']) for frame in frames]
            self.assertGreaterEqual(sum(trip['monotonic_s'] <= stamp < resumed for stamp in timestamps), 2)
            self.assertGreater(timestamps[-1], resumed)

    def test_video_recorder_drops_frames_when_writer_cannot_keep_up(self):
        writing, release = Event(), Event()

        class WaitingPacket:
            def tobytes(self):
                writing.set()
                release.wait(timeout=2)
                return b'\xff\xd8\xff\xd9'

        with tempfile.TemporaryDirectory() as directory:
            capture = Path(directory) / 'recording'
            recorder = intercept.VideoRecorder(capture, 320, 240, 120, queue_size=1)
            packet = WaitingPacket()
            try:
                recorder.offer(1, 1, 1., packet)
                self.assertTrue(writing.wait(timeout=1))
                recorder.offer(1, 2, 1.04, packet)
                recorder.offer(1, 3, 1.08, packet)
            finally:
                release.set()
                status = recorder.close()
            self.assertEqual(status, dict(written_frames=2, dropped_frames=1, pending_frames=0, error=None))
            with (capture / 'frames.csv').open() as stream:
                self.assertEqual([int(row['frame']) for row in csv.DictReader(stream)], [1, 2])

    def test_trace_preserves_velocity_and_timing_and_matches_replies_after_reconnect(self):
        meta = intercept.Policy(ROOT.parent / 'decision_making/hardware/models/good/good_npz/CAMPAIGN_1/xy_i05_seed202.npz').meta
        events = [dict(event='trajectory_trace_started', version=1)]
        for generation, size in ((1, 4), (2, 5)):
            target = (.33, .25, .08, -.02)
            if size == 5:
                target += (.4,)
            clock = [0.]
            peer = SerialPeer(trace=True)
            worker = Controller(client_with(peer), dict(meta, action_size=size, arrival_time_range_s=[.1, 1.]),
                                STATE, workspace=WORKSPACE, clock=lambda: clock[0],
                                connection_generation=generation)
            events.append(dict(event='decision', decision_id=generation, action=target,
                               model_xy_m=target[:2], model_velocity_m_s=target[2:4],
                               model_duration_s=target[4] if size == 5 else None,
                               monotonic_s=0., queue_requested_monotonic_s=0.))
            aim = dict(goal=(.33, .8), arrival_speed=.2) if size == 5 else {}
            self.assertTrue(worker.target(target, decision_id=generation, **aim))
            worker._service(0.)
            sent = peer.sent[-1]
            if generation == 1:
                worker._receive(dict(id=sent['id'], status='ERROR', reason='no_solution'), .01)
            else:
                worker._receive(json.loads(peer.replies.popleft()), .01)
                # The next, non-policy MOVE preempts the accepted traced MOVE.
                self.assertTrue(worker.target((.34, .25)))
                worker._service(.02)
                self.assertNotIn('trace_trajectory', peer.sent[-1])
                worker._receive(dict(id=sent['id'], status='PREEMPTED'), .02)
            events.extend(worker.drain_events())

        with tempfile.TemporaryDirectory() as directory:
            capture = Path(directory) / 'trace.jsonl'
            capture.write_text(''.join(json.dumps(event) + '\n' for event in events))
            rejected, accepted = (item.row() for item in compare(capture))
        self.assertEqual(rejected['move_id'], accepted['move_id'])
        self.assertEqual(rejected['outcome'], 'rejected')
        self.assertEqual(rejected['reason'], 'no_solution')
        self.assertIsNone(rejected['scheduled_x_mm'])
        self.assertAlmostEqual(rejected['wire_vx_mm_s'], 80.)
        self.assertAlmostEqual(rejected['wire_vy_mm_s'], -20.)
        self.assertIsNone(rejected['model_duration_error_ms'])
        self.assertEqual(accepted['completion'], 'preempted')
        self.assertAlmostEqual(accepted['wire_vx_mm_s'], 0.)
        self.assertAlmostEqual(accepted['wire_vy_mm_s'], 200.)
        self.assertEqual(accepted['model_duration_ms'], 400.)
        self.assertEqual(accepted['wire_duration_ms'], 400.)

    def test_deterministic_stages_and_strikes_through_existing_worker(self):
        original = ROOT / 'refactor-intercept/deterministic.json'
        config = json.loads(original.read_text())
        config['geometry_verified'] = True  # Synthetic rink and Pico only.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'deterministic.json'
            path.write_text(json.dumps(config))
            with patch.object(sys, 'argv', [
                'intercept.py', '--controller', 'deterministic', '--execute',
                '--deterministic-config', str(path), '--seconds', '.85',
            ]):
                args = intercept.parse_args()
            policy, vision, motors, homing = intercept.configure(args)
        self.assertIsNone(args.model)
        peer = SerialPeer()
        client = client_with(peer)
        events = []
        with patch.object(intercept.movement, 'connect', return_value=client), \
                patch.object(intercept, 'new_camera', return_value=SyntheticCamera()):
            intercept.run(args, policy, vision, motors, homing,
                          intercept.movement.motion_limits(policy.meta),
                          lambda event, **fields: events.append((event, fields)))
        commands = [packet for packet in peer.sent if packet['cmd'] == 'MOVE']
        self.assertGreaterEqual(len(commands), 3)  # Park, stage, strike.
        self.assertAlmostEqual(commands[0]['y_mm'], 100.)
        self.assertEqual(commands[1]['v_mm_ms'], 0)
        self.assertGreater(commands[2]['v_mm_ms'], 0)
        self.assertGreaterEqual(commands[1]['t_ms'], 20)
        self.assertGreaterEqual(commands[2]['t_ms'], 20)
        self.assertEqual(peer.sent[-1]['cmd'], 'STOP')
        moves = [entry for name, entry in events if name == 'decision' and entry['queued']]
        self.assertEqual([entry['move_kind'] for entry in moves[:2]], ['stage', 'goal_strike'])
        self.assertTrue(all(entry['puck_stalled'] for entry in moves[:2]))

    def test_deterministic_visible_plans_before_midfield_and_releases_outgoing_puck(self):
        with patch.object(sys, 'argv', [
            'intercept.py', '--controller', 'deterministic',
            '--trigger-mode', 'crossing', '--trigger-mode', 'visible',
        ]):
            args = intercept.parse_args()
        policy, settings, _, _ = intercept.configure(args)

        clock = [10.]
        camera = SimpleNamespace(received=clock[0], max_age_s=.12)

        def read(divisor):
            clock[0] += .04
            camera.received = clock[0]
            return None

        camera.read = read
        controller = unittest.mock.Mock()
        controller.drain_events.return_value = []
        controller.snapshot.return_value = ((policy.mid, policy.meta['defense_y'], 0., 0.), None)
        controller.target.return_value = True
        measured = np.array([
            (.12, .91, 0., -1.3),
            (.12, .858, 0., -1.3),
            (.20, .71, 0., .65),
        ])
        with patch.object(intercept.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(intercept.PuckTracker, 'update', side_effect=measured), \
                patch.object(intercept.vision, 'observe', return_value={'puck_xy_m': [.12, .91]}):
            events = []
            intercept.run_trials(args, policy, policy.meta, camera, {'matrix': np.eye(3)},
                                 settings, controller, lambda **event: events.append(event), 10.115, 10.)
        started = next(event for event in events if event['event'] == 'shot_started')
        self.assertGreater(started['initial_puck'][1], args.visible_return_y_mm / 1000)
        strike = next(event for event in events if event.get('queued'))
        self.assertEqual(strike['shot_family'], 'left_bank')
        controller.target.assert_called_once()
        self.assertIn('arrival_deadline', controller.target.call_args.kwargs)
        completed = [event for event in events if event['event'] == 'trial_complete']
        self.assertEqual([event['reason'] for event in completed], ['puck_past_return_line'])
        self.assertEqual(events[-1]['event'], 'returning_to_center')

    def test_deterministic_overrun_skips_old_plan_and_retries_same_trial(self):
        with patch.object(sys, 'argv', ['intercept.py', '--controller', 'deterministic']):
            args = intercept.parse_args()
        policy, settings, _, _ = intercept.configure(args)
        play = policy.play(policy.meta)
        decide = play.decide
        clock = [10.]
        camera = SimpleNamespace(received=clock[0], max_age_s=.12)

        def read(divisor):
            clock[0] += .04
            camera.received = clock[0]
            return None

        camera.read = read
        controller = unittest.mock.Mock()
        controller.drain_events.return_value = []
        controller.snapshot.return_value = ((policy.mid, policy.meta['defense_y'], 0., 0.), None)
        controller.target.return_value = True

        def delayed_once(*args, **options):
            if not options['center_only']:
                # Simulate an unexpectedly slow calculation returning a valid but stale shot.
                result = decide(*args, center_only=False)
                self.assertIsNotNone(result)
                clock[0] += .13
                return result
            return decide(*args, **options)

        measured = np.array([(.12, .91, 0., -1.3), (.12, .858, 0., -1.3)])
        with patch.object(intercept.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(policy, 'play', return_value=play), \
                patch.object(play, 'decide', side_effect=delayed_once), \
                patch.object(intercept.PuckTracker, 'update', side_effect=measured), \
                patch.object(intercept.vision, 'observe', return_value={'puck_xy_m': [.12, .91]}):
            events = []
            intercept.run_trials(args, policy, policy.meta, camera, {'matrix': np.eye(3)},
                                 settings, controller, lambda **event: events.append(event), 10.20, 10.)
        self.assertEqual([event['event'] for event in events],
                         ['shot_started', 'deterministic_plan_skipped', 'decision'])
        self.assertTrue(events[-1]['queued'])
        controller.target.assert_called_once()

    def test_deterministic_incoming_dispatch_respects_contact_deadline(self):
        with patch.object(sys, 'argv', ['intercept.py', '--controller', 'deterministic']):
            args = intercept.parse_args()
        policy, _, _, _ = intercept.configure(args)
        play = policy.play(policy.meta)
        puck, mallet = (.33, .55, 0., -.7), (.33, .207, 0., 0.)
        stamp = 10.
        plan = play.decide(puck, mallet, stamp, stamp, .02, 1.5, lambda _: True)
        candidate, _, contact = plan
        self.assertIsNotNone(contact)
        controller = unittest.mock.Mock()
        controller.snapshot.return_value = mallet, None
        emit = unittest.mock.Mock()
        intercept.log_deterministic_decision(plan, play, controller, args, stamp, stamp,
                                             stamp + .003, puck, emit)
        command = controller.target.call_args
        self.assertAlmostEqual(command.kwargs['arrival_deadline'], contact - .005)
        self.assertEqual(command.args[0][2:], candidate.moves[0].velocity)
        controller.target.reset_mock()
        intercept.log_deterministic_decision(plan, play, controller, args, stamp, stamp,
                                             contact, puck, emit)
        controller.target.assert_not_called()

    def test_camera_stall_recalibrates_and_rearms_full_pipeline(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        # SyntheticCamera delivers JPEG packets; the settings default is now YUYV.
        args = ['intercept.py', '--execute', '--camera-format', 'MJPG', '--trigger-mode', 'continuous', '--seconds', '.65',
                '--trace-trajectories', '--record-video', str(root / 'video'), '--log', str(root / 'log')]
        with patch.object(sys, 'argv', args):
            args = intercept.parse_args()
        policy, vision, motors, homing = intercept.configure(args)
        limits = intercept.movement.motion_limits(policy.meta)
        peer = SerialPeer(trace=True)
        client = client_with(peer)
        camera = SyntheticCamera()
        read = camera.read
        reduced_reads = 0

        def read_until_stall(divisor=1):
            nonlocal reduced_reads
            if divisor != 1:
                reduced_reads += 1
                if reduced_reads > 12:
                    raise TimeoutError('Simulated camera stall')
            return read(divisor)

        camera.read = read_until_stall
        close = unittest.mock.Mock(wraps=camera.close, side_effect=[None, unittest.mock.DEFAULT])
        camera.close = close
        events = []
        with patch.object(intercept.movement, 'connect', return_value=client), \
                patch.object(intercept, 'new_camera', side_effect=[camera, SyntheticCamera()]):
            intercept.run(args, policy, vision, motors, homing, limits,
                          lambda event, **fields: events.append((event, fields)))
        names = [name for name, _ in events]
        self.assertEqual(names.count('calibrated'), 2)
        self.assertEqual(names.count('camera_recovery_waiting'), 1)
        self.assertNotIn('motion_paused', names)
        self.assertEqual(close.call_count, 2)
        self.assertGreater(close.call_args.kwargs['timeout'], 0)
        self.assertLessEqual(close.call_args.kwargs['timeout'], .65)
        self.assertLess(names.index('trial_aborted'), names.index('ready_for_next_trial'))
        self.assertEqual(names.count('shot_started'), 2)
        self.assertEqual(names.count('parked'), 2)
        self.assertEqual(sum(packet['cmd'] == 'HOME' for packet in peer.sent), 1)
        with (root / 'video' / 'frames.csv').open() as stream:
            frames = list(csv.DictReader(stream))
        self.assertEqual({frame['segment'] for frame in frames}, {'1', '2'})
        self.assertEqual([fields['video_segment'] for event, fields in events
                          if event == 'trajectory_video_segment'], [1, 2])

    def test_game_sweeps_at_the_goal_while_the_camera_reopens(self):
        class GameCamera(SyntheticCamera):
            def has_fresh_frame(self):
                return self.cap is not None and time.monotonic() - getattr(self, 'received', 0) <= self.max_age_s

        args = ['intercept.py', '--execute', '--camera-format', 'MJPG', '--trigger-mode', 'continuous',
                '--scoreboard-game', '--seconds', '1.6']
        with patch.object(sys, 'argv', args):
            args = intercept.parse_args()
        policy, vision, motors, homing = intercept.configure(args)
        limits = intercept.movement.motion_limits(policy.meta)
        peer = SerialPeer()
        client = client_with(peer)
        camera = GameCamera()
        camera_releases = Event()
        read = camera.read
        close = camera.close
        reads = 0

        def read_until_stall(divisor=1):
            nonlocal reads
            if divisor != 1:
                reads += 1
                if reads > 12:
                    raise TimeoutError('Simulated camera stall')
            return read(divisor)

        def close_when_released(*, timeout=2):
            if camera_releases.wait(min(timeout, .02)):
                close()

        camera.read = read_until_stall
        camera.close = close_when_released
        events = []
        targets = []

        def emit(event, **fields):
            events.append((event, fields))
            if event == 'camera_recovery_sweep':
                targets.append(fields['target_m'])
                if len(targets) == 3:
                    camera_releases.set()

        with patch.object(intercept.movement, 'connect', return_value=client), \
                patch.object(intercept, 'new_camera', side_effect=[camera, GameCamera()]):
            intercept.run(args, policy, vision, motors, homing, limits, emit)
        self.assertEqual(len(targets), 3)
        self.assertEqual(targets[0], targets[2])
        self.assertNotEqual(targets[0][0], targets[1][0])
        self.assertEqual(targets[0][1], targets[1][1])
        self.assertEqual([fields['active'] for event, fields in events if event == 'camera_warning'], [True, False])
        names = [event for event, _ in events]
        self.assertEqual(names.count('shot_started'), 2)
        self.assertEqual(names.count('parked'), 1)
        self.assertNotIn('motion_paused', names)
        self.assertEqual(sum(packet['cmd'] == 'HOME' for packet in peer.sent), 1)
        self.assertFalse(any(packet['cmd'] == 'SCORE_RESET' for packet in peer.sent))

    def test_camera_goal_sweep_uses_faster_speeds_and_respects_axis_acceleration(self):
        limits = dict(x_min=.06, x_max=.60, y_min=.06, y_max=.62, max_speed=2.5,
                      max_acceleration=40., max_acceleration_x=20., max_acceleration_y=20.)
        controller = unittest.mock.Mock(is_2d=True, workspace=WORKSPACE, meta=limits)
        controller.target.return_value = controller.settled_at.return_value = True
        controller.idle_position.side_effect = [(.25, .40), (.25, .072)]
        sweep = intercept.CameraGoalSweep(controller, limits)
        self.assertEqual(sweep.step(0., 10.), (.25, .072))
        self.assertAlmostEqual(controller.target.call_args.kwargs['arrival_duration'], 1.5 * (.40 - .072) / .50 + .005)
        self.assertEqual(sweep.step(1., 10.), (.41, .072))
        self.assertAlmostEqual(controller.target.call_args.kwargs['arrival_duration'], 1.5 * (.41 - .25) / .75 + .005)

        controller.idle_position.side_effect = None
        controller.idle_position.return_value = (.248, .072)
        limits['max_acceleration_x'] = 4.
        sweep = intercept.CameraGoalSweep(controller, limits)
        self.assertEqual(sweep.step(0., 10.), (.25, .072))
        self.assertAlmostEqual(controller.target.call_args.kwargs['arrival_duration'], math.sqrt(6 * .002 / 4.) + .005)

    def test_bad_config_exits_before_homing_or_stop(self):
        with patch.object(sys, 'argv', ['intercept.py', '--execute']):
            args = intercept.parse_args()
        policy, vision, motors, homing = intercept.configure(args)
        peer = SerialPeer()
        peer.config['limit_debounce_us'] = 4000
        client = client_with(peer)
        with patch.object(intercept.movement, 'connect', return_value=client), \
                patch.object(intercept, 'new_camera', return_value=SyntheticCamera()):
            with self.assertRaisesRegex(ValueError, '4000 us'):
                intercept.run(args, policy, vision, motors, homing,
                              intercept.movement.motion_limits(policy.meta), lambda *a, **kw: None)
        self.assertEqual([packet['cmd'] for packet in peer.sent], ['STREAM', 'CONFIG'])

    def test_config_retries_missing_reply_and_reads_split_frame(self):
        peer = SerialPeer()
        client = client_with(peer)
        client.query_timeout = .04
        write = peer.write
        config_requests = []

        def write_config(data):
            result = write(data)
            if json.loads(data)['cmd'] == 'CONFIG':
                config_requests.append(data)
                reply = peer.replies.pop()
                if len(config_requests) > 1:
                    peer.replies.extend((reply[:20], reply[20:]))
            return result

        peer.write = write_config
        settings = intercept.movement.load_settings()
        config, workspace = intercept.movement.configuration(client, settings)
        self.assertEqual(config['limit_debounce_us'], settings['limit_debounce_us'])
        self.assertEqual(workspace, WORKSPACE)
        self.assertEqual(len(config_requests), 2)

    def test_lost_move_ack_attempts_stop_and_discards_request(self):
        peer = SerialPeer()
        client = client_with(peer)
        clock = [0.]
        worker = Controller(client, dict(defense_y=.208), STATE, workspace=WORKSPACE,
                            clock=lambda: clock[0])
        worker.pending = dict(id=42, sent=0.)
        worker.queued = (.3, .208, (0., 0.), 0., None, None)

        def read_without_move_ack():
            clock[0] += .07
            worker.heartbeat_at = worker.state_at = clock[0]
            return b''

        peer.readline = read_without_move_ack
        worker._run()
        fault, = worker.drain_events()
        self.assertEqual(fault['pending_id'], 42)
        self.assertIn('acknowledgement timed out', fault['reason'])
        self.assertEqual([message['cmd'] for message in peer.sent], ['STREAM', 'STOP'])
        self.assertIsNone(worker.pending)
        self.assertIsNone(worker.queued)
        del peer.readline
        intercept.prepare_recovery(client, WORKSPACE, intercept.movement.load_settings())
        self.assertNotIn('MOVE', [packet['cmd'] for packet in peer.sent])

    def test_limit_recovery_waits_for_home_and_switch_clear(self):
        peer = SerialPeer()
        client = client_with(peer)
        worker = Controller(client, dict(defense_y=.208), STATE, workspace=WORKSPACE)
        peer.reply(dict(type='safety', event='limit_recovery_started'))
        worker._run()
        self.assertTrue(client.limit_recovery_seen)
        self.assertEqual([message['cmd'] for message in peer.sent], ['STREAM'])
        running = dict(STATE, homed=False, homing=True, limit_recovery_phase='homing')
        real_query = intercept.movement.query
        queried = []

        def query_with_homing(client, command, kind, timeout=None):
            queried.append(command)
            if len(queried) == 1:
                return running
            return real_query(client, command, kind, timeout)

        with patch.object(intercept.movement, 'query', side_effect=query_with_homing):
            intercept.prepare_recovery(client, WORKSPACE, intercept.movement.load_settings())
        self.assertEqual(queried, ['STATE', 'STATE', 'STATE'])
        self.assertFalse(client.limit_recovery_seen)
        self.assertEqual(peer.sent[-1]['cmd'], 'SWITCHES')
        self.assertNotIn('HOME', [packet['cmd'] for packet in peer.sent])

    def test_failed_limit_home_blocks_recovery(self):
        peer = SerialPeer()
        peer.state.update(homed=False, limit_recovery_phase='failed', recovery_failed=True)
        client = client_with(peer)
        client.limit_recovery_seen = True
        with self.assertRaisesRegex(RuntimeError, 'recovery failed'):
            intercept.prepare_recovery(client, WORKSPACE, intercept.movement.load_settings())
        self.assertEqual([packet['cmd'] for packet in peer.sent], ['STREAM', 'STATE'])


if __name__ == '__main__':
    unittest.main()

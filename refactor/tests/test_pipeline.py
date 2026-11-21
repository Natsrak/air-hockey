"""Exercise the portable runtime with synthetic frames and a scripted Pico."""
from collections import deque
import errno
import json
from pathlib import Path
import sys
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
from worker import Controller


WORKSPACE = dict(xmin=54.864, xmax=608.076, ymin=55.245, ymax=639.445)
STATE = dict(type='state', moving=False, homing=False, homed=True, position_source='switch_homing',
             x_mm=59.864, y_mm=60.245, vx_mm_ms=0., vy_mm_ms=0., limit_recovery_phase='complete')


class SerialPeer:
    def __init__(self):
        self.timeout = .1
        self.sent = []
        self.replies = deque()
        self.streaming = False
        self.state = dict(STATE)
        self.config = dict(status='CONFIG', firmware='gantry', homing_enabled=True, limit_interrupt=True,
                           limit_recovery='home_only', limit_safety_revision=2, limit_debounce_us=5000,
                           x_min=WORKSPACE['xmin'], x_max=WORKSPACE['xmax'],
                           y_min=WORKSPACE['ymin'], y_max=WORKSPACE['ymax'])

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
        elif command == 'LIMITS':
            self.config.update({key: value for key, value in packet.items() if key.endswith(('ms', 'ms2'))})
            self.reply(dict(status='ACCEPTED', id=token))
        elif command == 'MOVE':
            self.state.update(x_mm=packet['x_mm'], y_mm=packet['y_mm'])
            self.reply(dict(status='ACCEPTED', id=token, t_ms=25))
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
        image = np.zeros((720, 1280, 3), np.uint8)
        for point in [(275, 195), (1005, 195), (275, 525), (1005, 525), (640, 360)]:
            cv2.circle(image, point, 19, (255, 0, 0), -1)
        cv2.circle(image, (690, 270), 20, (0, 0, 255), -1)
        _, self.packet = cv2.imencode('.jpg', image)

    def open(self):
        self.cap = object()

    def read(self, divisor=1):
        time.sleep(.01)
        self.received = time.monotonic()
        return intercept.vision.decode_packet(self.packet, divisor)[0]

    def close(self):
        self.cap = None


class PipelineTests(unittest.TestCase):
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

    def test_reduced_decode_detects_geometry_changes_hidden_by_rounding(self):
        _, packet = cv2.imencode('.jpg', np.zeros((720, 1279, 3), np.uint8))
        with self.assertRaisesRegex(RuntimeError, 'Camera image size changed'):
            intercept.vision.decode_packet(packet, 2)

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
        self.assertLess(names.index('homed'), names.index('calibrated'))
        self.assertLess(names.index('ready'), names.index('shot_started'))
        self.assertIn('accepted', names)
        commands = [packet['cmd'] for packet in peer.sent]
        self.assertLess(commands.index('HOME'), commands.index('LIMITS'))
        self.assertLess(commands.index('LIMITS'), commands.index('MOVE'))
        self.assertEqual(commands[-1], 'STOP')
        self.assertTrue(any(item.get('v_mm_ms', 0) > 0 for item in peer.sent if item['cmd'] == 'MOVE'))

    def test_camera_stall_recalibrates_and_rearms_full_pipeline(self):
        args = ['intercept.py', '--execute', '--control-when-visible', '--seconds', '.65']
        with patch.object(sys, 'argv', args):
            args = intercept.parse_args()
        policy, vision, motors, homing = intercept.configure(args)
        limits = intercept.movement.motion_limits(policy.meta)
        peer = SerialPeer()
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
        events = []
        with patch.object(intercept.movement, 'connect', return_value=client), \
                patch.object(intercept, 'new_camera', side_effect=[camera, SyntheticCamera()]):
            intercept.run(args, policy, vision, motors, homing, limits,
                          lambda event, **fields: events.append((event, fields)))
        names = [name for name, _ in events]
        self.assertEqual(names.count('calibrated'), 2)
        self.assertLess(names.index('trial_aborted'), names.index('ready_for_next_trial'))
        self.assertEqual(names.count('shot_started'), 2)
        self.assertEqual(sum(packet['cmd'] == 'HOME' for packet in peer.sent), 1)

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
        config, workspace = intercept.movement.configuration(client, intercept.movement.load_settings())
        self.assertEqual(config['limit_debounce_us'], 5000)
        self.assertEqual(workspace, WORKSPACE)
        self.assertEqual(len(config_requests), 2)

    def test_lost_move_ack_attempts_stop_and_discards_request(self):
        peer = SerialPeer()
        client = client_with(peer)
        clock = [0.]
        worker = Controller(client, dict(defense_y=.208), STATE, workspace=WORKSPACE,
                            clock=lambda: clock[0])
        worker.pending = dict(id=42, sent=0.)
        worker.queued = (.3, .208, (0., 0.), 0.)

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

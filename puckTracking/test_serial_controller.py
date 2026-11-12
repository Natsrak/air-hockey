"""Exercise the team's actual SerialGantry using an injected fake serial module."""
from collections import deque
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from shot_bridge import load_shot_settings, DEFAULT_SHOT_CONFIG, create_contact_goal, contact_move_packet

REPO = Path(__file__).resolve().parent.parent


class FakeSerial:
    """Protocol replies for testing client behavior, not trajectory execution."""
    def __init__(self, *args, **kwargs):
        self.open_options = kwargs
        self.writes = []
        self.replies = deque()
        self.closed = False
        self.flushes = 0
        self.resets = 0
        self.reject = False
        self.limit_trip = False
        self.safety_capable = True
        self.reject_set_pos = False
        self.state_position = [0,0]

    def reset_input_buffer(self):
        self.resets += 1
        self.replies.clear()

    def write(self, data):
        if self.closed:
            raise OSError('Fake port closed')
        self.writes.append(data)
        request = json.loads(data)
        if request['cmd'] == 'CONFIG':
            self.replies.append((json.dumps(dict(status='CONFIG',limit_interrupt=self.safety_capable,limit_recovery='home_only'))+'\n').encode())
        if request['cmd'] == 'SET_POS':
            if self.reject_set_pos:
                self.replies.append((json.dumps(dict(id=request['id'],status='ERROR',reason='moving'))+'\n').encode())
            else:
                self.state_position = [request['x_mm'],request['y_mm']]
                self.replies.append((json.dumps(dict(id=request['id'],status='ACCEPTED'))+'\n').encode())
        if request['cmd'] == 'STATE':
            self.replies.append((json.dumps(dict(type='state',homed=True,moving=False,
                                                x_mm=self.state_position[0],y_mm=self.state_position[1]))+'\n').encode())
        if request['cmd'] == 'MOVE':
            command_id = request['id']
            if self.limit_trip:
                self.replies.append((json.dumps(dict(id=command_id,status='ERROR',reason='limit_switch'))+'\n').encode())
            elif self.reject:
                self.replies.append((json.dumps(dict(id=command_id,status='ERROR',reason='not_homed'))+'\n').encode())
            else:
                # Include noise and a state event to exercise the real client's parser.
                self.replies.extend([b'invalid JSON\n', b'{"type":"state","x_mm":300}\n',
                    (json.dumps(dict(id=command_id,status='ACCEPTED'))+'\n').encode(),
                    (json.dumps(dict(id=command_id,status='DONE'))+'\n').encode()])
        return len(data)

    def flush(self):
        self.flushes += 1

    def readline(self):
        return self.replies.popleft() if self.replies else b''

    def close(self):
        self.closed = True


def load_real_client():
    # Never import the installed pySerial package: even an unexpected real port
    # cannot open. Execute the actual external client's source with fake serial.
    fake_module = types.SimpleNamespace(Serial=FakeSerial)
    source = REPO/'trajectory_planning/serial_controller.py'
    spec = importlib.util.spec_from_file_location('_serial_controller_offline_under_test',source)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'serial':fake_module}), patch.object(sys,'path',[str(REPO)]+sys.path):
        spec.loader.exec_module(module)
    with patch.object(module.time,'sleep'):
        client = module.SerialGantry(port='OFFLINE_FAKE_ONLY')
    return module, client


class SerialControllerOfflineTests(unittest.TestCase):
    def setUp(self):
        self.module, self.client = load_real_client()

    def tearDown(self):
        self.client.close()

    def test_real_constructor_receives_only_fake_transport(self):
        self.assertIsInstance(self.client.ser,FakeSerial)
        self.assertEqual(self.client.ser.open_options['port'],'OFFLINE_FAKE_ONLY')
        self.assertEqual(self.client.ser.resets,1)

    def test_meter_api_encodes_mm_angle_and_newline(self):
        command_id = self.client.send_move(x_m=.3275,y_m=.3725,angle_rad=1.5708)
        data = self.client.ser.writes[-1]
        self.assertTrue(data.endswith(b'\n'))
        self.assertEqual(data.count(b'\n'),1)
        self.assertLessEqual(len(data),255)
        request = json.loads(data)
        self.assertEqual(request['id'],command_id)
        self.assertEqual(request['cmd'],'MOVE')
        self.assertEqual(request['x_mm'],327.5)
        self.assertEqual(request['y_mm'],372.5)
        self.assertEqual(request['angle_rad'],1.5708)

    def test_real_client_ids_increase(self):
        first = self.client.send_move(.3,.3,0)
        second = self.client.send_move(.3,.4,0)
        self.assertEqual(second,first+1)

    def test_real_wait_methods_accept_simulated_replies(self):
        self.client.move_and_wait(x_m=.3275,y_m=.3725,angle_rad=1.5708)
        self.assertEqual(len(self.client.ser.writes),2)
        self.assertEqual(len(self.client.ser.replies),0)
        # DONE is supplied by FakeSerial to test parsing, not proof of motion.

    def test_real_client_propagates_firmware_error(self):
        self.client.ser.reject = True
        with self.assertRaisesRegex(RuntimeError,'not_homed'):
            self.client.move_and_wait(x_m=.3275,y_m=.3725,angle_rad=1.5708)
        self.assertEqual(len(self.client.ser.writes),2)

    def test_real_client_timeout_without_replies(self):
        with patch.object(self.module.time,'monotonic',side_effect=[0,0,.1,2]):
            with self.assertRaises(TimeoutError):
                self.client.wait_for_status(99,'ACCEPTED',timeout=1)

    def test_stop_encoding_and_close(self):
        self.client.stop()
        self.assertEqual(json.loads(self.client.ser.writes[-1]),dict(cmd='STOP'))
        self.client.close()
        self.assertTrue(self.client.ser.closed)

    def test_old_firmware_refused_before_move(self):
        self.client.ser.safety_capable=False
        with self.assertRaisesRegex(RuntimeError,'safety firmware'):
            self.client.send_move(.3,.3,0)
        self.assertFalse(any(json.loads(p)['cmd']=='MOVE' for p in self.client.ser.writes))

    def test_limit_error_keeps_firmware_homing_through_cleanup(self):
        self.client.ser.limit_trip=True
        with self.assertRaises(self.module.LimitSwitchRecovery):
            self.client.move_and_wait(.3,.3,0)
        count=len(self.client.ser.writes)
        self.client.stop()
        self.assertEqual(len(self.client.ser.writes),count)
        self.client.stop(force=True)
        self.assertEqual(json.loads(self.client.ser.writes[-1])['cmd'],'STOP')

    def test_recovery_event_rejects_move_without_extra_writes(self):
        self.client.safety_verified=True
        self.client.observe_response(dict(type='safety',event='limit_recovery_started'))
        with self.assertRaises(self.module.LimitSwitchRecovery):self.client.send_move(.3,.3,0)
        self.assertEqual(self.client.ser.writes,[])
        self.client.observe_response(dict(type='safety',event='limit_recovery_complete'))
        self.assertFalse(self.client.safety_recovery_active)

    def test_rest_contact_packet_matches_existing_client(self):
        config,adapter = load_shot_settings(DEFAULT_SHOT_CONFIG)
        goal = create_contact_goal([327.5,450],config,adapter)
        self.client.send_move(x_m=goal['contact_gantry_mm'][0]/1000,
                              y_m=goal['contact_gantry_mm'][1]/1000,
                              angle_rad=goal['angle_gantry_rad'])
        actual = json.loads(self.client.ser.writes[-1])
        required = contact_move_packet(goal,actual['id'])
        for key,value in actual.items():
            self.assertEqual(value,required[key])
        self.assertEqual(actual,required)
        self.assertNotIn('v_mm_ms',actual)
        self.assertNotIn('v_mm_ms',inspect.signature(self.module.SerialGantry.send_move).parameters)
        self.assertNotIn('t_ms',inspect.signature(self.module.SerialGantry.send_move).parameters)
        self.assertFalse(hasattr(self.client,'set_position'))
        # Rest arrival now matches the unchanged client exactly. Explicit
        # speed/time support and SET_POS remain outside its native API.


if __name__ == '__main__':
    unittest.main(verbosity=2)

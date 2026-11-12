"""Hardcoded-start + rest moves through real shared client, fake serial only."""
import json
import unittest
from unittest.mock import patch
from rest_gantry import RestGantry
from shot_bridge import load_shot_settings, DEFAULT_SHOT_CONFIG, create_contact_goal
from test_serial_controller import load_real_client


class RestGantryTests(unittest.TestCase):
    def setUp(self):
        self.module,self.client = load_real_client()
        self.config,self.adapter = load_shot_settings(DEFAULT_SHOT_CONFIG)
        self.link = RestGantry.from_settings(self.client,self.config)
        self.goal = create_contact_goal([327.5,450],self.config,self.adapter)

    def tearDown(self):
        self.client.close()

    def commands(self):
        return [json.loads(data) for data in self.client.ser.writes]

    def test_user_start_meters_and_derived_millimeters_agree(self):
        self.assertEqual(self.config['start_position_gantry_m'],[.34805,.3429])
        self.assertEqual(self.config['simulated_start_gantry_mm'],[348.05,342.9])
        self.assertEqual(self.link.start_position_m.tolist(),[.34805,.3429])

    def test_set_pos_in_mm_then_wait_for_confirmed_stopped_state(self):
        state = self.link.initialize_start()
        self.assertTrue(self.link.initialized)
        self.assertFalse(state['moving'])
        messages = self.commands()
        self.assertEqual(messages[0],dict(id=1,cmd='SET_POS',x_mm=348.05,y_mm=342.9))
        self.assertEqual(messages[1],dict(cmd='STATE'))
        self.assertFalse(any(m['cmd']=='MOVE' for m in messages))

    def test_reuses_meter_api_and_initializes_only_once(self):
        self.link.initialize_start()
        self.link.send_contact_and_wait(self.goal)
        messages = self.commands()
        self.assertEqual([m['cmd'] for m in messages],['SET_POS','STATE','CONFIG','MOVE'])
        self.assertEqual(messages[-1]['y_mm'],372.5)
        self.assertNotIn('v_mm_ms',messages[-1])
        self.assertNotIn('t_ms',messages[-1])
        self.assertEqual(messages[-1]['id'],2)
        with self.assertRaises(RuntimeError):self.link.initialize_start()
        self.assertEqual(sum(m['cmd']=='SET_POS' for m in self.commands()),1)

    def test_no_move_before_initialization(self):
        with self.assertRaises(RuntimeError):self.link.send_contact_and_wait(self.goal)
        self.assertEqual(self.commands(),[])

    def test_rejected_initialization_prevents_movement(self):
        self.client.ser.reject_set_pos = True
        with self.assertRaisesRegex(RuntimeError,'moving'):self.link.initialize_start()
        self.assertFalse(self.link.initialized)
        self.assertEqual([m['cmd'] for m in self.commands()],['SET_POS'])
        with self.assertRaises(RuntimeError):self.link.send_contact_and_wait(self.goal)

    def test_wrong_state_confirmation_prevents_movement(self):
        wrong = b'{"type":"state","homed":true,"moving":false,"x_mm":10,"y_mm":10}\n'
        with patch.object(self.client,'wait_for_status',return_value=dict(status='ACCEPTED')), \
             patch.object(self.client.ser,'readline',return_value=wrong):
            with self.assertRaises(TimeoutError):self.link.initialize_start(timeout=.005)
        self.assertFalse(self.link.initialized)
        self.assertFalse(any(m['cmd']=='MOVE' for m in self.commands()))

    def test_nonzero_speed_or_timed_request_is_not_silently_ignored(self):
        self.link.initialize_start()
        for changes in (dict(speed_mm_ms=.1),dict(arrival_time_ms=400)):
            goal=dict(self.goal,**changes)
            with self.assertRaises(ValueError):self.link.send_contact_and_wait(goal)
        self.assertFalse(any(m['cmd']=='MOVE' for m in self.commands()))

    def test_move_error_stops_and_requires_reinitialization(self):
        self.link.initialize_start()
        self.client.ser.reject=True
        with self.assertRaises(RuntimeError):self.link.send_contact_and_wait(self.goal)
        self.assertFalse(self.link.initialized)
        self.assertEqual([m['cmd'] for m in self.commands()],['SET_POS','STATE','CONFIG','MOVE','STOP'])

    def test_outside_workspace_start_or_target_rejected(self):
        with self.assertRaises(ValueError):RestGantry(self.client,[0,0],self.config['workspace_mm'])
        self.link.initialize_start()
        goal=dict(self.goal,contact_gantry_mm=[10000,10000])
        with self.assertRaises(ValueError):self.link.send_contact_and_wait(goal)
        self.assertFalse(any(m['cmd']=='MOVE' for m in self.commands()))


if __name__=='__main__':unittest.main(verbosity=2)

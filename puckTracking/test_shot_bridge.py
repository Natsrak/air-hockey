"""Contact-goal geometry and packet checks; no Python trajectory planner or serial."""
import builtins
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from shot_bridge import (CoordinateAdapter, load_shot_settings, DEFAULT_SHOT_CONFIG,
                         create_contact_goal, contact_move_packet, encode_packet,
                         FakeGantry, DryRunShot)


class ShotBridgeTests(unittest.TestCase):
    def setUp(self):
        self.config, self.adapter = load_shot_settings(DEFAULT_SHOT_CONFIG)

    def observation(self, frame=2, puck=(327.5,450), receipt=1):
        return dict(frame_id=frame, receipt_monotonic_s=receipt,
                    puck_table_mm=list(puck) if puck is not None else None)

    def test_coordinate_mapping_keeps_mm_and_transforms_heading_without_translation(self):
        np.testing.assert_allclose(self.adapter.to_gantry([327.5,450]), [327.5,450])
        adapter = CoordinateAdapter([[0,1,20], [-1,0,1340]])
        np.testing.assert_allclose(adapter.to_gantry([100,200]), [220,1240])
        np.testing.assert_allclose(adapter.to_table([220,1240]), [100,200])
        np.testing.assert_allclose(adapter.direction_to_gantry([0,1]), [1,0])
        with self.assertRaises(ValueError):
            CoordinateAdapter([[1000,0,0], [0,1000,0]])

    def test_contact_geometry_and_positive_heading(self):
        goal = create_contact_goal([327.5,450], self.config, self.adapter)
        np.testing.assert_allclose(goal['contact_gantry_mm'], [327.5,372.5])
        self.assertAlmostEqual(np.linalg.norm(np.array(goal['puck_table_mm'])-goal['contact_table_mm']),77.5)
        self.assertAlmostEqual(goal['angle_gantry_rad'], np.pi/2)
        self.assertEqual(goal['speed_mm_ms'], 0)
        self.assertNotIn('staging_point', goal)
        self.assertNotIn('strike_target', goal)

    def test_contact_angle_rightward_and_reverse(self):
        config = copy.deepcopy(self.config)
        config['contact_angle_table_rad'] = 0
        goal = create_contact_goal([450,300], config, self.adapter)
        np.testing.assert_allclose(goal['contact_gantry_mm'], [372.5,300])
        self.assertAlmostEqual(goal['angle_gantry_rad'],0)
        config['contact_angle_table_rad'] = -np.pi/2
        config['simulated_start_gantry_mm'] = [327.5,580]
        goal = create_contact_goal([327.5,450],config,self.adapter)
        np.testing.assert_allclose(goal['contact_gantry_mm'], [327.5,527.5])
        self.assertAlmostEqual(goal['angle_gantry_rad'],-np.pi/2)

    def test_canonical_packet_framing_optional_time_and_bad_values(self):
        goal = create_contact_goal([327.5,450], self.config, self.adapter)
        packet = contact_move_packet(goal,7)
        self.assertEqual(packet['cmd'],'MOVE')
        self.assertEqual(packet['y_mm'],372.5)
        self.assertNotIn('v_mm_ms',packet)
        self.assertNotIn('t_ms',packet)
        payload = encode_packet(packet)
        self.assertTrue(payload.endswith(b'\n'))
        self.assertEqual(payload.count(b'\n'),1)
        self.assertLessEqual(len(payload),255)
        self.assertEqual(json.loads(payload),packet)
        goal['arrival_time_ms'] = 400
        self.assertEqual(contact_move_packet(goal,8)['t_ms'],400)
        goal['speed_mm_ms'] = .1
        self.assertEqual(contact_move_packet(goal,9)['v_mm_ms'],.1)
        goal['speed_mm_ms'] = -1
        with self.assertRaises(ValueError):contact_move_packet(goal,10)
        with self.assertRaises(ValueError):encode_packet(dict(cmd='MOVE',x_mm=float('nan')))

    def test_one_trigger_next_frame_no_repeat_until_reset(self):
        shot = DryRunShot(self.config,self.adapter)
        self.assertTrue(shot.trigger(1,.9))
        self.assertFalse(shot.trigger(1,.91))
        self.assertIsNone(shot.consume(self.observation(frame=1),True,1.01))
        report = shot.consume(self.observation(),True,1.01)
        self.assertEqual(report['status'],'contact_goal_prepared')
        self.assertIsNone(shot.consume(self.observation(frame=3),True,1.02))
        self.assertFalse(shot.trigger(4,1.02))
        shot.reset()
        self.assertTrue(shot.trigger(4,1.03))

    def test_one_contact_move_no_host_path_or_fake_done(self):
        shot = DryRunShot(self.config,self.adapter)
        shot.trigger(1,.9)
        report = shot.consume(self.observation(),True,1.01)
        commands = [e['message'] for e in report['events'] if e['direction']=='host_to_fake']
        self.assertEqual([m['cmd'] for m in commands],['SET_POS','MOVE'])
        self.assertEqual([m['id'] for m in commands],[1,2])
        self.assertAlmostEqual(commands[1]['y_mm'],372.5)
        self.assertNotIn('v_mm_ms',commands[1])
        replies = [e['message'].get('status') for e in report['events'] if e['direction']=='fake_to_host']
        self.assertNotIn('DONE',replies)
        self.assertFalse(report['trajectory_planned'])
        self.assertFalse(report['host_generated_path'])
        self.assertEqual(report['trajectory_owner'],'gantry/trajectory.cpp')
        self.assertIsNone(report['physical_motion_ms'])
        self.assertIsNone(report['controller_planning_ms'])
        self.assertNotIn('host_shot_planning_ms',report)
        with tempfile.TemporaryDirectory() as temp:
            shot.config = copy.deepcopy(shot.config)
            shot.config['_output'] = Path(temp)
            saved = shot.save()
            self.assertEqual(json.loads(saved.read_text())['status'],'contact_goal_prepared')

    def test_invalid_observations_or_geometry_emit_no_move(self):
        cases = [(self.observation(puck=None),True,1.01),
                 (self.observation(),False,1.01),
                 (self.observation(receipt=.5),True,1.01),
                 (self.observation(puck=(327.5,800)),True,1.01),
                 (self.observation(puck=(327.5,350)),True,1.01)]
        for observation, visible, now in cases:
            shot = DryRunShot(self.config,self.adapter)
            shot.trigger(1,.4)
            report = shot.consume(observation,visible,now)
            self.assertEqual(report['status'],'rejected')
            self.assertEqual(report['events'],[])
            self.assertIsNone(shot.goal)

    def test_rejected_goal_stops_without_second_move(self):
        shot = DryRunShot(self.config,self.adapter,
                          fake_factory=lambda workspace:FakeGantry(workspace,reject_move=True))
        shot.trigger(1,.9)
        report = shot.consume(self.observation(),True,1.01)
        self.assertEqual(report['status'],'rejected')
        commands = [e['message']['cmd'] for e in report['events'] if e['direction']=='host_to_fake']
        self.assertEqual(commands,['SET_POS','MOVE','STOP'])
        self.assertIsNone(shot.goal)

    def test_invalid_settings_and_old_host_planner_version(self):
        for edit in (lambda c:c.update(mode='live'), lambda c:c.update(version=1),
                     lambda c:c.update(max_age_ms=0), lambda c:c.update(contact_speed_mm_ms=-1),
                     lambda c:c.update(output_directory='../../outside'),
                     lambda c:c.update(simulated_start_gantry_mm=[0,0])):
            config = json.loads(DEFAULT_SHOT_CONFIG.read_text())
            edit(config)
            with tempfile.TemporaryDirectory() as temp:
                file = Path(temp)/'invalid.json'
                file.write_text(json.dumps(config))
                with self.assertRaises(ValueError):load_shot_settings(file)

    def test_no_external_planner_or_serial_import(self):
        original = builtins.__import__
        def guarded(name,*args,**kwargs):
            if name=='serial' or name.startswith('serial.') or name.startswith('trajectory_planning'):
                raise AssertionError('No host trajectory planner or serial transport is allowed')
            return original(name,*args,**kwargs)
        with patch('builtins.__import__',side_effect=guarded):
            goal = create_contact_goal([327.5,450],self.config,self.adapter)
            fake = FakeGantry(self.config['workspace_mm'])
            fake.set_position(self.config['simulated_start_gantry_mm'])
            fake.submit_contact(goal)
            self.assertEqual(len(fake.events),4)
            np.testing.assert_allclose(fake.initial_position,[348.05,342.9])


if __name__=='__main__':
    unittest.main()

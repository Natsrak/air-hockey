"""Dry-run bridge tests against the team's real planner, with fake motor transport."""
import copy
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from shot_bridge import (CoordinateAdapter,load_shot_settings,DEFAULT_SHOT_CONFIG,
                         create_plan,FakeGantry,DryRunShot)


class ShotBridgeTests(unittest.TestCase):
    def setUp(self):
        self.config,self.adapter=load_shot_settings(DEFAULT_SHOT_CONFIG)

    def observation(self,frame=2,puck=(327.5,350),receipt=1):
        return dict(frame_id=frame,receipt_monotonic_s=receipt,
                    puck_table_mm=list(puck) if puck is not None else None)

    def test_coordinate_units_identity_and_flip_roundtrip(self):
        np.testing.assert_allclose(self.adapter.to_planner([327.5,350]),[.3275,.350])
        adapter=CoordinateAdapter([[0,1,20],[-1,0,1340]])
        np.testing.assert_allclose(adapter.to_planner([100,200]),[.22,1.24])
        np.testing.assert_allclose(adapter.to_table([.22,1.24]),[100,200])
        with self.assertRaises(ValueError):CoordinateAdapter([[10,0,0],[0,10,0]])

    def test_real_planner_and_mm_waypoints(self):
        plan=create_plan([327.5,350],self.config,self.adapter)
        np.testing.assert_allclose(plan.staging_point*1000,[327.5,152.5])
        np.testing.assert_allclose(plan.contact_point*1000,[327.5,272.5])
        np.testing.assert_allclose(plan.strike_target*1000,[327.5,390])
        self.assertAlmostEqual(plan.approach_angle_rad,np.pi/2)
        # Planning uses the external implementation, not a copied substitute.
        from trajectory_planning.shot_planner import ShotPlan
        self.assertIsInstance(plan,ShotPlan)

    def test_one_trigger_next_frame_no_repeat_until_reset(self):
        shot=DryRunShot(self.config,self.adapter)
        self.assertTrue(shot.trigger(1,.9))
        self.assertFalse(shot.trigger(1,.91))
        self.assertIsNone(shot.consume(self.observation(frame=1),True,1.01))
        report=shot.consume(self.observation(),True,1.01)
        self.assertEqual(report['status'],'simulated_complete')
        self.assertIsNone(shot.consume(self.observation(frame=3),True,1.02))
        self.assertFalse(shot.trigger(4,1.02))
        shot.reset()
        self.assertTrue(shot.trigger(4,1.03))

    def test_exact_fake_commands_and_simulation_labels(self):
        shot=DryRunShot(self.config,self.adapter)
        shot.trigger(1,.9)
        report=shot.consume(self.observation(),True,1.01)
        commands=[event['message'] for event in report['events'] if event['direction']=='host_to_fake']
        self.assertEqual([m['cmd'] for m in commands],['SET_POS','MOVE','MOVE'])
        self.assertEqual([m['id'] for m in commands],[1,2,3])
        self.assertAlmostEqual(commands[1]['y_mm'],152.5)
        self.assertAlmostEqual(commands[2]['y_mm'],390)
        self.assertEqual(commands[2]['v_mm_ms'],0)
        self.assertTrue(report['simulation_only'])
        self.assertIsNone(report['physical_motion_ms'])
        self.assertIsNone(report['controller_planning_ms'])
        for command in commands:
            self.assertLessEqual(len(json.dumps(command).encode())+1,255)
        with tempfile.TemporaryDirectory() as temp:
            shot.config=copy.deepcopy(shot.config)
            shot.config['_output']=Path(temp)
            saved=shot.save()
            self.assertEqual(json.loads(saved.read_text())['status'],'simulated_complete')

    def test_rejections_emit_no_moves(self):
        cases=[(self.observation(puck=None),True,1.01),
               (self.observation(),False,1.01),
               (self.observation(receipt=.5),True,1.01),
               (self.observation(puck=(327.5,800)),True,1.01),
               (self.observation(puck=(327.5,100)),True,1.01)]
        for observation,visible,now in cases:
            shot=DryRunShot(self.config,self.adapter)
            shot.trigger(1,.4)
            report=shot.consume(observation,visible,now)
            self.assertEqual(report['status'],'rejected')
            self.assertEqual(report['events'],[])
            self.assertIsNone(shot.plan)

    def test_fake_stage_rejection_does_not_issue_strike(self):
        shot=DryRunShot(self.config,self.adapter,
                       fake_factory=lambda workspace:FakeGantry(workspace,reject_move_number=1))
        shot.trigger(1,.9)
        report=shot.consume(self.observation(),True,1.01)
        self.assertEqual(report['status'],'rejected')
        commands=[e['message']['cmd'] for e in report['events'] if e['direction']=='host_to_fake']
        self.assertEqual(commands,['SET_POS','MOVE','STOP'])
        self.assertIsNone(shot.plan)

    def test_invalid_mode_and_missing_calibration_config(self):
        for edit in (lambda c:c.update(mode='live'),
                     lambda c:c.update(max_age_ms=0),
                     lambda c:c.update(output_directory='../../outside'),
                     lambda c:c.update(simulated_start_planner_mm=[0,0])):
            config=json.loads(DEFAULT_SHOT_CONFIG.read_text())
            edit(config)
            with tempfile.TemporaryDirectory() as temp:
                file=Path(temp)/'invalid.json'
                file.write_text(json.dumps(config))
                with self.assertRaises(ValueError):load_shot_settings(file)

    def test_no_serial_import_in_bridge(self):
        import builtins
        original=builtins.__import__
        def guarded(name,*args,**kwargs):
            if name=='serial' or name.startswith('serial.'):
                raise AssertionError('Dry-run must never import motor transport')
            return original(name,*args,**kwargs)
        with patch('builtins.__import__',side_effect=guarded):
            plan=create_plan([327.5,350],self.config,self.adapter)
            self.assertIsNotNone(plan)


if __name__=='__main__':unittest.main()

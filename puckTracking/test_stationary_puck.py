"""Offline source tests; no camera or physical serial connection."""
import unittest
from unittest.mock import patch
import numpy as np
from camera_contact import homed_session, validate_state, checked_goal
from shot_bridge import load_shot_settings, DEFAULT_SHOT_CONFIG

class StationaryPuckTests(unittest.TestCase):
    def setUp(self):
        self.settings,self.adapter=load_shot_settings(DEFAULT_SHOT_CONFIG)
        self.config=dict(homing_enabled=True,limit_interrupt=True,limit_recovery='home_only',x_min=60,x_max=603,y_min=61,y_max=634,v_mm_ms=.3,a_mm_ms2=.003)
        self.state=dict(homed=True,moving=False,x_mm=100,y_mm=200,position_source='switch_homing')
    def test_homed_start_from_state_not_hardcoded(self):
        client=object()
        with patch('camera_contact.query',side_effect=[self.config,self.state]) as query:
            initial,settings,config=homed_session(client,self.settings)
        np.testing.assert_allclose(initial,[100,200])
        self.assertEqual(settings['workspace_mm']['ymax'],634)
        self.assertEqual([c.args[1] for c in query.call_args_list],['CONFIG','STATE'])
        self.assertEqual(config['v_mm_ms'],.3)
    def test_manual_initialization_rejected(self):
        for source in ['manual_set_pos','unknown',None]:
            state=dict(self.state,position_source=source)
            with self.assertRaises(ValueError): validate_state(state,self.settings['workspace_mm'],True)
    def test_failed_or_moving_home_rejected(self):
        for changes in [dict(homed=False),dict(moving=True),dict(faults=1),dict(limits=1)]:
            with self.assertRaises(ValueError): validate_state(dict(self.state,**changes),self.settings['workspace_mm'],True)
    def test_puck_center_goal_uses_updated_workspace(self):
        with patch('camera_contact.query',side_effect=[self.config,self.state]):
            initial,settings,_=homed_session(object(),self.settings)
        goal=checked_goal([320,620],initial,settings,self.adapter)
        np.testing.assert_allclose(goal['contact_gantry_mm'],[320,620])
        with self.assertRaises(ValueError): checked_goal([320,640],initial,settings,self.adapter)

if __name__=='__main__': unittest.main()

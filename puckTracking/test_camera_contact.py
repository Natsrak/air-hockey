import unittest
import numpy as np
from camera_contact import validate_state, checked_goal
from shot_bridge import load_shot_settings, DEFAULT_SHOT_CONFIG

class CameraContactTests(unittest.TestCase):
    def setUp(self):
        self.config,self.adapter=load_shot_settings(DEFAULT_SHOT_CONFIG)
        self.state=dict(homed=True,moving=False,x_mm=265.05,y_mm=392.9)
    def test_stopped_position_and_contact(self):
        start=validate_state(self.state,self.config['workspace_mm'])
        goal=checked_goal([329,565],start,self.config,self.adapter)
        np.testing.assert_allclose(goal['contact_gantry_mm'],[329,565])
        self.assertEqual(goal['speed_mm_ms'],0)
        self.assertEqual(goal['target_mode'],'puck_center')
    def test_uninitialized_moving_and_faults_rejected(self):
        for changes in [dict(homed=False),dict(moving=True),dict(faults=1),dict(limits=1),dict(x_mm=float('nan'))]:
            with self.assertRaises(ValueError): validate_state(dict(self.state,**changes),self.config['workspace_mm'])
    def test_long_move_inside_workspace_allowed(self):
        goal=checked_goal([500,565],[100,100],self.config,self.adapter)
        np.testing.assert_allclose(goal['contact_gantry_mm'],[500,565])
    def test_contact_outside_workspace_rejected(self):
        with self.assertRaises(ValueError): checked_goal([500,800],[100,100],self.config,self.adapter)
    def test_nonzero_arrival_rejected(self):
        with self.assertRaises(ValueError): checked_goal([329,565],[265.05,392.9],dict(self.config,contact_speed_mm_ms=.01),self.adapter)
    def test_rest_arrival_allows_start_ahead_of_contact(self):
        goal=checked_goal([329,450],[329,500],self.config,self.adapter)
        np.testing.assert_allclose(goal['contact_gantry_mm'],[329,450])

if __name__=='__main__': unittest.main()

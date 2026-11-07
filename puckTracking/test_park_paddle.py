import json
from pathlib import Path
import unittest
from unittest.mock import Mock,patch
import numpy as np
from park_paddle import defensive_midpoint,park_client,MEASUREMENTS

class ParkTests(unittest.TestCase):
    def test_midpoint_uses_measurements(self):
        data=json.loads(MEASUREMENTS.read_text())
        np.testing.assert_allclose(defensive_midpoint(data),[330.2,207.645])
    def test_park_reuses_homed_position_and_meter_transport(self):
        client=Mock()
        settings=dict(workspace_mm=dict(xmin=59,xmax=603,ymin=60,ymax=634))
        final=dict(homed=True,moving=False,position_source='switch_homing',x_mm=330.2,y_mm=207.645)
        with patch('park_paddle.homed_session',return_value=(np.array([60.,61.]),settings,{})),patch('park_paddle.query',return_value=final):
            park_client(client)
        client.move_and_wait.assert_called_once()
        sent=client.move_and_wait.call_args.kwargs
        np.testing.assert_allclose([sent['x_m'],sent['y_m']],[.3302,.207645],rtol=0,atol=1e-12)
        self.assertEqual(sent['angle_rad'],0)
        self.assertEqual(sent['timeout'],10)
        client.stop.assert_not_called()
    def test_invalid_home_never_sends_move(self):
        client=Mock()
        with patch('park_paddle.homed_session',side_effect=ValueError('not homed')):
            with self.assertRaises(ValueError):park_client(client)
        client.move_and_wait.assert_not_called()
    def test_failure_requests_stop(self):
        client=Mock();client.move_and_wait.side_effect=TimeoutError()
        settings=dict(workspace_mm=dict(xmin=59,xmax=603,ymin=60,ymax=634))
        with patch('park_paddle.homed_session',return_value=(np.array([60.,61.]),settings,{})):
            with self.assertRaises(TimeoutError):park_client(client)
        client.stop.assert_called_once()

if __name__=='__main__':unittest.main()

import unittest
from unittest.mock import Mock, patch
from puckIntercept.controller import idle_state, validate_motion_limits, set_motion_limits, disable_stream


def state(moving=False, **changes):
    result = dict(homed=True, position_source='switch_homing', moving=moving,
                  x_mm=330, y_mm=207.645, t_ms=1000)
    result.update(changes)
    return result


class ControllerTests(unittest.TestCase):
    def test_stream_timeout_retries_only_idempotent_command(self):
        client=Mock(next_id=100)
        client.wait_for_status.side_effect=[TimeoutError(),dict(status='ACCEPTED')]
        with patch('gantry.home_pico.send') as send:
            disable_stream(client)
            self.assertEqual(send.call_count,2)
            for call in send.call_args_list:
                self.assertEqual(call.args[1],dict(id=100,cmd='STREAM',hz=0))
        self.assertEqual(client.next_id,101)

    def test_stream_failure_is_bounded_and_does_not_home(self):
        client=Mock(next_id=100)
        client.wait_for_status.side_effect=TimeoutError()
        with patch('gantry.home_pico.send') as send, self.assertRaisesRegex(TimeoutError,'no HOME or MOVE'):
            disable_stream(client)
        self.assertEqual(send.call_count,3)

    def test_stream_firmware_error_is_not_retried(self):
        client=Mock(next_id=100)
        client.wait_for_status.side_effect=RuntimeError('firmware error')
        with patch('gantry.home_pico.send') as send, self.assertRaises(RuntimeError):
            disable_stream(client)
        send.assert_called_once()

    def test_transient_motion_is_refreshed(self):
        query = Mock(side_effect=[state(True), state(False, t_ms=1010)])
        self.assertIs(idle_state(None, query)['moving'], False)
        self.assertEqual(query.call_count, 2)

    def test_later_trial_does_not_inherit_motion_flag(self):
        query = Mock(side_effect=[state(False), state(False, t_ms=6000)])
        self.assertFalse(idle_state(None, query)['moving'])
        self.assertFalse(idle_state(None, query)['moving'])

    def test_actual_motion_is_not_treated_as_idle(self):
        with self.assertRaisesRegex(RuntimeError, 'unexpected motion'):
            idle_state(None, Mock(return_value=state(True)), timeout=0)

    def test_fault_aborts_instead_of_retrying(self):
        with self.assertRaisesRegex(RuntimeError, 'fault/limit'):
            idle_state(None, Mock(return_value=state(False, faults=1)))

    def test_limits_follow_gantry_hard_caps(self):
        validate_motion_limits(1000, 10000)
        validate_motion_limits(2500, 40000)
        for speed, accel in [(2501, 10000), (1000, 40001), (0, 10000), (float('nan'), 10000)]:
            with self.assertRaises(ValueError):
                validate_motion_limits(speed, accel)

    def test_limit_units_and_readback(self):
        client = Mock(next_id=100)
        query = Mock(side_effect=[state(False), dict(v_mm_ms=1, a_mm_ms2=.01)])
        with patch('gantry.home_pico.send') as send:
            set_motion_limits(client, query, 1000, 10000)
            self.assertEqual(send.call_args[0][1], dict(id=100, cmd='LIMITS', v_mm_ms=1, a_mm_ms2=.01))
        query = Mock(side_effect=[state(False), dict(v_mm_ms=.3, a_mm_ms2=.003)])
        with patch('gantry.home_pico.send'), self.assertRaises(RuntimeError):
            set_motion_limits(client, query, 1000, 10000)

    def test_axis_limits_and_missing_or_mismatched_readback(self):
        expected = dict(v_mm_ms=1.5, a_mm_ms2=.011, ax_mm_ms2=.011, ay_mm_ms2=.007)
        for readback in (expected, dict(expected, ay_mm_ms2=.006),
                         {k: v for k, v in expected.items() if k != 'ax_mm_ms2'}):
            client = Mock(next_id=100)
            query = Mock(side_effect=[state(False), readback])
            with patch('gantry.home_pico.send') as send:
                if readback == expected:
                    set_motion_limits(client, query, 1500, 11000, acceleration_x=11000, acceleration_y=7000)
                    self.assertEqual(send.call_args[0][1], dict(id=100, cmd='LIMITS', **expected))
                else:
                    with self.assertRaises(RuntimeError):
                        set_motion_limits(client, query, 1500, 11000, acceleration_x=11000, acceleration_y=7000)


if __name__ == '__main__':
    unittest.main()

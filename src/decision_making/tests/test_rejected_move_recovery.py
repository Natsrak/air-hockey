# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Recover only a matched no_solution; retain fatal safety/transport handling."""
import unittest
from types import SimpleNamespace
from decision_making.hardware.controller import Controller


class RejectionTests(unittest.TestCase):
    def make_controller(self):
        meta = dict(x_min=.059864, x_max=.603076, defense_y=.207645)
        state = dict(homed=True, position_source='switch_homing',
                     x_mm=331.47, y_mm=207.645, vx_mm_ms=0, vy_mm_ms=0)
        client = SimpleNamespace(safety_recovery_active=False, observe_response=lambda m: None)
        c = Controller(client, meta, state, clock=lambda: 1.)
        c.pending = dict(id=42, x=.5, y=.207645, sent=1.)
        return c

    def test_matched_rejection_preserves_reference_and_allows_new_target(self):
        c = self.make_controller()
        before = c.reference.state(1.)
        c._receive(dict(id=42, status='ERROR', reason='no_solution'), 1.01)
        self.assertIsNone(c.pending)
        self.assertEqual(c.reference.state(1.), before)
        self.assertTrue(c.target(.45))
        self.assertEqual(c.drain_events()[0]['event'], 'move_rejected')

    def test_unmatched_or_safety_error_still_fatal(self):
        for message in (dict(id=99, status='ERROR', reason='no_solution'),
                        dict(id=42, status='ERROR', reason='not_homed')):
            with self.assertRaises(RuntimeError):
                self.make_controller()._receive(message, 1.01)
        c = self.make_controller()
        c.client.safety_recovery_active = True
        with self.assertRaises(RuntimeError):
            c._receive(dict(id=42, status='ERROR', reason='no_solution'), 1.01)

    def test_planning_failures_do_not_end_session(self):
        for reason in ('out_of_bounds', 'too_fast', 'too_hard', 'bad_time', 'too_late'):
            c = self.make_controller()
            c._receive(dict(id=42, status='ERROR', reason=reason), 1.01)
            self.assertIsNone(c.pending)
            c.check()
            self.assertEqual(c.drain_events()[0]['reason'], reason)

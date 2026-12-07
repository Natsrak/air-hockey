"""Synthetic checks for the K5 serial exchange and K6 measurement functions."""
import math
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from analyze_trajectory import Clock, Plan, detect, drift_stats, fit_arc, planned_center, reference_stats
from arrival_benchmark import collect_move, summary


class Peer:
    def __init__(self, replies):
        self.next_id = 42
        self.ser = object()
        self.replies = iter(replies)

    def wait_for_status(self, ident, status, timeout, callback):
        for packet in self.replies:
            if packet['id'] == ident:
                callback(packet)
                if packet['status'] == status:
                    return packet
        raise TimeoutError(status)


class Benchmarks(unittest.TestCase):
    def test_arrival_before_or_after_done_is_collected(self):
        accepted = dict(id=42, status='ACCEPTED')
        done = dict(id=42, status='DONE')
        result = dict(id=42, status='ARRIVAL', outcome='measured', observed_arrival_us=12000)
        for replies in ([accepted, result, done], [accepted, done, result]):
            with patch('arrival_benchmark.send') as send:
                self.assertEqual(collect_move(Peer(replies), (120, 220), 1, arrival=True), (accepted, result))
            self.assertIs(send.call_args.args[1]['measure_arrival'], True)
        self.assertEqual(summary([-2100, 100, 2400])['over_2000_us'], 2)

    def test_interrupted_moves_do_not_wait_for_timing(self):
        replies = [dict(id=42, status='ACCEPTED'), dict(id=42, status='PREEMPTED')]
        with patch('arrival_benchmark.send'), self.assertRaisesRegex(RuntimeError, 'MOVE interrupted'):
            collect_move(Peer(replies), (120, 220), 1, arrival=True)

    def test_clock_alignment_preserves_serial_bracket_and_drift(self):
        clocks = Clock([dict(host_send_ns=999000, host_receive_ns=1001000, pico_us=3000)],
                       [dict(host_send_ns=1998000, host_receive_ns=2002000, pico_us=4004)])
        estimate, low, high = clocks.frame(.0015)
        np.testing.assert_allclose((estimate, low, high), (3502, 3500.5, 3503.5))

    def test_partial_arc_fits_but_straight_contour_does_not(self):
        angles = np.linspace(-1, 1, 100)
        target = np.array([100., 150.])
        points = target + np.column_stack((np.cos(angles), np.sin(angles))) * 45
        np.testing.assert_allclose(fit_arc(points, 45), target, atol=.2)
        self.assertIsNone(fit_arc(np.column_stack((np.linspace(40, 120, 100), np.full(100, 75))), 45))

    def test_time_matched_error_exposes_lag_on_the_correct_path(self):
        plan = Plan(1000, 2000, [(0., 1., 100., 200., 100., 0., 0., 0., 0., 0.),
                                  (1., 1e30, 200., 200., 0., 0., 0., 0., 0., 0.)])
        self.assertIsNone(planned_center(plan, 1999))
        expected = planned_center(plan, 502000)
        self.assertEqual(expected, (150., 200.))
        self.assertEqual(math.dist((120., 200.), expected), 30.)

    def test_red_detector_uses_physical_pixels_without_plan(self):
        image = np.zeros((380, 540, 3), dtype=np.uint8)
        cv2.circle(image, (135, 150), 55, (0, 0, 255), -1)
        bands = [dict(lower=(0, 130, 30), upper=(4, 255, 255))]
        found, reason = detect(image, np.eye(3), bands, 55, 540, 380)
        self.assertEqual(reason, '')
        np.testing.assert_allclose(found, (135, 150), atol=1)
        cv2.circle(image, (400, 150), 55, (0, 0, 255), -1)
        self.assertEqual(detect(image, np.eye(3), bands, 55, 540, 380)[1], 'ambiguous_red_arc')
        self.assertEqual(detect(image * 0, np.eye(3), bands, 55, 540, 380)[1], 'no_reliable_red_arc')

    def test_reference_drift_retains_absolute_position_errors(self):
        desired = (330., 200.)
        stats = {f'before_{i}': reference_stats([(332., 198.)] * 30, desired) for i in range(1, 4)}
        stats['after'] = reference_stats([(332.6, 198.6)] * 30, desired)
        result = drift_stats(stats)
        self.assertAlmostEqual(result['radial_mm'], math.hypot(.6, .6))
        self.assertAlmostEqual(result['references']['before_1']['radial_mm'], math.sqrt(8))
        self.assertEqual(result['status'], 'pass')
        stats['before_3'] = reference_stats([(335., 198.)] * 30, desired)
        self.assertEqual(drift_stats(stats)['status'], 'inconclusive')


if __name__ == '__main__':
    unittest.main()

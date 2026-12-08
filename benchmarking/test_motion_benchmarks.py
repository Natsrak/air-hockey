"""Synthetic checks for the K5 serial exchange and K6 measurement functions."""
import math
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from analyze_trajectory import (PATH_LIMIT_MM, RING_BANDS, Clock, Plan, aligned_errors, apply_affine, detect, drift_stats,
                                estimate_lag, fit_arc, path_distance, path_errors, planned_center, polyline_distances,
                                reference_stats, rim_correction)
from arrival_benchmark import summary
from gantry_bench import collect_move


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
    def test_k6_caliper_gaps_give_signed_full_drift(self):
        from trajectory_capture import caliper_offset
        # Marks start touching the rim. A +X drift of 1.2 mm opens 1.2 at the -X mark and
        # covers the +X mark; a -Y drift of 0.5 opens 0.5 at the +Y mark.
        self.assertEqual(caliper_offset([1.2, 0, 0, .5]), [1.2, -.5])
        self.assertEqual(caliper_offset([0, .7, .3, 0]), [-.7, .3])
        self.assertEqual(caliper_offset([.4, -.1]), [.4, -.1])

    def test_arrival_before_or_after_done_is_collected(self):
        accepted = dict(id=42, status='ACCEPTED')
        done = dict(id=42, status='DONE')
        result = dict(id=42, status='ARRIVAL', outcome='measured', observed_arrival_us=12000)
        for replies in ([accepted, result, done], [accepted, done, result]):
            with patch('gantry_bench.send') as send:
                self.assertEqual(collect_move(Peer(replies), (120, 220), 1, arrival=True), (accepted, result))
            self.assertIs(send.call_args[0][1]['measure_arrival'], True)
        self.assertEqual(summary([-2100, 100, 2400])['over_2000_us'], 2)

    def test_interrupted_moves_do_not_wait_for_timing(self):
        replies = [dict(id=42, status='ACCEPTED'), dict(id=42, status='PREEMPTED')]
        with patch('gantry_bench.send'), self.assertRaisesRegex(RuntimeError, 'MOVE interrupted'):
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
        self.assertEqual(math.hypot(120. - expected[0], 200. - expected[1]), 30.)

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

    def test_rim_correction_reports_no_validation_stops(self):
        matrix, report = rim_correction([])
        self.assertIsNone(matrix)
        self.assertEqual(report['points'], 0)
        self.assertEqual(report['raw_errors_mm'], [])

    def test_blob_detector_takes_the_largest_red_contour(self):
        image = np.zeros((380, 540, 3), dtype=np.uint8)
        cv2.rectangle(image, (100, 120), (160, 180), (0, 0, 255), -1)
        cv2.circle(image, (400, 150), 15, (0, 0, 255), -1)
        bands = [dict(lower=(0, 130, 30), upper=(4, 255, 255))]
        found, reason = detect(image, np.eye(3), bands, 55, 540, 380, 'blob')
        self.assertEqual(reason, '')
        np.testing.assert_allclose(found, (130, 150), atol=1)
        self.assertEqual(detect(image * 0, np.eye(3), bands, 55, 540, 380, 'blob')[1], 'no_red_blob')

    @staticmethod
    def occluded_mallet(center=(260, 190), radius=55):
        """Gray table, dark-red mallet (hue 0), orange arm over its -x side, black chain on top."""
        image = np.full((380, 540, 3), 200, dtype=np.uint8)
        cv2.circle(image, center, radius, (0, 0, 140), -1)
        cv2.rectangle(image, (0, center[1] - 30), (center[0] - 10, center[1] + 30), (0, 128, 255), -1)
        cv2.rectangle(image, (center[0] - 20, center[1] - radius - 5), (center[0] + 25, center[1] - 25),
                      (20, 20, 20), -1)
        return image

    def test_ring_detector_fits_the_rim_and_ignores_arm_and_chain_edges(self):
        image = self.occluded_mallet()
        found, reason = detect(image, np.eye(3), RING_BANDS, 55, 540, 380, 'ring')
        self.assertEqual(reason, '')
        np.testing.assert_allclose(found, (260, 190), atol=.5)
        # The blob centroid of the same mask is pulled toward the visible part.
        blob, _ = detect(image, np.eye(3), RING_BANDS, 55, 540, 380, 'blob')
        self.assertGreater(np.linalg.norm(np.subtract(blob, (260, 190))), 5)

    def test_ring_detector_takes_red_on_both_sides_of_hue_zero(self):
        image = self.occluded_mallet()
        half = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.ellipse(half, (260, 190), (56, 56), 0, -90, 90, 255, -1)  # the +x half
        mallet = np.all(image == (0, 0, 140), axis=2)
        image[(half > 0) & mallet] = cv2.cvtColor(np.uint8([[[175, 230, 140]]]), cv2.COLOR_HSV2BGR)[0, 0]
        found, reason = detect(image, np.eye(3), RING_BANDS, 55, 540, 380, 'ring')
        self.assertEqual(reason, '')
        np.testing.assert_allclose(found, (260, 190), atol=.5)

    def test_ring_detector_rejects_the_wrong_radius_and_a_bare_table(self):
        image = self.occluded_mallet(radius=75)
        self.assertEqual(detect(image, np.eye(3), RING_BANDS, 55, 540, 380, 'ring')[1], 'no_rim_ring')
        self.assertEqual(detect(np.full((380, 540, 3), 200, np.uint8), np.eye(3), RING_BANDS, 55, 540, 380,
                                'ring')[1], 'no_rim_ring')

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

    def test_rim_correction_removes_parallax_and_is_scored_leave_one_out(self):
        truth = [(x, y) for y in (120., 345., 580.) for x in (110., 330., 550.)]
        nadir = np.array([330., 600.])
        # The rim sits above the calibrated surface: its image shifts away from the camera nadir.
        seen = [tuple(nadir + (np.array(p) - nadir) * 1.02 + (1.5, -.5)) for p in truth]
        validation = [dict(center_mm=list(s_), desired_mm=list(t)) for s_, t in zip(seen, truth)]
        matrix, report = rim_correction(validation)
        self.assertGreater(max(report['raw_errors_mm']), 5)
        self.assertLess(report['loo_max_mm'], 1e-6)
        np.testing.assert_allclose(apply_affine(matrix, seen[4])[0], truth[4], atol=1e-6)
        self.assertEqual(len(report['loo_errors_mm']), 9)

    def test_global_lag_estimate_recovers_a_known_delay(self):
        # 1 s straight move along x from 100 to 300 mm, then hold.
        plan = Plan(0, 0, [(0., 1., 100., 200., 0., 0., 600., 0., -400., 0.),
                           (1., 1e30, 300., 200., 0., 0., 0., 0., 0., 0.)])
        samples = {1: []}
        for frame in range(130):
            pico_us = 8333 * frame
            delayed = planned_center(plan, pico_us - 12000)
            if delayed is not None:
                samples[1].append((pico_us, np.array(delayed)))
        lag_ms, curve = estimate_lag(samples, {1: plan}, np.zeros(2), None)
        self.assertEqual(lag_ms, 12.)
        self.assertLess(max(path_errors(samples, {1: plan}, np.zeros(2), None, 12000)[1]), 1e-6)
        self.assertGreater(max(path_errors(samples, {1: plan}, np.zeros(2), None)[1]), 1)


    @staticmethod
    def straight_move():
        # 1 s move along x from 100 to 300 mm (peak 300 mm/s), then hold.
        return Plan(0, 0, [(0., 1., 100., 200., 0., 0., 600., 0., -400., 0.),
                           (1., 1e30, 300., 200., 0., 0., 0., 0., 0., 0.)])

    def test_aligned_check_cancels_a_constant_camera_delay(self):
        plan = self.straight_move()
        rows = [(8333 * frame, np.array(planned_center(plan, 8333 * frame - 20000)))
                for frame in range(3, 122)]
        result = aligned_errors(rows, plan)
        self.assertEqual(result['shift_ms'], 20.)
        self.assertLess(result['maximum_mm'], 1e-6)
        self.assertEqual(result['over_20_mm'], 0)
        self.assertGreater(max(path_errors({1: rows}, {1: plan}, np.zeros(2), None)[1]), 1)

    def test_aligned_check_catches_a_mid_move_pause_the_path_check_misses(self):
        plan = self.straight_move()

        def paused(seconds):  # the mallet stops for 200 ms halfway, then finishes late
            return seconds if seconds < .5 else .5 if seconds < .7 else seconds - .2

        rows = [(8333 * frame, np.array(plan.evaluate(min(paused(8333 * frame / 1e6), plan.stop_s))[0]))
                for frame in range(0, 157)]
        result = aligned_errors(rows, plan)
        self.assertGreater(result['maximum_mm'], PATH_LIMIT_MM)
        self.assertGreater(result['over_20_mm'], 0)
        shape = path_distance(rows, plan)
        self.assertLess(max(shape['camera_to_plan_mm'], shape['plan_to_camera_mm']), 1.)

    def test_aligned_check_needs_five_frames_inside_the_move(self):
        plan = self.straight_move()
        rows = [(100000 * frame, np.array(planned_center(plan, 100000 * frame))) for frame in range(4)]
        self.assertIsNone(aligned_errors(rows, plan))

    def test_polyline_distance_uses_segments_not_vertices(self):
        line = [(0., 0.), (10., 0.)]
        self.assertEqual(polyline_distances([(5., 3.), (15., 0.)], line), [3., 5.])


if __name__ == '__main__':
    unittest.main()


class PanelPromptTests(unittest.TestCase):
    """K1 and K4 --panel: JSON prompts for the touchscreen, and quit (Done) ends the run cleanly."""

    def events(self, printed):
        import json
        return [json.loads(call.args[0]) for call in printed.call_args_list
                if call.args and str(call.args[0]).startswith('{')]

    def test_k1_panel_prompts_and_done(self):
        import detection_benchmark as k1
        reading = dict(x=101., y=199., std_x=.2, std_y=.3, detected=60, processed=60, rate=1.)
        writer = unittest.mock.Mock()
        with patch.object(k1, 'sample', return_value=reading), \
                patch('builtins.input', side_effect=['100 200', 'quit']), patch('builtins.print') as printed:
            rows = k1.collect(None, None, dict(downsample=1, max_age_ms=50), writer, 10., panel=True)
        self.assertEqual(len(rows), 1)
        prompts = [e for e in self.events(printed) if e['event'] == 'benchmark_prompt']
        self.assertEqual([p['title'] for p in prompts], ['Position 1', 'Position 2'])
        self.assertTrue(all(p['mode'] == 'xy' and p['done'] == 'Done' for p in prompts))
        self.assertTrue(prompts[1]['detail'].startswith('Last 1.4 mm, 100% seen.'))

    def test_k4_panel_asks_for_four_gaps(self):
        import movement_benchmark as k4
        points = dict(A=(200., 200.), B=(454., 200.), C=(454., 454.), D=(200., 454.))
        writer = unittest.mock.Mock()
        with patch.object(k4, 'collect_move', return_value=(dict(t_ms=1), None)), \
                patch.object(k4, 'target_state', return_value=dict(x_mm=454., y_mm=200.)), \
                patch('builtins.input', side_effect=['10 12 9 8.5', 'quit']), patch('builtins.print') as printed:
            rows, complete = k4.run_route(None, dict(park_timeout_s=5), points, 'switch_homing', 3, writer, False,
                                          panel=True)
        self.assertFalse(complete)
        self.assertEqual((rows[0]['offset_x_mm'], rows[0]['offset_y_mm']), (1.0, -.25))
        prompts = [e for e in self.events(printed) if e['event'] == 'benchmark_prompt']
        self.assertEqual(prompts[0]['labels'], ['L', 'R', 'N', 'F'])
        self.assertEqual([p['title'] for p in prompts], ['Stop 1/42 at B', 'Stop 2/42 at C'])

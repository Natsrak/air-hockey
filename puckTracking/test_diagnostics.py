"""Offline Part 1A tests; no physical camera or motor connection."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import diagnostics
from nano import vision

CONFIG = Path(__file__).parent/'configs/diagnostics.json'


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(CONFIG.read_text())

    def test_all_contours_baseline_reasons_and_ambiguity(self):
        frame = np.zeros((300, 500, 3), np.uint8)
        cv2.circle(frame, (60, 70), 18, (0, 0, 255), -1)
        cv2.circle(frame, (170, 70), 38, (0, 0, 255), -1)
        cv2.circle(frame, (280, 70), 5, (0, 0, 255), -1)
        cv2.rectangle(frame, (340, 50), (470, 65), (0, 0, 255), -1)
        original = frame.copy()
        candidates, mask = vision.analyze_red(frame)
        self.assertEqual(len(candidates), 4)
        self.assertEqual(sum(c['accepted'] for c in candidates), 2)
        self.assertIn('AMBIGUOUS', diagnostics.baseline_status(candidates))
        self.assertTrue(any('area too small' in c['reasons'] for c in candidates))
        self.assertTrue(any('not circular enough' in c['reasons'] for c in candidates))
        for candidate in candidates:
            self.assertGreater(candidate['radius_px'], 0)
            self.assertTrue(np.isfinite(candidate['circularity']))
        annotated = diagnostics.annotated_frame(frame, candidates)
        np.testing.assert_array_equal(frame, original)
        self.assertFalse(np.array_equal(annotated, frame))
        self.assertEqual(mask.shape, frame.shape[:2])
        # JSON output must not contain NumPy contours or scalar objects.
        json.dumps(diagnostics.public_candidates(candidates), allow_nan=False)

    def test_hue_wrap_empty_frame_and_legacy_api(self):
        hsv = np.zeros((120, 220, 3), np.uint8)
        cv2.circle(hsv, (50, 60), 20, (3, 255, 200), -1)
        cv2.circle(hsv, (150, 60), 20, (177, 255, 200), -1)
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        candidates, _ = vision.analyze_red(frame)
        self.assertEqual(sum(c['accepted'] for c in candidates), 2)
        puck, mask = vision.detect(frame)
        self.assertIsNotNone(puck)
        self.assertEqual(len(puck), 4)
        candidates, _ = vision.analyze_red(np.zeros_like(frame))
        self.assertEqual(candidates, [])
        self.assertEqual(diagnostics.baseline_status(candidates), 'No objects pass baseline')
        self.assertIsNone(vision.detect(frame, [[0, 0], [10, 0], [10, 10], [0, 10]])[0])

    def test_settings_defaults_validation_and_output_scope(self):
        settings, output = diagnostics.load_settings(CONFIG)
        args = diagnostics.camera_args(settings, '1')
        self.assertEqual(args.source, '1')
        self.assertIsNone(args.width)
        self.assertIsNone(args.height)
        self.assertIsNone(args.fps)
        self.assertEqual(settings['camera']['source'], '0')
        self.assertEqual(output, diagnostics.ROOT/'logs/diagnostics')
        for edit in [lambda c: c['hsv'].update(kernel_size=4),
                     lambda c: c['hsv']['ranges'][0].update(lower=[180, 0, 0]),
                     lambda c: c['camera'].update(width=0),
                     lambda c: c.update(output_directory='../../outside'),
                     lambda c: c['recording'].update(max_seconds=float('nan'))]:
            with tempfile.TemporaryDirectory() as temp:
                config = copy.deepcopy(self.config)
                edit(config)
                path = Path(temp)/'bad.json'
                path.write_text(json.dumps(config))
                with self.assertRaises(ValueError):
                    diagnostics.load_settings(path)

    def test_default_camera_mode_and_failure_counters(self):
        frame = np.zeros((100, 200, 3), np.uint8)
        class Capture:
            def __init__(self, responses):
                self.responses = iter(responses)
                self.set_calls = []
                self.released = False
            def isOpened(self): return True
            def read(self): return next(self.responses)
            def set(self, *args): self.set_calls.append(args)
            def getBackendName(self): return 'fake'
            def get(self, prop): return 15
            def release(self): self.released = True
        first = Capture([(False, None), (True, frame), (False, None), (False, None)])
        second = Capture([(True, frame)])
        args = diagnostics.camera_args(self.config)
        args.read_failures = 2
        camera = vision.Camera(args)
        with patch.object(vision.cv2, 'VideoCapture', side_effect=[first, second]), \
             patch.object(vision.time, 'sleep'), contextlib.redirect_stdout(io.StringIO()):
            camera.open()
            camera.read()  # warmup/pending frame
            camera.read()  # two failed reads -> reconnect -> pending frame
            camera.close()
        self.assertEqual(first.set_calls, [])
        self.assertEqual(second.set_calls, [])
        self.assertEqual(camera.startup_read_failures, 1)
        self.assertEqual(camera.read_failures_total, 2)
        self.assertEqual(camera.reconnects, 1)
        self.assertEqual(camera.open_attempts, 2)
        self.assertTrue(first.released and second.released)

    def test_fps_timing_and_candidate_pages(self):
        camera = type('Camera', (), dict(read_failures_total=2, startup_read_failures=1,
                                        reconnects=1, open_attempts=2))()
        frame = np.zeros((240, 320, 3), np.uint8)
        stats = diagnostics.FrameStats()
        candidates = [dict(id=i, x_px=20., y_px=30., area_px2=400., radius_px=12.,
                           circularity=.9, accepted=True, reasons=[]) for i in range(20)]
        for stamp in (0, .1, .2):
            row = stats.update(stamp, 5, 2, candidates, frame, camera)
        self.assertAlmostEqual(row['observed_fps'], 10)
        self.assertAlmostEqual(row['interval_ms'], 100)
        self.assertEqual(row['read_failures'], 2)
        panel, page = diagnostics.measurement_panel(row, 1, self.config['preview'], False)
        self.assertEqual(page, 1)
        self.assertEqual(panel.ndim, 3)
        panel, page = diagnostics.measurement_panel(row, 2, self.config['preview'], False)
        self.assertEqual(page, 0)

    def test_snapshots_recording_timeline_size_and_duration(self):
        with tempfile.TemporaryDirectory() as temp:
            artifacts = diagnostics.Artifacts(Path(temp), self.config)
            frame = np.full((120, 160, 3), 90, np.uint8)
            row = dict(frame=1, receipt_monotonic_s=12.3, candidates=[])
            try:
                artifacts.log(row)
                stem = artifacts.snapshot(frame, frame, frame[:, :, 0], row)
                self.assertTrue(Path(str(stem)+'_measurements.json').exists())
                np.testing.assert_array_equal(cv2.imread(str(stem)+'_raw.png'), frame)
                clip = artifacts.start_recording(frame, 15, 0)
                artifacts.record(frame, row, .1)
                artifacts.record(frame, row, 11)
                self.assertIsNone(artifacts.writer)
                cap = cv2.VideoCapture(str(clip)+'.avi')
                try:
                    ok, loaded = cap.read()
                    self.assertTrue(ok)
                    self.assertEqual(loaded.shape, frame.shape)
                finally:
                    cap.release()
                timeline = Path(str(clip)+'_frames.jsonl').read_text().splitlines()
                self.assertEqual(len(timeline), 1)
                self.assertEqual(json.loads(timeline[0])['receipt_monotonic_s'], 12.3)
                artifacts.start_recording(frame, 0, 20)
                with self.assertRaises(ValueError):
                    artifacts.record(np.zeros((100, 100, 3), np.uint8), row, 21)
                self.assertIsNone(artifacts.writer)
            finally:
                artifacts.close()
            self.assertEqual(len((artifacts.path/'frames.jsonl').read_text().splitlines()), 1)

    def test_preview_controls_and_cleanup_without_camera(self):
        frame = np.zeros((120, 240, 3), np.uint8)
        cv2.circle(frame, (80, 60), 20, (0, 0, 255), -1)
        class FakeCamera:
            closed = False
            read_failures_total = startup_read_failures = reconnects = 0
            open_attempts = 1
            def __init__(self, args): pass
            def open(self): pass
            def read(self): return frame.copy()
            def close(self): FakeCamera.closed = True
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root/'settings.json'
            config.write_text(json.dumps(self.config))
            argv = ['diagnostics.py', '--config', str(config)]
            with patch.object(diagnostics, 'ROOT', root), patch.object(diagnostics, 'Camera', FakeCamera), \
                 patch.object(sys, 'argv', argv), patch.object(cv2, 'namedWindow'), \
                 patch.object(cv2, 'imshow'), patch.object(cv2, 'getWindowProperty', return_value=1), \
                 patch.object(cv2, 'waitKey', side_effect=list(map(ord, 'srnrq'))), \
                 patch.object(cv2, 'destroyAllWindows') as destroy, contextlib.redirect_stdout(io.StringIO()):
                diagnostics.main()
            self.assertTrue(FakeCamera.closed)
            destroy.assert_called_once()
            sessions = list((root/'logs/diagnostics').iterdir())
            self.assertEqual(len(sessions), 1)
            self.assertTrue(list(sessions[0].glob('*_raw.png')))
            self.assertTrue(list(sessions[0].glob('clip*.avi')))
            rows = (sessions[0]/'frames.jsonl').read_text().splitlines()
            self.assertEqual(len(rows), 5)
            self.assertEqual(json.loads(rows[0])['width'], 240)


if __name__ == '__main__':
    unittest.main()

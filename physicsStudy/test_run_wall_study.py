"""Orchestration checks without opening cameras, SSH, GUI, or deleting real data."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import run_wall_study as runner


class FakeCapture:
    def __init__(self, code=0):
        self.stdout = iter(['Saved: /home/jetson/air-hockey-study/physicsStudy/runs/20261108T140000_123456Z\n'])
        self.code = code
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def wait(self): return self.code


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(runner, 'find_plot_python', return_value='/verified/python3')
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_record_transfer_process_review_prune_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            calls = []
            def script(name, *args):
                calls.append((name, args[0]))
                run = root/'physicsStudy/runs/jetson/20261108T140000_123456Z'
                if name == 'sync_jetson.py' and args[0] == 'fetch':
                    run.mkdir(parents=True)
                    (run/'frames.mjpg').write_bytes(b'test')
                    (run/'metadata.json').write_text(json.dumps({'status': 'completed'}))
                if name == 'review_trials.py':
                    (run/'trials.json').write_text(json.dumps(dict(pending_start_frame=None, ranges=[{'result': {'status': 'accepted'}}])))
            argv = ['run_wall_study.py', '--wall', 'top', '--name', 'trial1_top', '--prune']
            with patch.object(runner, 'ROOT', root), patch.object(runner, 'RESULTS', root/'results'), \
                 patch.object(runner, 'run_script', side_effect=script), patch.object(runner.subprocess, 'run'), \
                 patch.object(runner.subprocess, 'Popen', return_value=FakeCapture()), patch('builtins.input', return_value=''), \
                 patch.object(sys, 'argv', argv):
                runner.main()
            self.assertEqual([name for name, _ in calls], ['sync_jetson.py', 'sync_jetson.py', 'process_study.py', 'review_trials.py', 'sync_jetson.py'])
            self.assertEqual([arg for name, arg in calls if name == 'sync_jetson.py'], ['deploy', 'fetch', 'prune'])

    def test_paddle_and_corner_options_reach_processing_and_review(self):
        for collision, extra in [('paddle', ['--paddle-mode', 'stationary']), ('corner', ['--corner', 'bottom-right'])]:
            with self.subTest(collision=collision), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                calls = []
                def script(name, *args):
                    calls.append((name, args))
                    run = root/'physicsStudy/runs/jetson/20261108T140000_123456Z'
                    if name == 'sync_jetson.py' and args[0] == 'fetch':
                        run.mkdir(parents=True)
                        (run/'frames.mjpg').write_bytes(b'test')
                        (run/'metadata.json').write_text(json.dumps({'status': 'completed'}))
                    if name == 'review_trials.py':
                        (run/'trials.json').write_text(json.dumps(dict(pending_start_frame=None, ranges=[{'result': {'status': 'accepted'}}])))
                argv = ['run_wall_study.py', '--collision', collision, '--name', 'contact_test', '--keep-video', *extra]
                with patch.object(runner, 'ROOT', root), patch.object(runner, 'RESULTS', root/'results'), \
                     patch.object(runner, 'run_script', side_effect=script), patch.object(runner.subprocess, 'run'), \
                     patch.object(runner.subprocess, 'Popen', return_value=FakeCapture()), patch('builtins.input', return_value=''), \
                     patch.object(sys, 'argv', argv):
                    runner.main()
                process_args = next(args for name, args in calls if name == 'process_study.py')
                self.assertEqual('--puck-size-filter' in process_args, collision == 'paddle')
                review_args = next(args for name, args in calls if name == 'review_trials.py')
                self.assertEqual(review_args[review_args.index('--collision')+1], collision)
                self.assertTrue(all(item in review_args for item in extra))
                self.assertFalse(any(name == 'sync_jetson.py' and args[0] == 'prune' for name, args in calls))

    def test_failed_capture_does_not_fetch_or_prune(self):
        with tempfile.TemporaryDirectory() as folder:
            argv = ['run_wall_study.py', '--wall', 'top', '--name', 'trial1_top', '--prune']
            with patch.object(runner, 'RESULTS', Path(folder)), patch.object(runner, 'run_script') as script, \
                 patch.object(runner.subprocess, 'run'), patch.object(runner.subprocess, 'Popen', return_value=FakeCapture(1)), \
                 patch('builtins.input', return_value=''), patch.object(sys, 'argv', argv):
                with self.assertRaises(RuntimeError):
                    runner.main()
            self.assertEqual(len(script.call_args_list), 1)
            self.assertEqual(script.call_args_list[0][0][:2], ('sync_jetson.py', 'deploy'))

    def test_unfinished_review_retains_video_even_with_prune_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run = root/'physicsStudy/runs/jetson/recording1'
            run.mkdir(parents=True)
            (run/'frames.mjpg').write_bytes(b'test')
            (run/'positions.csv').write_text('test')
            (run/'metadata.json').write_text(json.dumps({'status': 'completed'}))
            (run/'trials.json').write_text(json.dumps(dict(wall='top', pending_start_frame=1, ranges=[])))
            argv = ['run_wall_study.py', '--run', 'recording1', '--wall', 'top', '--name', 'trial1_top', '--prune']
            with patch.object(runner, 'ROOT', root), patch.object(runner, 'RESULTS', root/'results'), \
                 patch.object(runner, 'run_script') as script, patch.object(runner.subprocess, 'run'), \
                 patch.object(sys, 'argv', argv):
                runner.main()
            self.assertTrue((run/'frames.mjpg').exists())
            self.assertFalse(any(call.args[:2] == ('sync_jetson.py', 'prune') for call in script.call_args_list))

    def test_dry_run_does_not_use_ssh_or_gui(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(runner, 'RESULTS', Path(folder)), patch.object(runner, 'run_script') as script, \
                 patch.object(runner.subprocess, 'run') as command, patch.object(runner.subprocess, 'Popen') as capture, \
                 patch.object(sys, 'argv', ['run_wall_study.py', '--wall', 'right', '--dry-run']):
                runner.main()
            script.assert_not_called()
            command.assert_not_called()
            capture.assert_not_called()

    def test_folder_must_be_reported_by_recorder(self):
        self.assertEqual(runner.saved_folder('noise\nSaved: /tmp/20261108T140000_123456Z\n'), '20261108T140000_123456Z')
        with self.assertRaises(ValueError):
            runner.saved_folder('capture failed')


if __name__ == '__main__':
    unittest.main()

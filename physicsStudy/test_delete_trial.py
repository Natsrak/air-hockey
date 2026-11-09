"""Exact-match destructive cleanup planning, tested only in temporary folders."""
import json
from pathlib import Path
import tempfile
import unittest
import sys
import subprocess
from unittest.mock import patch
import delete_trial
from delete_trial import cleanup_plan, remove_local


class CleanupTests(unittest.TestCase):
    def setup_tree(self, root):
        for folder, name in [('run1', 'trial7_right'), ('run2', 'trial70_right')]:
            run = root/'physicsStudy/runs/jetson'/folder
            run.mkdir(parents=True)
            (run/'trials.json').write_text(json.dumps({'name': name}))
            (run/'frames.mjpg').write_bytes(b'test')
        results = root/'physicsStudy/results'
        results.mkdir()
        for name in ['trial7_right', 'trial70_right']:
            for suffix in ['.png', '.csv']:
                (results/(name+suffix)).write_text('test')

    def test_exact_trial_is_removed_others_remain(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.setup_tree(root)
            run, outputs = cleanup_plan(root, 'trial7_right')
            self.assertEqual(run.name, 'run1')
            self.assertEqual(len(outputs), 2)
            remove_local(run, outputs)
            self.assertFalse(run.exists())
            self.assertTrue((root/'physicsStudy/runs/jetson/run2/frames.mjpg').exists())
            self.assertTrue((root/'physicsStudy/results/trial70_right.csv').exists())

    def test_unsafe_paths_and_mismatched_identity_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.setup_tree(root)
            for name, run_id in [('../trial7', None), ('trial7*', None), ('trial7_right', '../run1'), ('trial7_right', 'run2')]:
                with self.assertRaises(ValueError):
                    cleanup_plan(root, name, run_id)

    def test_failed_unreviewed_recording_lookup(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run = root/'physicsStudy/runs/jetson/failed_recording'
            run.mkdir(parents=True)
            (run/'metadata.json').write_text(json.dumps({'notes': 'trial8_top top trials', 'status': 'failed'}))
            self.assertEqual(cleanup_plan(root, 'trial8_top')[0], run)

    def test_dry_run_never_connects_or_deletes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.setup_tree(root)
            with patch.object(delete_trial, 'ROOT', root), patch.object(sys, 'argv', ['delete_trial.py', 'trial7_right', '--dry-run']), \
                 patch.object(delete_trial.subprocess, 'run') as remote:
                delete_trial.main()
            remote.assert_not_called()
            self.assertTrue((root/'physicsStudy/runs/jetson/run1').exists())

    def test_failed_ssh_keeps_mac_data(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.setup_tree(root)
            with patch.object(delete_trial, 'ROOT', root), patch.object(sys, 'argv', ['delete_trial.py', 'trial7_right', '--yes']), \
                 patch.object(delete_trial.subprocess, 'run', side_effect=subprocess.CalledProcessError(255, 'ssh')):
                with self.assertRaises(subprocess.CalledProcessError):
                    delete_trial.main()
            self.assertTrue((root/'physicsStudy/runs/jetson/run1/frames.mjpg').exists())
            self.assertTrue((root/'physicsStudy/results/trial7_right.png').exists())

    def test_duplicate_names_require_exact_recording(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.setup_tree(root)
            run = root/'physicsStudy/runs/jetson/run3'
            run.mkdir()
            (run/'trials.json').write_text(json.dumps({'name': 'trial7_right'}))
            with self.assertRaises(ValueError):
                cleanup_plan(root, 'trial7_right')


if __name__ == '__main__':
    unittest.main()

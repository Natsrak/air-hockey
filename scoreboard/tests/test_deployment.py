import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

from puckIntercept import deploy, jetson_runtime as runtime
from puckIntercept.test_deployment import uf2


class ScoreboardDeploymentTests(unittest.TestCase):
    def test_password_login_is_opt_in(self):
        args = types.SimpleNamespace(host='jetson@192.168.55.1', key=None, known_hosts=None)
        self.assertIn('BatchMode=yes', deploy.ssh_args(args))
        args.ssh_password = True
        self.assertIn('BatchMode=no', deploy.ssh_args(args))
        self.assertIn('ConnectTimeout=10', deploy.ssh_args(args))

    def test_flash_selects_scoreboard_image_and_verifier(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'firmware').mkdir()
            (root/'volume').mkdir()
            binary = root/'firmware/scoreboard.ino.uf2'
            binary.write_bytes(uf2())
            (root/'firmware/scoreboard.build.json').write_text(json.dumps({'uf2_sha256': runtime.sha(binary)}))
            with patch.object(runtime, 'ROOT', root), patch.object(runtime, 'bootsel_mount', return_value=root/'volume'), \
                 patch.object(runtime, 'select_port', return_value='/dev/fake'), \
                 patch.object(runtime, 'scoreboard_info', return_value={'firmware': 'scoreboard', 'opponent': 2, 'robot': 3}) as info, \
                 patch.object(runtime, 'configuration') as motor_config, \
                 patch.dict(sys.modules, {'serial': types.SimpleNamespace(SerialException=OSError)}):
                result = runtime.flash('auto', 'scoreboard')
                self.assertEqual(result['result'], 'flashed_and_score_verified')
                self.assertEqual((root/'volume/scoreboard.uf2').read_bytes(), uf2())
                self.assertEqual(json.loads((root/'flash_receipt.json').read_text())['firmware'], 'scoreboard')
                info.assert_called_once_with('/dev/fake')
                motor_config.assert_not_called()

    def test_score_verification_ignores_noise_without_writing_commands(self):
        connection = MagicMock()
        connection.read_until.side_effect = [b'noise\n', b'SCORE,1,4,6,181,757\n']
        serial = types.SimpleNamespace(Serial=MagicMock())
        serial.Serial.return_value.__enter__.return_value = connection
        with patch.dict(sys.modules, {'serial': serial}):
            result = runtime.scoreboard_info('/dev/fake')
        self.assertEqual((result['opponent'], result['robot']), (4, 6))
        connection.write.assert_not_called()

    def test_score_verification_timeout(self):
        connection = MagicMock()
        serial = types.SimpleNamespace(Serial=MagicMock())
        serial.Serial.return_value.__enter__.return_value = connection
        with patch.dict(sys.modules, {'serial': serial}), self.assertRaises(TimeoutError):
            runtime.scoreboard_info('/dev/fake', timeout=0)

    def test_build_does_not_require_gantry_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            tree = Path(folder)
            (tree/'scoreboard').mkdir()
            (tree/'scoreboard/scoreboard.ino').write_text('// score firmware')
            def compile_fake(command, **kwargs):
                output = Path(command[command.index('--output-dir')+1])
                output.mkdir()
                (output/'scoreboard.ino.uf2').write_bytes(uf2())
            with patch.object(deploy, 'TREE', tree), patch.object(deploy, 'write_manifest'), \
                 patch.object(deploy.subprocess, 'run', side_effect=compile_fake):
                deploy.build('arduino-cli', 'scoreboard')
            metadata = json.loads((tree/'firmware/scoreboard.build.json').read_text())
            self.assertEqual(metadata['source_sha256'], deploy_hashes(tree))
            self.assertNotIn('homing_config', metadata)


def deploy_hashes(tree):
    return {'scoreboard.ino': deploy.sha(tree/'scoreboard/scoreboard.ino')}

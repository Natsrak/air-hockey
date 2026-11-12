import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from puckIntercept import jetson_runtime as runtime


def uf2(family=0xe48bff56):
    return struct.pack('<8I', 0x0a324655, 0x9e5d5157, 0x2000, 0x10000000,
                       256, 0, 1, family)+bytes(476)+struct.pack('<I', 0x0ab16f30)


class DeploymentTests(unittest.TestCase):
    def test_binary_integrity_and_chip_family(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'image.uf2'
            path.write_bytes(uf2())
            meta = dict(uf2_sha256=runtime.sha(path))
            self.assertEqual(runtime.checked_binary(path, meta), uf2())
            path.write_bytes(uf2(123))
            with self.assertRaises(ValueError):
                runtime.checked_binary(path, dict(uf2_sha256=runtime.sha(path)))
            with self.assertRaises(ValueError):
                runtime.checked_binary(path, meta)

    def test_bootsel_flash_and_verification_no_motion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'firmware').mkdir()
            volume = root/'volume'
            volume.mkdir()
            binary = root/'firmware/gantry.ino.uf2'
            binary.write_bytes(uf2())
            meta = dict(uf2_sha256=runtime.sha(binary), homing_config='expected')
            (root/'firmware/build.json').write_text(json.dumps(meta))
            config = dict(homing_config='expected', homing_enabled=True, motor_pulldowns=True, limit_interrupt=True, limit_recovery='home_only', limit_safety_revision=2)
            with patch.object(runtime, 'ROOT', root), patch.object(runtime, 'bootsel_mount', return_value=volume), \
                 patch.object(runtime, 'select_port', return_value='/dev/fake'), \
                 patch.object(runtime, 'configuration', return_value=config), \
                 patch.dict(sys.modules, {'serial': types.SimpleNamespace(SerialException=OSError)}):
                result = runtime.flash('auto')
                self.assertEqual(result['result'], 'flashed_and_config_verified')
                self.assertEqual((volume/'gantry.uf2').read_bytes(), uf2())
                self.assertTrue((root/'flash_receipt.json').exists())

    def test_wrong_firmware_is_not_recorded_as_success(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'firmware').mkdir()
            binary = root/'firmware/gantry.ino.uf2'
            binary.write_bytes(uf2())
            (root/'firmware/build.json').write_text(json.dumps(dict(uf2_sha256=runtime.sha(binary), homing_config='expected')))
            volume = root/'volume'
            volume.mkdir()
            with patch.object(runtime, 'ROOT', root), patch.object(runtime, 'bootsel_mount', return_value=volume), \
                 patch.object(runtime, 'select_port', return_value='/dev/fake'), \
                 patch.object(runtime, 'configuration', return_value=dict(homing_config='old')), \
                 patch.dict(sys.modules, {'serial': types.SimpleNamespace(SerialException=OSError)}):
                with self.assertRaises(RuntimeError):
                    runtime.flash('auto')
                self.assertFalse((root/'flash_receipt.json').exists())

    def test_inventory_detects_changed_files(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(runtime, 'ROOT', Path(folder)):
            path = Path(folder)/'file.py'
            path.write_text('a')
            first = runtime.inventory()['files']['file.py']['sha256']
            path.write_text('b')
            self.assertNotEqual(first, runtime.inventory()['files']['file.py']['sha256'])

    def test_demo_flash_uses_help_instead_of_gantry_config(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'firmware').mkdir()
            (root/'volume').mkdir()
            binary = root/'firmware/corexy_pico.ino.uf2'
            binary.write_bytes(uf2())
            (root/'firmware/corexy_pico.build.json').write_text(json.dumps(dict(uf2_sha256=runtime.sha(binary))))
            with patch.object(runtime,'ROOT',root), patch.object(runtime,'bootsel_mount',return_value=root/'volume'), \
                 patch.object(runtime,'select_port',return_value='/dev/fake'), \
                 patch.object(runtime,'demo_info',return_value=dict(firmware='corexy_pico')) as info, \
                 patch.object(runtime,'configuration') as config, \
                 patch.dict(sys.modules, {'serial':types.SimpleNamespace(SerialException=OSError)}):
                report = runtime.flash('auto','corexy_pico')
                self.assertEqual(report['result'],'flashed_and_demo_help_verified')
                self.assertEqual(report['firmware'],'corexy_pico')
                info.assert_called_once()
                config.assert_not_called()


if __name__ == '__main__':
    unittest.main()

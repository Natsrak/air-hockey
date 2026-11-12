import copy
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from generate_switch_check import render


class SwitchCheckConfigTests(unittest.TestCase):
    def settings(self):
        return json.loads((Path(__file__).resolve().parents[1]/'homing_settings.json').read_text())

    def test_generated_test_map_matches_settings(self):
        settings=self.settings()
        text=render(settings)
        for s in settings['switches']:
            self.assertIn('{"%s", %d, true,'%(s['name'],s['gpio']),text)
        self.assertEqual(text.count('false, false, 0}'),6)

    def test_pin_edit_changes_test_map_and_digest(self):
        settings=self.settings()
        first=render(settings)
        settings['switches'][0]['gpio']=18
        second=render(settings)
        self.assertNotEqual(first,second)
        self.assertIn('{"top_left", 18,',second)

    def test_duplicate_or_motor_pin_rejected(self):
        for pin in [2,self.settings()['switches'][1]['gpio']]:
            settings=self.settings();settings['switches'][0]['gpio']=pin
            with self.assertRaises(ValueError):render(settings)


if __name__=='__main__':unittest.main()

import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('scoreboard_display', Path(__file__).parents[1] / 'scoreboard.py')
display = importlib.util.module_from_spec(spec)
spec.loader.exec_module(display)


class ProtocolTests(unittest.TestCase):
    def test_absolute_totals_and_adc(self):
        self.assertEqual(display.parse_score('SCORE,1,12,7,181,757\r\n'), (12, 7, 181, 757))

    def test_reject_invalid_packets(self):
        for packet in ('SCORE,2,0,0,0,0', 'SCORE,1,-1,0,0,0',
                       'SCORE,1,0,0,4096,0', 'SCORE,1,0,0,0', 'noise'):
            with self.subTest(packet=packet), self.assertRaises(ValueError):
                display.parse_score(packet)


if __name__ == '__main__':
    unittest.main()

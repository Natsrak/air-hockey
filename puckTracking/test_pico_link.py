import contextlib
import io
from pathlib import Path
import sys
import unittest
import shutil
import subprocess
import tempfile
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).parent/'nano'))
from pico_link import PicoLink, packet


class PicoTests(unittest.TestCase):
    def test_packet_coordinates_and_missing_detection(self):
        result = dict(status='tracking', detected=True, x_cm=-12.3456, y_cm=20)
        self.assertEqual(packet(7, result), b'PUCK,1,7,1,-12.346,20.000\n')
        result['detected'] = False
        self.assertEqual(packet(8, result), b'PUCK,1,8,0,0.000,0.000\n')
        result['detected'] = True
        result['x_cm'] = float('nan')
        with self.assertRaises(ValueError):
            packet(9, result)

    def test_write_ack_and_reconnect_without_stale_queue(self):
        class Connection:
            def __init__(self):
                self.data = []
                self.fail = False
                self.closed = False
                self.in_waiting = 6
            def write(self, data):
                if self.fail: raise OSError('unplugged')
                self.data.append(data)
                return len(data)
            def read(self, size): return b'ACK,0\n'
            def close(self): self.closed = True
        first, second = Connection(), Connection()
        factory = unittest.mock.Mock(side_effect=[first, second])
        link = PicoLink('/dev/fake', factory=factory)
        result = dict(status='tracking', detected=True, x_cm=1, y_cm=2)
        with patch('pico_link.time.monotonic', side_effect=[0, 1, 1.2, 3]), contextlib.redirect_stderr(io.StringIO()):
            self.assertTrue(link.send(result))
            self.assertEqual(link.last_ack, 0)
            first.fail = True
            self.assertFalse(link.send(result))
            self.assertTrue(first.closed)
            self.assertFalse(link.send(result))
            result['x_cm'] = 9
            self.assertTrue(link.send(result))
        self.assertEqual(second.data, [b'PUCK,1,1,1,9.000,2.000\n'])
        link.close()
        self.assertTrue(second.closed)

    @unittest.skipUnless(shutil.which('c++'), 'C++ compiler unavailable')
    def test_receiver_parser_and_timeout_with_host_arduino_stub(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'Arduino.h').write_text("""
#pragma once
#include <stddef.h>
#include <stdint.h>
#define LED_BUILTIN 25
#define OUTPUT 1
#define HIGH 1
#define LOW 0
struct StubSerial {
 void begin(int) {}
 int available() { return 0; }
 int read() { return -1; }
 template<class T> void print(T) {}
 template<class T> void println(T) {}
};
static StubSerial Serial;
static unsigned long fakeMs = 0;
inline unsigned long millis() { return fakeMs; }
inline void pinMode(int, int) {}
inline void digitalWrite(int, int) {}
""")
            receiver = Path(__file__).parent/'pico/puck_receiver/puck_receiver.ino'
            source = '#include "' + str(receiver.resolve()) + '"\n'
            source += """
#include <assert.h>
int main() {
 setup();
 fakeMs = 10;
 receivePacket("PUCK,1,0,1,-12.5,20.25");
 assert(puckDetected && puckXcm == -12.5f && puckYcm == 20.25f);
 receivePacket("PUCK,1,1,0,0,0");
 assert(!puckDetected);
 receivePacket("PUCK,1,2,1,3,4,garbage");
 assert(!puckDetected);
 receivePacket("PUCK,1,3,1,nan,4");
 assert(!puckDetected);
 receivePacket("PUCK,1,4,1,3,4");
 fakeMs = 511;
 loop();
 assert(!puckDetected);
}
"""
            (root/'test.cpp').write_text(source)
            subprocess.run(['c++', '-std=c++11', '-I', str(root), str(root/'test.cpp'),
                            '-o', str(root/'receiver_test')], check=True, capture_output=True)
            subprocess.run([str(root/'receiver_test')], check=True, capture_output=True)


if __name__ == '__main__':
    unittest.main()

"""Optional USB serial output. Protocol: PUCK,1,sequence,detected,x_cm,y_cm\n."""
import math
import sys
import time


def packet(sequence, result):
    detected = result.get('status') == 'tracking' and bool(result.get('detected'))
    x, y = result.get('x_cm'), result.get('y_cm')
    if detected and (x is None or y is None or not math.isfinite(x) or not math.isfinite(y)):
        raise ValueError('Detected puck requires finite centimeter coordinates')
    return ('PUCK,1,{},{},{},{}\n'.format(sequence, int(detected),
            '{:.3f}'.format(x) if detected else '0.000',
            '{:.3f}'.format(y) if detected else '0.000')).encode('ascii')


class PicoLink:
    def __init__(self, port, factory=None):
        if factory is None:
            try:
                import serial
            except ImportError:
                raise RuntimeError('USB output requires pySerial: on Nano install python3-serial')
            factory = serial.Serial
        self.factory = factory
        self.port = port
        self.connection = None
        self.next_retry = 0
        self.sequence = 0
        self.last_ack = None
        self.buffer = b''

    def close(self):
        if self.connection is not None:
            try:
                self.connection.close()
            except OSError:
                pass
        self.connection = None
        self.buffer = b''

    def send(self, result):
        now = time.monotonic()
        if self.connection is None and now < self.next_retry:
            return False
        try:
            if self.connection is None:
                self.connection = self.factory(self.port, 115200, timeout=0, write_timeout=.02)
                print('Pico USB connected: '+self.port, file=sys.stderr)
            payload = packet(self.sequence, result)
            if self.connection.write(payload) != len(payload):
                raise OSError('Partial USB write')
            self.sequence = (self.sequence+1) % 4294967296
            # Acknowledgments are optional; do not block camera capture waiting.
            self.buffer += self.connection.read(min(self.connection.in_waiting, 512))
            while b'\n' in self.buffer:
                line, self.buffer = self.buffer.split(b'\n', 1)
                if line.startswith(b'ACK,'):
                    try:
                        self.last_ack = int(line[4:].strip())
                    except ValueError:
                        pass
            self.buffer = self.buffer[-512:]
            return True
        except (OSError, ValueError) as error:
            print('Pico USB unavailable: '+str(error), file=sys.stderr)
            self.close()
            self.next_retry = now+1
            return False

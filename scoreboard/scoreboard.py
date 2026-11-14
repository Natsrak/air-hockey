#!/usr/bin/env python3
"""Standalone Pico USB scoreboard display. Compatible with Jetson Python 3.6+."""
import argparse
import time


def parse_score(line):
    fields = line.strip().split(',')
    if len(fields) != 6 or fields[:2] != ['SCORE', '1']:
        raise ValueError('Invalid scoreboard message')
    opponent, robot, opponent_adc, robot_adc = map(int, fields[2:])
    if min(opponent, robot) < 0 or not all(0 <= v <= 4095 for v in (opponent_adc, robot_adc)):
        raise ValueError('Score or ADC value out of range')
    return opponent, robot, opponent_adc, robot_adc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='auto', help='Pico USB serial device (default: auto)')
    parser.add_argument('--voltages', action='store_true', help='Print sensor voltages every second')
    parser.add_argument('--reset', action='store_true', help='Reset Pico totals once on initial connection')
    args = parser.parse_args()
    try:
        import serial
    except ImportError:
        parser.error('Install pyserial: python3 -m pip install -r scoreboard/requirements.txt')
    reset_pending = args.reset
    try:
        while True:
            try:
                device = args.port
                if device == 'auto':
                    from serial.tools import list_ports
                    devices = [p.device for p in list_ports.comports() if p.vid == 0x2e8a]
                    if len(devices) != 1:
                        raise serial.SerialException('Expected one Raspberry Pi USB serial board; found {}. Use --port to select one'.format(devices))
                    device = devices[0]
                with serial.Serial(device, 115200, timeout=1, write_timeout=1) as port:
                    print('Connected. Waiting for Pico score...', flush=True)
                    previous = None
                    last_packet = time.monotonic()
                    while True:
                        raw = port.read_until(b'\n', 256)
                        if not raw.endswith(b'\n'):
                            if time.monotonic() - last_packet > 5:
                                raise serial.SerialException('No valid score received for 5 seconds')
                            continue
                        try:
                            values = parse_score(raw.decode('ascii'))
                        except (ValueError, UnicodeDecodeError):
                            if time.monotonic() - last_packet > 5:
                                raise serial.SerialException('No valid score received for 5 seconds')
                            continue
                        last_packet = time.monotonic()
                        if reset_pending:
                            # Wait for firmware readiness before issuing the reset.
                            port.write(b'r\n')
                            reset_pending = False
                            continue
                        opponent, robot, opponent_adc, robot_adc = values
                        if previous != (opponent, robot) or args.voltages:
                            output = 'Opponent: {} | Robot: {}'.format(opponent, robot)
                            if args.voltages:
                                output += ' | GP26: {:.3f} V | GP27: {:.3f} V'.format(
                                    opponent_adc * 3.3 / 4095, robot_adc * 3.3 / 4095)
                            print(output, flush=True)
                        previous = opponent, robot
            except (serial.SerialException, OSError) as error:
                print('Pico unavailable: {}. Retrying in 1 second...'.format(error), flush=True)
                time.sleep(1)
    except KeyboardInterrupt:
        print('\nScoreboard stopped.')


if __name__ == '__main__':
    main()

"""Test a TJC/Nextion-style serial touchscreen from a terminal."""

import argparse
import sys
import time

import serial
from serial.tools import list_ports

END = b"\xff\xff\xff"
TOUCH_LENGTHS = {0x65: 4, 0x67: 6, 0x68: 6}


def touch_messages(connection):
    buffer = bytearray()
    while True:
        buffer.extend(connection.read(64))
        while buffer:
            length = TOUCH_LENGTHS.get(buffer[0])
            if length is not None:
                if len(buffer) < length + len(END):
                    break
                if buffer[length:length + len(END)] != END:
                    length = None
            if length is None:
                length = buffer.find(END)
                if length < 0:
                    break
            message = bytes(buffer[:length])
            del buffer[:length + len(END)]
            if message:
                yield message
        if len(buffer) > 4096:
            del buffer[:-2]


def describe(message):
    if message[0] in (0x67, 0x68) and len(message) == 6:
        x = int.from_bytes(message[1:3], "big")
        y = int.from_bytes(message[3:5], "big")
        action = "press" if message[5] else "release"
        return f"touch {action} at x={x} y={y}"
    if message[0] == 0x65 and len(message) == 4:
        action = "press" if message[3] else "release"
        return f"button: page {message[1]} id {message[2]} {action}"
    return f"other: {message.hex(' ')}"


def send(connection, command):
    connection.write(command.encode("ascii") + END)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", nargs="?", help="serial device, e.g. /dev/cu.usbserial-1234")
    parser.add_argument("baud", nargs="?", type=int, default=115200)
    parser.add_argument("--list-ports", action="store_true", help="show detected serial devices")
    parser.add_argument("--blink", action="store_true", help="flash the backlight before listening")
    args = parser.parse_args()

    if args.list_ports:
        ports = sorted(list_ports.comports())
        for port in ports:
            print(f"{port.device}  {port.description}  [{port.hwid}]")
        if not ports:
            print("No serial ports detected.")
        return 0
    if not args.port:
        parser.error("specify a port or use --list-ports to find one")
    if args.baud <= 0:
        parser.error("baud must be positive")

    try:
        with serial.Serial(args.port, args.baud, timeout=0.1, write_timeout=1) as connection:
            print(f"Opened {args.port} at {args.baud} baud", flush=True)
            if args.blink:
                print("Flashing the backlight", flush=True)
                for brightness in (10, 100, 10, 100):
                    send(connection, f"dim={brightness}")
                    time.sleep(0.7)

            send(connection, "sendxy=1")
            try:
                print("Tap the screen (Ctrl+C to quit)", flush=True)
                for message in touch_messages(connection):
                    print(describe(message), flush=True)
            except KeyboardInterrupt:
                send(connection, "sendxy=0")
                raise
    except KeyboardInterrupt:
        print("\nDone")
    except (OSError, ValueError) as error:
        print(f"Serial error on {args.port}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Test a TJC/Nextion-style serial touchscreen from a terminal."""

import argparse
import sys
import time

END = b"\xff\xff\xff"
TOUCH_LENGTHS = {0x65: 4, 0x67: 6, 0x68: 6}
BUTTONS = (
    (31, ("010", "110", "010", "010", "111")),
    (1024, ("111", "001", "111", "100", "111")),
    (53248, ("111", "001", "111", "001", "111")),
    (32784, ("101", "101", "111", "001", "001")),
)


def touch_messages(connection, report_idle=False):
    buffer = bytearray()
    while True:
        chunk = connection.read(64)
        if not chunk and report_idle:
            yield None
        buffer.extend(chunk)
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
        if report_idle:
            yield None


def describe(message):
    if message[0] in (0x67, 0x68) and len(message) == 6:
        x = int.from_bytes(message[1:3], "big")
        y = int.from_bytes(message[3:5], "big")
        action = "press" if message[5] else "release"
        return f"touch {action} at x={x} y={y}"
    if message[0] == 0x65 and len(message) == 4:
        action = "press" if message[3] else "release"
        return f"button: page {message[1]} id {message[2]} {action}"
    hex_bytes = " ".join(f"{byte:02x}" for byte in message)
    return f"other: {hex_bytes}"


def send(connection, command):
    connection.write(command.encode("ascii") + END)


def quadrants(width, height):
    middle_x, middle_y = width // 2, height // 2
    return (
        (0, 0, middle_x, middle_y),
        (middle_x, 0, width - middle_x, middle_y),
        (0, middle_y, middle_x, height - middle_y),
        (middle_x, middle_y, width - middle_x, height - middle_y),
    )


def draw_buttons(connection, regions):
    # Hide the firmware page's components before painting over its background.
    send(connection, "vis 255,0")
    send(connection, "cls 0")
    for (x, y, width, height), (color, digit) in zip(regions, BUTTONS):
        send(connection, f"fill {x},{y},{width},{height},{color}")
        # Draw the label with rectangles so it works without a panel font.
        scale = min(width // 5, height // 7)
        left = x + (width - 3 * scale) // 2
        top = y + (height - 5 * scale) // 2
        for row, pixels in enumerate(digit):
            for column, pixel in enumerate(pixels):
                if pixel == "1":
                    send(connection, f"fill {left + column * scale},{top + row * scale},{scale},{scale},65535")


def describe_button(message, regions):
    if message[0] != 0x67 or len(message) != 6 or message[5] != 1:
        return
    x = int.from_bytes(message[1:3], "big")
    y = int.from_bytes(message[3:5], "big")
    for number, (left, top, width, height) in enumerate(regions, 1):
        if left <= x < left + width and top <= y < top + height:
            return f"Button {number} pressed (x={x}, y={y})"
    return f"Press outside the configured screen (x={x}, y={y})"


def main():
    import serial
    from serial.tools import list_ports

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", nargs="?", help="serial device, e.g. /dev/cu.usbserial-1234")
    parser.add_argument("baud", nargs="?", type=int, default=115200)
    parser.add_argument("--list-ports", action="store_true", help="show detected serial devices")
    parser.add_argument("--blink", action="store_true", help="flash the backlight before listening")
    parser.add_argument("--buttons", action="store_true", help="draw four buttons and report presses")
    parser.add_argument("--width", type=int, default=272, help="button screen width (default: 272)")
    parser.add_argument("--height", type=int, default=480, help="button screen height (default: 480)")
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
    if args.buttons and (args.width < 10 or args.height < 14):
        parser.error("button mode requires a width of at least 10 and a height of at least 14")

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
                if args.buttons:
                    regions = quadrants(args.width, args.height)
                    draw_buttons(connection, regions)
                    print(f"Sent four-button layout ({args.width}x{args.height})", flush=True)
                print("Tap the screen (Ctrl+C to quit)", flush=True)
                for message in touch_messages(connection):
                    if args.buttons and message[0] in (0x65, 0x67, 0x68):
                        result = describe_button(message, regions)
                    else:
                        result = describe(message)
                    if result:
                        print(result, flush=True)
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

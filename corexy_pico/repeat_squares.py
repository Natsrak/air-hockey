"""Repeat the CoreXY text demo's square command and log serial failures."""

import argparse
from datetime import datetime
import json
import math
import sys
import time

import serial
from serial.tools import list_ports


def log(message):
    print(f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}",
          flush=True)


def wait_for_legs(pico, timeout):
    leg_ids = []
    finished = {}
    deadline = time.monotonic() + timeout
    while True:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Square did not finish ({len(leg_ids)}/4 legs accepted)")
        raw = pico.readline()
        if not raw:
            continue
        line = raw.decode(errors="replace").strip()
        if line.startswith("CoreXY text demo:"):
            raise RuntimeError("Pico startup banner received during the test")
        if not line.startswith("{"):
            continue
        try:
            reply = json.loads(line)
        except json.JSONDecodeError:
            log(f"Invalid serial response: {line}")
            continue
        status = reply.get("status")
        if reply.get("type") == "safety" or status in {"ERROR", "ABORTED"}:
            raise RuntimeError(f"Firmware reported {line}")
        move_id = reply.get("id", -1)
        if status == "ACCEPTED" and move_id >= 100000 and "t_ms" in reply:
            if leg_ids and (len(leg_ids) == 4 or move_id != leg_ids[-1] + 1
                            or leg_ids[-1] not in finished):
                raise RuntimeError(f"Unexpected square leg: {line}")
            leg_ids.append(move_id)
        elif status in {"DONE", "PREEMPTED"} and move_id in leg_ids:
            if move_id != leg_ids[-1] or move_id in finished:
                raise RuntimeError(f"Unexpected square leg result: {line}")
            finished[move_id] = status
            if len(leg_ids) == 4:
                if status != "DONE":
                    raise RuntimeError(f"Final square leg was preempted: {line}")
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", help="Pico serial port, e.g. /dev/cu.usbmodem112201")
    parser.add_argument("--mm", type=float, default=20, help="square side in mm (default 20)")
    parser.add_argument("--timeout", type=float, default=15,
                        help="seconds to wait for all four legs (default 15)")
    args = parser.parse_args()
    if not math.isfinite(args.mm) or args.mm <= 0:
        parser.error("--mm must be finite and positive")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")

    try:
        with serial.Serial(args.port, 115200, timeout=0.25, write_timeout=1) as pico:
            pico.reset_input_buffer()
            log(f"Connected to {args.port}. Press Ctrl+C to stop.")
            count = 0
            try:
                while True:
                    pico.write(f"sq {args.mm:g}\n".encode("ascii"))
                    wait_for_legs(pico, args.timeout)
                    count += 1
                    log(f"Square {count} complete")
            except (KeyboardInterrupt, TimeoutError):
                try:
                    pico.write(b"s\n")
                except (serial.SerialException, OSError):
                    log("Could not send STOP over serial")
                raise
    except KeyboardInterrupt:
        log("Test ended by operator")
    except (serial.SerialException, OSError) as exc:
        if isinstance(exc, TimeoutError):
            present = any(port.device == args.port for port in list_ports.comports())
            connection = "USB port still listed" if present else "USB port disappeared"
            log(f"Square timed out. {connection}. {exc}")
        else:
            log(f"Serial connection failed on {args.port}: {exc}")
        return 1
    except RuntimeError as exc:
        log(f"Test stopped. {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

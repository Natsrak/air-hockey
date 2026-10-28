#!/usr/bin/env python3
"""Compile + upload an Arduino sketch with arduino-cli. Works on Windows and macOS.

Usage (from the repo root):
  python upload.py gantry --setup        # first time only: install core + libraries
  python upload.py gantry                # compile + upload to the Pico, auto-detect the port
  python upload.py gantry -m             # ...then open the serial monitor (Ctrl+C to quit)
  python upload.py gantry -p COM5        # choose the port yourself
  python upload.py gantry_uno_test --fqbn arduino:avr:uno   # the Uno bench test
  python upload.py --monitor-only        # just open the serial monitor

A blank Pico (or one that crashed) has no serial port: hold BOOTSEL while
plugging it in and it shows up as a UF2 drive, which this also finds.

The monitor needs pyserial:  pip install pyserial
"""
import argparse
import json
import shutil
import subprocess
import sys
import threading

DEFAULT_FQBN = "rp2040:rp2040:rpipico"   # Pico (Earle Philhower core). Uno: arduino:avr:uno
BAUD = 115200

# Per core, installed by --setup: (board manager URL or None, libraries)
CORES = {
    "rp2040:rp2040": ("https://github.com/earlephilhower/arduino-pico/releases/"
                      "download/global/package_rp2040_index.json", ["ArduinoJson"]),
    "arduino:avr": (None, ["AccelStepper"]),
}


def run(cmd, capture=False):
    print("> " + " ".join(cmd))
    r = subprocess.run(cmd, capture_output=capture, text=True)
    if r.returncode != 0:
        if capture:
            print(r.stdout, r.stderr)
        sys.exit(r.returncode)
    return r.stdout


def find_port(fqbn):
    out = run(["arduino-cli", "board", "list", "--format", "json"], capture=True)
    data = json.loads(out or "[]")
    # arduino-cli 1.x wraps the list in {"detected_ports": [...]}; 0.x returns a list
    ports = data.get("detected_ports", []) if isinstance(data, dict) else data
    serial = [p for p in ports if p.get("port", {}).get("protocol") == "serial"]
    # A Pico in BOOTSEL mode is listed as a "uf2" port (address UF2_Board)
    uf2 = [p for p in ports if p.get("port", {}).get("protocol") == "uf2"]

    # 1) A port where arduino-cli recognised the board
    for p in serial + uf2:
        if any(b.get("fqbn") == fqbn for b in (p.get("matching_boards") or [])):
            return p["port"]["address"]
    if fqbn.startswith("rp2040:") and len(uf2) == 1:
        return uf2[0]["port"]["address"]

    # 2) Clone boards (CH340 chip) aren't recognised: take any USB serial port.
    #    USB ports report a vendor ID; built-in COM1 / Bluetooth ports don't.
    usb = [p["port"]["address"] for p in serial
           if (p["port"].get("properties") or {}).get("vid")]
    if len(usb) == 1:
        return usb[0]
    if not usb:
        sys.exit("No board found. Plug it in (close any serial monitor), or pass -p PORT. "
                 "A blank Pico: hold BOOTSEL while plugging it in.")
    sys.exit(f"Several USB serial ports found: {usb}. Pick one with -p.")


def monitor(port):
    """Line-based serial terminal: type a command, press Enter, the whole line is sent."""
    try:
        import serial  # pyserial
    except ImportError:
        sys.exit("Monitor needs pyserial:  pip install pyserial")

    ser = serial.Serial(port, BAUD, timeout=0.1)   # opening the port resets the Uno
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            try:
                data = ser.read(256)
            except serial.SerialException:
                break
            if data:
                sys.stdout.write(data.decode(errors="replace"))
                sys.stdout.flush()

    threading.Thread(target=reader, daemon=True).start()
    print(f"--- {port} @ {BAUD} baud. Type a command + Enter. "
          f"Ctrl+C to quit. ---")
    try:
        for line in sys.stdin:
            ser.write((line.rstrip("\r\n") + "\n").encode())
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        ser.close()
        print("\n--- monitor closed ---")


def main():
    ap = argparse.ArgumentParser(description="Compile and upload an Arduino sketch.")
    ap.add_argument("sketch", nargs="?", help="sketch folder (folder name must match the .ino name)")
    ap.add_argument("--monitor-only", action="store_true", help="skip compile/upload, just open the monitor")
    ap.add_argument("-p", "--port", help="serial port, e.g. COM5 or /dev/cu.usbmodem1101")
    ap.add_argument("--fqbn", default=DEFAULT_FQBN, help=f"board ID (default {DEFAULT_FQBN})")
    ap.add_argument("-m", "--monitor", action="store_true", help="open serial monitor after upload")
    ap.add_argument("--setup", action="store_true", help="install board core and libraries first")
    args = ap.parse_args()

    if args.monitor_only:
        if not args.port and not shutil.which("arduino-cli"):
            sys.exit("Pass the port with -p (arduino-cli isn't installed to auto-detect it).")
        monitor(args.port or find_port(args.fqbn))
        return
    if not args.sketch:
        ap.error("give a sketch folder, or use --monitor-only")

    if not shutil.which("arduino-cli"):
        sys.exit("arduino-cli not found.\n"
                 "  macOS:   brew install arduino-cli\n"
                 "  Windows: winget install ArduinoSA.CLI   (then open a new terminal)")

    if args.setup:
        core = args.fqbn.rsplit(":", 1)[0]          # rp2040:rp2040:rpipico -> rp2040:rp2040
        url, libraries = CORES.get(core, (None, []))
        extra = ["--additional-urls", url] if url else []
        run(["arduino-cli", "core", "update-index"] + extra)
        run(["arduino-cli", "core", "install", core] + extra)
        for lib in libraries:
            run(["arduino-cli", "lib", "install", lib])

    run(["arduino-cli", "compile", "--fqbn", args.fqbn, args.sketch])

    port = args.port or find_port(args.fqbn)
    print(f"Uploading to {port}")
    run(["arduino-cli", "upload", "-p", port, "--fqbn", args.fqbn, args.sketch])

    if args.monitor:
        monitor(port)   # Ctrl+C to exit; must be closed before the next upload


if __name__ == "__main__":
    main()

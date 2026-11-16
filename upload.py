#!/usr/bin/env python3
"""Compile + upload an Arduino sketch with arduino-cli. Works on Windows and macOS.

Usage (from the repo root):

  Pico W (default board, rp2040:rp2040:rpipicow):
    python upload.py corexy_pico --setup   # first time only: adds the arduino-pico board
                                           # manager URL, installs rp2040:rp2040,
                                           # ArduinoJson
    python upload.py corexy_pico -m        # compile + upload, then open the serial monitor
    python upload.py pin_test -m           # 74AHCT125 check
    python upload.py gantry -p COM5        # choose the port yourself

  Uno (arduino:avr:uno, picked automatically for gantry_uno_test):
    python upload.py gantry_uno_test --setup   # first time: AVR core + AccelStepper
    python upload.py gantry_uno_test -m

The board comes from SKETCH_FQBN (e.g. corexy_pico shares gantry's normal dual-core runtime), else DEFAULT_FQBN; --fqbn overrides both.

  python upload.py --monitor-only        # just open the serial monitor (Ctrl+C to quit)

A blank Pico (or one that crashed) has no serial port: hold BOOTSEL while
plugging it in and it shows up as a UF2 drive, which this also finds.

The monitor needs pyserial:  pip install pyserial
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import tempfile
from pathlib import Path

DEFAULT_FQBN = "rp2040:rp2040:rpipicow"  # Pico W (Earle Philhower core). Uno: arduino:avr:uno
BAUD = 115200

# Sketches that need a board other than DEFAULT_FQBN. --fqbn overrides.
SKETCH_FQBN = {
    # The text demo shares gantry's normal dual-core IRQ step engine.
    "corexy_pico": "rp2040:rp2040:rpipicow",
    "gantry_uno_test": "arduino:avr:uno",
}

# Per core, installed by --setup: (board manager URL or None, libraries)
CORES = {
    "rp2040:rp2040": ("https://github.com/earlephilhower/arduino-pico/releases/"
                      "download/global/package_rp2040_index.json",
                      ["ArduinoJson"]),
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
    board = ":".join(fqbn.split(":")[:3])   # drop menu options like :os=freertos
    out = run(["arduino-cli", "board", "list", "--format", "json"], capture=True)
    data = json.loads(out or "[]")
    # arduino-cli 1.x wraps the list in {"detected_ports": [...]}; 0.x returns a list
    ports = data.get("detected_ports", []) if isinstance(data, dict) else data
    serial = [p for p in ports if p.get("port", {}).get("protocol") == "serial"]
    # A Pico in BOOTSEL mode is listed as a "uf2" port (address UF2_Board)
    uf2 = [p for p in ports if p.get("port", {}).get("protocol") == "uf2"]

    # 1) A port where arduino-cli recognised the board
    for p in serial + uf2:
        if any(b.get("fqbn") == board for b in (p.get("matching_boards") or [])):
            return p["port"]["address"]
    if fqbn.startswith("rp2040:") and len(uf2) == 1:
        return uf2[0]["port"]["address"]

    # 2) Clone boards (CH340 chip) aren't recognised: take any USB serial port.
    #    USB ports report a vendor ID; built-in COM1 / Bluetooth ports don't.
    usb = [p["port"]["address"] for p in serial
           if (p["port"].get("properties") or {}).get("vid")]
    if len(usb) == 1:
        return usb[0]
    if not usb and fqbn.startswith("rp2040:"):
        # arduino-cli doesn't always list a BOOTSEL Pico, but arduino-pico's
        # uploader scans for the RPI-RP2 drive itself when given this name
        print("No Pico serial port; trying a BOOTSEL (RPI-RP2) drive")
        return "UF2_Board"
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
    ap.add_argument("--fqbn", help=f"board ID (default: per-sketch, else {DEFAULT_FQBN})")
    ap.add_argument("-m", "--monitor", action="store_true", help="open serial monitor after upload")
    ap.add_argument("--setup", action="store_true", help="install board core and libraries first")
    args = ap.parse_args()
    if not args.fqbn:
        name = os.path.basename(os.path.normpath(args.sketch)) if args.sketch else ""
        args.fqbn = SKETCH_FQBN.get(name, DEFAULT_FQBN)
    if args.sketch and Path(args.sketch).name in ('gantry','corexy_pico') and 'os=freertos' in args.fqbn:
        ap.error('The shared core-1 IRQ motion engine requires the normal Pico runtime, not FreeRTOS')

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
        core = ":".join(args.fqbn.split(":")[:2])   # rp2040:rp2040:rpipicow:os=... -> rp2040:rp2040
        url, libraries = CORES.get(core, (None, []))
        extra = ["--additional-urls", url] if url else []
        run(["arduino-cli", "core", "update-index"] + extra)
        run(["arduino-cli", "core", "install", core] + extra)
        for lib in libraries:
            run(["arduino-cli", "lib", "install", lib])

    with tempfile.TemporaryDirectory(prefix='pico-sketch-') as staged:
        sketch=args.sketch
        if Path(sketch).name in ('gantry','corexy_pico','limit_switch_check'):
            root=Path(__file__).resolve().parent
            run([sys.executable,str(root/'gantry/generate_homing_config.py')])
            run([sys.executable,str(root/'gantry/generate_switch_check.py')])
        if Path(sketch).name=='corexy_pico':
            from gantry.prepare_demo import prepare
            sketch=str(Path(staged)/'corexy_pico')
            prepare(sketch)
        if Path(sketch).name=='limit_switch_raw':
            root=Path(__file__).resolve().parent
            source=Path(sketch).resolve()
            sketch=str(Path(staged)/'limit_switch_raw')
            shutil.copytree(source,sketch)
            run([sys.executable,str(root/'gantry/generate_switch_check.py'),
                 '--output',str(Path(sketch)/'switch_inputs_generated.h')])
        run(["arduino-cli", "compile", "--fqbn", args.fqbn,
             '--build-property','runtime.tools.pqt-python3.path='+str(Path(sys.executable).resolve().parent),sketch])
        port = args.port or find_port(args.fqbn)
        print(f"Uploading to {port}")
        run(["arduino-cli", "upload", "-p", port, "--fqbn", args.fqbn, sketch])

    if args.monitor:
        monitor(port)   # Ctrl+C to exit; must be closed before the next upload


if __name__ == "__main__":
    main()

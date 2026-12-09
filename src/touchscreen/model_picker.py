"""Select a policy on a TJC touchscreen and launch refactor/run_continuous.sh."""

import argparse
import json
import os
from pathlib import Path
from queue import Empty, Queue
import signal
import subprocess
import sys
import textwrap
from threading import Thread

import serial

from touch_test import send, touch_messages


class Screen:
    """Draws the picker's 272x480 pages on the TJC panel with serial drawing commands."""
    WIDTH = 272
    HEIGHT = 480
    ROWS = 5
    ACTION_TOP = 398

    def __init__(self, connection, font):
        """Keep the panel's serial connection and font ID."""
        self.connection = connection
        self.font = font

    def clear(self):
        """Clear the panel to black."""
        send(self.connection, "cls 0")

    def box(self, y, height, label, color=4226, x=0, width=272):
        """Fill a colored box and center a word-wrapped, panel-safe label in it."""
        send(self.connection, f"fill {x},{y},{width},{height},{color}")
        # Keep filenames and diagnostics inside the quoted serial text parameter.
        label = label.encode("ascii", "replace").decode("ascii")
        label = "".join(c if 32 <= ord(c) < 127 and c not in '"\\' else " " for c in label)
        lines = textwrap.wrap(label, width=width // 13, max_lines=height // 20,
                              placeholder="...")
        for index, line in enumerate(lines):  # 20 px rows, vertically centered
            top = y + (height - len(lines) * 20) // 2 + index * 20
            send(self.connection,
                 f'xstr {x},{top},{width},20,{self.font},65535,{color},1,1,1,"{line}"')

    def menu(self, models, page, selected):
        """Draw one page of model buttons with paging and a Launch button."""
        self.clear()
        pages = max(1, (len(models) + self.ROWS - 1) // self.ROWS)
        self.box(0, 42, f"Select model {page + 1}/{pages}")
        for row, model in enumerate(models[page * self.ROWS:(page + 1) * self.ROWS]):  # highlight the selection
            self.box(46 + row * 69, 65, model.name, 1358 if model == selected else 4226)
        if not models:  # empty models folder
            self.box(94, 65, "No .npz models found")
        if page > 0:  # Prev only past the first page
            self.box(397, 37, "Prev", x=0, width=135)
        if page + 1 < pages:  # Next only before the last page
            self.box(397, 37, "Next", x=137, width=135)
        self.box(438, 42, "Launch", 1024 if selected else 4226)

    def status(self, title, detail, action):
        """Draw a status page with an optional action button at the bottom."""
        self.clear()
        self.box(42, 60, title)
        self.box(126, 218, detail)
        if action:  # e.g. Cancel or Tap to acknowledge
            self.box(self.ACTION_TOP, self.HEIGHT - self.ACTION_TOP, action, 1358)


def output_lines(process, messages):
    """Thread: echo the runner's output and queue each line; None marks end of output."""
    color = sys.stdout.isatty() and os.environ.get("TERM") != "dumb" and "NO_COLOR" not in os.environ
    try:
        with process.stdout:
            for line in process.stdout:  # until the runner closes stdout
                if color and line.startswith('{"event": "pico_reconnect_uptime",'):  # highlight Pico reconnects
                    print(f"\033[1;33mPICO UPTIME AFTER RECONNECT  {line.rstrip()}\033[0m", flush=True)
                else:
                    print(line, end="", flush=True)
                messages.put(line.rstrip())
    finally:
        messages.put(None)


def launch(launcher, model, demo):
    """Start run_continuous.sh with MODEL set (or a fake limit-switch fault in demo mode)."""
    env = dict(os.environ, MODEL=str(model), PYTHONUNBUFFERED="1")
    if demo:  # no hardware: print a limit-switch fault and exit 1
        command = [sys.executable, "-u", "-c",
                   'import time; time.sleep(1); '
                   'print(\'PICO SAFETY {"event":"limit_recovery_started","switch_mask":131072}\'); '
                   'print(\'{"event":"session_failed","reason":"Limit switch interrupted motion"}\'); '
                   'raise SystemExit(1)']
        cwd = None
    else:
        command = ["bash", str(launcher)]
        cwd = str(launcher.parent)
    print(f"Launching {model.name}", flush=True)
    return subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                            start_new_session=True)


def switch_names(launcher):
    """Map each installed limit switch's GPIO bit to its name, from homing_settings.json."""
    settings = launcher.parent / "refactor-movement/gantry/homing_settings.json"
    try:
        with settings.open() as config:
            return {1 << switch["gpio"]: switch["name"].replace("_", " ")
                    for switch in json.load(config)["switches"] if switch["installed"]}
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Cannot read switch names: {error}", file=sys.stderr)
        return {}


class RunnerStatus:
    """Tracks the runner's failure reason, tripped limit switches and pause state from its output."""
    def __init__(self, switches):
        """Start with no fault; switches maps GPIO bits to switch names."""
        self.switches = switches
        self.mask = 0
        self.reason = ""
        self.last_line = ""
        self.paused = False
        self.eof = False

    def consume(self, line):
        """Update the status from one runner output line (None at end of output)."""
        if line is None:  # runner output ended
            self.eof = True
            return
        if line:  # remember the last non-empty line as a fallback reason
            self.last_line = line
        if line.startswith("Interception failed:"):  # plain-text failure message
            self.reason = line.partition(":")[2].strip()
        try:
            event = json.loads(line[len("PICO SAFETY "):] if line.startswith("PICO SAFETY ") else line)
        except ValueError:
            return
        if not isinstance(event, dict):  # JSON but not an event
            return
        kind = event.get("event")
        # Track tripped switches, their clearing, and failures or pauses.
        if kind in ("limit_recovery_settling", "limit_recovery_started"):
            mask = event.get("switch_mask")
            if isinstance(mask, int):  # ignore a malformed mask
                self.mask = mask
        elif kind == "ready_for_next_trial":
            self.mask = 0
        elif kind in ("session_failed", "motion_paused"):
            self.reason = str(event.get("reason", ""))
            self.paused = kind == "motion_paused"

    def detail(self, code=None):
        """Text for the error page: tripped switches, then the best available reason."""
        reason = self.reason or self.last_line or f"Exit status {code}"
        names = [name for bit, name in self.switches.items() if self.mask & bit]
        if names:  # name the switches that tripped
            return "Limit switch: " + ", ".join(names) + ". " + reason
        return reason


def load_models(directory):
    """The .npz policies in directory, sorted by name, descending."""
    try:
        return sorted((p for p in directory.iterdir() if p.suffix == ".npz" and p.is_file()),
                      key=lambda p: (p.stem.replace("_", " ").casefold(), p.name), reverse=True)
    except OSError as error:
        print(f"Cannot list models: {error}", file=sys.stderr)
        return []


def run_picker(connection, args):
    """Touch loop: pick a model, launch the runner, show its status, and stop it on Cancel."""
    screen = Screen(connection, args.font)
    switches = switch_names(args.launcher)
    models = load_models(args.models)
    page, selected = 0, None
    process = status = messages = None
    state = "menu"

    send(connection, "vis 255,0")
    send(connection, "sendxy=1")
    try:
        screen.menu(models, page, selected)
        # One iteration per touch frame, or per idle tick while waiting.
        for frame in touch_messages(connection, report_idle=True):
            # While a run is active, follow its output and react to exit or pause.
            if process is not None:
                while True:  # drain queued runner output
                    try:
                        status.consume(messages.get_nowait())
                    except Empty:
                        break
                code = process.poll()
                if status.eof and code is not None:  # runner exited
                    process = None
                    # Clean exit or requested stop returns to the menu; else show the failure.
                    if state == "stopping" or code == 0:
                        state = "menu"
                        models = load_models(args.models)
                        page, selected = 0, None
                        screen.menu(models, page, selected)
                    elif state != "error":
                        state = "error"
                        screen.status("Run failed", status.detail(code), "Tap to acknowledge")
                    continue
                if status.paused and state == "running":  # gantry paused after a limit trip
                    state = "error"
                    screen.status("Motion paused", status.detail(), "Tap to acknowledge")
                    continue

            # Only TJC touch-press frames (0x67 ... 1) count.
            if frame is None or len(frame) != 6 or frame[0] != 0x67 or frame[5] != 1:
                continue
            x = int.from_bytes(frame[1:3], "big")
            y = int.from_bytes(frame[3:5], "big")
            if x >= screen.WIDTH or y >= screen.HEIGHT:  # off-screen coordinates
                continue
            if state == "error" and process is None:  # acknowledged: back to a fresh menu
                state = "menu"
                models = load_models(args.models)
                page, selected = 0, None
                screen.menu(models, page, selected)
                continue
            # Acknowledging a pause or tapping Cancel stops the runner.
            if state == "error" or (state == "running" and y >= screen.ACTION_TOP):
                state = "stopping"
                process.send_signal(signal.SIGINT)
                screen.status("Stopping", "Waiting for runner cleanup", None)
                continue
            if state != "menu":  # ignore taps while running or stopping
                continue
            # Menu taps: model rows, Prev/Next, or Launch.
            if 46 <= y < 391:
                row, offset = divmod(y - 46, 69)
                index = page * screen.ROWS + row
                if offset < 65 and index < len(models):  # inside a model button
                    selected = models[index]
            elif 397 <= y < 434:
                if x < 135 and page > 0:  # Prev, or Next on the right half
                    page -= 1
                    selected = None
                elif x >= 137 and (page + 1) * screen.ROWS < len(models):
                    page += 1
                    selected = None
            elif y >= 438 and selected is not None:
                try:
                    process = launch(args.launcher, selected, args.demo)
                except OSError as error:
                    state = "error"
                    print(error, file=sys.stderr)
                    screen.status("Launch failed", str(error), "Tap to acknowledge")
                    continue
                messages = Queue()
                status = RunnerStatus(switches)
                Thread(target=output_lines, args=(process, messages), daemon=True).start()
                state = "running"
                screen.status("Running", selected.name, "Cancel")
                continue
            else:
                continue
            screen.menu(models, page, selected)
    finally:
        if process is not None and process.poll() is None:  # stop a still-running runner on exit
            process.send_signal(signal.SIGINT)
            print("Waiting for runner cleanup", flush=True)
            process.wait()
        send(connection, "sendxy=0")


def main():
    """Parse arguments, open the touchscreen serial port and run the picker."""
    repo = Path(__file__).resolve().parent.parent
    local_launcher = repo / "refactor/run_continuous.sh"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", help="touchscreen serial port")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--models", type=Path, default=Path.home() / "models")
    parser.add_argument("--launcher", type=Path,
                        default=local_launcher if local_launcher.is_file()
                        else Path.home() / "refactor/run_continuous.sh")
    parser.add_argument("--font", type=int, default=0, help="panel's built-in 20 px or smaller font ID")
    parser.add_argument("--demo", action="store_true", help="simulate a launch and fault without hardware motion")
    args = parser.parse_args()
    args.launcher = args.launcher.resolve()
    args.models = args.models.resolve()
    # Validate the launcher, baud rate and font before opening the port.
    if not args.demo and not args.launcher.is_file():
        parser.error(f"launcher not found: {args.launcher}")
    if args.baud <= 0 or not 0 <= args.font <= 255:
        parser.error("baud must be positive and font must be between 0 and 255")
    try:
        with serial.Serial(args.port, args.baud, timeout=0.1, write_timeout=1) as connection:
            run_picker(connection, args)
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # run as a script
    sys.exit(main())

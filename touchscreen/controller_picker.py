"""Launch an air-hockey controller from the Jetson touchscreen."""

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
from typing import NamedTuple, Optional

if __package__:
    from .touch_test import send, touch_messages
else:
    from touch_test import send, touch_messages


class Selection(NamedTuple):
    model: Optional[Path]

    @property
    def name(self):
        return 'Deterministic' if self.model is None else self.model.name


class Screen:
    WIDTH = 272
    HEIGHT = 480
    ROWS = 5
    ACTION_TOP = 398

    def __init__(self, connection, font):
        self.connection = connection
        self.font = font

    def clear(self):
        send(self.connection, "cls 0")

    def box(self, y, height, label, color=4226, x=0, width=272):
        send(self.connection, f"fill {x},{y},{width},{height},{color}")
        # Keep filenames and diagnostics inside the quoted serial text parameter.
        label = label.encode("ascii", "replace").decode("ascii")
        label = "".join(c if 32 <= ord(c) < 127 and c not in '"\\' else " " for c in label)
        lines = textwrap.wrap(label, width=width // 13, max_lines=height // 20,
                              placeholder="...")
        for index, line in enumerate(lines):
            top = y + (height - len(lines) * 20) // 2 + index * 20
            send(self.connection,
                 f'xstr {x},{top},{width},20,{self.font},65535,{color},1,1,1,"{line}"')

    def menu(self, choices, page, selected):
        self.clear()
        pages = max(1, (len(choices) + self.ROWS - 1) // self.ROWS)
        self.box(0, 42, f"Select controller {page + 1}/{pages}")
        for row, choice in enumerate(choices[page * self.ROWS:(page + 1) * self.ROWS]):
            self.box(46 + row * 69, 65, choice.name, 1358 if choice == selected else 4226)

        if page > 0:
            self.box(397, 37, "Prev", x=0, width=135)
        if page + 1 < pages:
            self.box(397, 37, "Next", x=137, width=135)
        self.box(438, 42, "Launch", 1024 if selected else 4226)

    def status(self, title, detail, action):
        self.clear()
        self.box(42, 60, title)
        self.box(126, 218, detail)
        if action:
            self.box(self.ACTION_TOP, self.HEIGHT - self.ACTION_TOP, action, 1358)


def output_lines(process, messages):
    try:
        with process.stdout:
            for line in process.stdout:
                print(line, end="", flush=True)
                messages.put(line.rstrip())
    finally:
        messages.put(None)


def launch(launcher, selection, demo, *, scoreboard_game=False, reset_scoreboard=False):
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    if selection.model is None:
        env["CONTROLLER"] = "deterministic"
        env.pop("MODEL", None)
    else:
        env["CONTROLLER"] = "rl"
        env["MODEL"] = str(selection.model)

    if demo:
        command = [sys.executable, "-u", "-c",
                   'import time; time.sleep(1); '
                   'print(\'PICO SAFETY {"event":"limit_recovery_started","switch_mask":131072}\'); '
                   'print(\'{"event":"session_failed","reason":"Limit switch interrupted motion"}\'); '
                   'raise SystemExit(1)']
        cwd = None
    else:
        command = ["bash", str(launcher)]
        if scoreboard_game:
            command.append("--scoreboard-game")
        if reset_scoreboard:
            command.append("--reset-scoreboard")
        cwd = str(launcher.parent)

    print(f"Launching {selection.name}", flush=True)
    return subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                            start_new_session=True)


def switch_names(launcher):
    settings = launcher.parent / "refactor-movement/gantry/homing_settings.json"
    try:
        with settings.open() as config:
            return {1 << switch["gpio"]: switch["name"].replace("_", " ")
                    for switch in json.load(config)["switches"] if switch["installed"]}
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Cannot read switch names: {error}", file=sys.stderr)
        return {}


class RunnerStatus:
    def __init__(self, switches):
        self.switches = switches
        self.mask = 0
        self.reason = ""
        self.last_line = ""
        self.paused = False
        self.eof = False
        self.ready = False
        self.score = None
        self.score_state = ""
        self.score_current = False
        self.final_score = None

    def consume(self, line):
        if line is None:
            self.eof = True
            return
        if line:
            self.last_line = line
        if line.startswith("Interception failed:"):
            self.reason = line.partition(":")[2].strip()
        elif line.startswith("READY "):
            self.ready = True
        try:
            event = json.loads(line[len("PICO SAFETY "):] if line.startswith("PICO SAFETY ") else line)
        except ValueError:
            return
        if not isinstance(event, dict):
            return
        kind = event.get("event")
        if kind == "ready":
            self.ready = True
        elif kind == "scoreboard":
            self.score_state = event.get("state")
            totals = event.get("robot"), event.get("opponent")
            self.score_current = (self.score_state in ("playing", "won")
                                  and all(type(value) is int and 0 <= value <= 9 for value in totals))
            if self.score_current:
                self.score = totals
                if self.score_state == "won" and totals.count(9) == 1:
                    self.final_score = totals
        elif kind in ("pico_usb_lost", "scoreboard_read_failed"):
            self.score_current = False
        elif kind in ("limit_recovery_settling", "limit_recovery_started"):
            mask = event.get("switch_mask")
            if isinstance(mask, int):
                self.mask = mask
        elif kind == "ready_for_next_trial":
            self.mask = 0
        elif kind in ("session_failed", "motion_paused"):
            self.reason = str(event.get("reason", ""))
            self.paused = kind == "motion_paused"

    def detail(self, code=None):
        reason = self.reason or self.last_line or f"Exit status {code}"
        names = [name for bit, name in self.switches.items() if self.mask & bit]
        if names:
            return "Limit switch: " + ", ".join(names) + ". " + reason
        return reason


def load_choices(directory):
    choices = [Selection(None)]
    try:
        paths = sorted((p for p in directory.iterdir() if p.suffix == ".npz" and p.is_file()),
                       key=lambda p: (p.name.casefold(), p.name))
    except OSError as error:
        print(f"Cannot list models: {error}", file=sys.stderr)
    else:
        choices.extend(Selection(path) for path in paths)
    return choices


def run_picker(connection, args):
    screen = Screen(connection, args.font)
    switches = switch_names(args.launcher)
    choices = load_choices(args.models)
    page, selected = 0, None
    process = status = messages = None
    state = "menu"

    send(connection, "vis 255,0")
    send(connection, "sendxy=1")
    try:
        screen.menu(choices, page, selected)
        for frame in touch_messages(connection, report_idle=True):
            if process is not None:
                while True:
                    try:
                        status.consume(messages.get_nowait())
                    except Empty:
                        break
                code = process.poll()
                if status.eof and code is not None:
                    process = None
                    if state == "stopping" or code == 0:
                        state = "menu"
                        choices = load_choices(args.models)
                        page, selected = 0, None
                        screen.menu(choices, page, selected)
                    elif state != "error":
                        state = "error"
                        screen.status("Run failed", status.detail(code), "Tap to acknowledge")
                    continue
                if status.paused and state == "running":
                    state = "error"
                    screen.status("Motion paused", status.detail(), "Tap to acknowledge")
                    continue

            if frame is None or len(frame) != 6 or frame[0] != 0x67 or frame[5] != 1:
                continue
            x = int.from_bytes(frame[1:3], "big")
            y = int.from_bytes(frame[3:5], "big")
            if x >= screen.WIDTH or y >= screen.HEIGHT:
                continue

            if state == "error" and process is None:
                state = "menu"
                choices = load_choices(args.models)
                page, selected = 0, None
                screen.menu(choices, page, selected)
                continue
            if state == "error" or (state == "running" and y >= screen.ACTION_TOP):
                state = "stopping"
                process.send_signal(signal.SIGINT)
                screen.status("Stopping", "Waiting for runner cleanup", None)
                continue
            if state != "menu":
                continue

            if 46 <= y < 391:
                row, offset = divmod(y - 46, 69)
                index = page * screen.ROWS + row
                if offset < 65 and index < len(choices):
                    selected = choices[index]
            elif 397 <= y < 434:
                if x < 135 and page > 0:
                    page -= 1
                    selected = None
                elif x >= 137 and (page + 1) * screen.ROWS < len(choices):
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
            screen.menu(choices, page, selected)

    finally:
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGINT)
            print("Waiting for runner cleanup", flush=True)
            process.wait()
        send(connection, "sendxy=0")


def main():
    import serial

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


if __name__ == "__main__":
    sys.exit(main())

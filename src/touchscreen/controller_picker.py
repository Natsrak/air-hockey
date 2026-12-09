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
from threading import Event, Thread
from typing import NamedTuple, Optional

if __package__:  # imported as touchscreen.*, else run as a script
    from .music import Music
    from .scoreboard_power import pulse_scoreboard
    from .touch_test import send, touch_messages
else:
    from music import Music
    from scoreboard_power import pulse_scoreboard
    from touch_test import send, touch_messages


class Selection(NamedTuple):
    """A controller choice: an RL policy file, or None for the deterministic controller."""
    model: Optional[Path]

    @property
    def name(self):
        """Button label: the policy file name, or Deterministic."""
        return 'Deterministic' if self.model is None else self.model.name


class Screen:
    """Draws the Game and Music tabs on the 272x480 TJC panel with serial drawing commands."""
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

    def tabs(self, active):
        """Draw the Game/Music tab bar, highlighting the active tab."""
        for x, name in ((0, "Game"), (136, "Music")):  # two half-width tabs
            self.box(0, 40, name, 1358 if name == active else 4226, x=x, width=136)

    def music(self, music):
        """Draw the music tab: folder listing, paging, stop and volume controls."""
        self.clear()
        self.tabs("Music")
        folder = music.folder.name
        pages = max(1, (len(music.entries) + music.ROWS - 1) // music.ROWS)
        self.box(42, 38, f"{folder}  {music.page + 1}/{pages}")
        self.box(82, 46, music.playback)
        start = music.page * music.ROWS
        for row, entry in enumerate(music.entries[start:start + music.ROWS]):  # folders shown in brackets
            label = f"[{entry.name}]" if entry.is_dir() else entry.name
            self.box(130 + row * 46, 44, label)
        if not music.entries:  # empty or unreadable folder
            self.box(130, 44, music.folder_error or "No music here")
        # Show navigation buttons only when they would do something.
        if music.folder != music.root:
            self.box(316, 38, "Up", x=0, width=90)
        if music.page:
            self.box(316, 38, "Prev", x=90, width=91)
        if start + music.ROWS < len(music.entries):
            self.box(316, 38, "Next", x=181, width=91)
        self.box(356, 40, "Stop")
        self.box(398, 38, music.volume)
        for x, label in ((0, "+5%"), (90, "-5%"), (181, "Unmute")):  # volume buttons
            self.box(438, 42, label, x=x, width=90)

    def menu(self, choices, page, selected):
        """Draw one page of controller buttons with paging and a Launch button."""
        self.clear()
        pages = max(1, (len(choices) + self.ROWS - 1) // self.ROWS)
        self.tabs("Game")
        self.box(42, 20, f"Select model {page + 1}/{pages}")
        for row, choice in enumerate(choices[page * self.ROWS:(page + 1) * self.ROWS]):  # highlight the selection
            self.box(64 + row * 65, 62, choice.name, 1358 if choice == selected else 4226)

        if page > 0:  # Prev only past the first page
            self.box(397, 37, "Prev", x=0, width=135)
        if page + 1 < pages:  # Next only before the last page
            self.box(397, 37, "Next", x=137, width=135)
        self.box(438, 42, "Launch", 1024 if selected else 4226)

    def status(self, title, detail, action):
        """Draw a Game-tab status page with an optional action button at the bottom."""
        self.clear()
        self.tabs("Game")
        self.box(42, 60, title)
        self.box(126, 218, detail)
        if action:  # e.g. Cancel or Tap to acknowledge
            self.box(self.ACTION_TOP, self.HEIGHT - self.ACTION_TOP, action, 1358)


def output_lines(process, messages):
    """Thread: echo the runner's output and queue each line; None marks end of output."""
    try:
        with process.stdout:
            for line in process.stdout:  # until the runner closes stdout
                print(line, end="", flush=True)
                messages.put(line.rstrip())
    finally:
        messages.put(None)


def launch(launcher, selection, demo, *, scoreboard_game=False, reset_scoreboard=False):
    """Start run_continuous.sh for the selected controller (or a fake fault in demo mode)."""
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    # Deterministic controller, or the RL policy in MODEL.
    if selection.model is None:
        env["CONTROLLER"] = "deterministic"
        env.pop("MODEL", None)
    else:
        env["CONTROLLER"] = "rl"
        env["MODEL"] = str(selection.model)

    if demo:  # no hardware: print a limit-switch fault and exit 1
        command = [sys.executable, "-u", "-c",
                   'import time; time.sleep(1); '
                   'print(\'PICO SAFETY {"event":"limit_recovery_started","switch_mask":131072}\'); '
                   'print(\'{"event":"session_failed","reason":"Limit switch interrupted motion"}\'); '
                   'raise SystemExit(1)']
        cwd = None
    else:
        command = ["bash", str(launcher)]
        # Optional scoreboard flags for the launcher.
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
    """Tracks the runner's readiness, score, failure reason, tripped switches and pause state."""
    def __init__(self, switches):
        """Start with no fault or score; switches maps GPIO bits to switch names."""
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
        """Update the status from one runner output line (None at end of output)."""
        if line is None:  # runner output ended
            self.eof = True
            return
        if line:  # remember the last non-empty line as a fallback reason
            self.last_line = line
        # Plain-text failure and ready messages.
        if line.startswith("Interception failed:"):
            self.reason = line.partition(":")[2].strip()
        elif line.startswith("READY "):
            self.ready = True
        try:
            event = json.loads(line[len("PICO SAFETY "):] if line.startswith("PICO SAFETY ") else line)
        except ValueError:
            return
        if not isinstance(event, dict):  # JSON but not an event
            return
        kind = event.get("event")
        # Dispatch on the JSON event type.
        if kind == "ready":
            self.ready = True
        elif kind == "scoreboard":
            self.score_state = event.get("state")
            totals = event.get("robot"), event.get("opponent")
            self.score_current = (self.score_state in ("playing", "won")
                                  and all(type(value) is int and 0 <= value <= 9 for value in totals))
            if self.score_current:  # valid 0-9 digits during or after a game
                self.score = totals
                if self.score_state == "won" and totals.count(9) == 1:  # exactly one side reached 9
                    self.final_score = totals
        elif kind in ("pico_usb_lost", "scoreboard_read_failed"):
            self.score_current = False
        elif kind in ("limit_recovery_settling", "limit_recovery_started"):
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


def load_choices(directory):
    """A Selection for each .npz policy in directory, sorted by name, descending."""
    try:
        paths = sorted((p for p in directory.iterdir() if p.suffix == ".npz" and p.is_file()),
                       key=lambda p: (p.stem.replace("_", " ").casefold(), p.name), reverse=True)
    except OSError as error:
        print(f"Cannot list models: {error}", file=sys.stderr)
        return []
    return [Selection(path) for path in paths]


def run_picker(connection, args, stopping=None):
    """Touch loop: Game tab picks and runs a controller, Music tab drives the player."""
    screen = Screen(connection, args.font)
    switches = switch_names(args.launcher)
    choices = load_choices(args.models)
    page, selected = 0, None
    process = status = messages = None
    state = "menu"

    active = "Game"
    stopping = stopping if stopping is not None else Event()
    music = Music(getattr(args, "music", Path.home() / "music"))

    def draw_game():
        """Redraw the Game tab for the current state."""
        # One page per state: menu, running, stopping or error.
        if state == "menu":
            screen.menu(choices, page, selected)
        elif state == "running":
            screen.status("Running", selected.name, "Cancel")
        elif state == "stopping":
            screen.status("Stopping", "Waiting for runner cleanup", None)
        else:
            screen.status(error_title, error_detail, "Tap to acknowledge")

    try:
        send(connection, "vis 255,0")
        send(connection, "sendxy=1")
        screen.menu(choices, page, selected)
        # One iteration per touch frame, or per idle tick while waiting.
        for frame in touch_messages(connection, report_idle=True):
            if stopping.is_set():  # SIGTERM from the service manager
                break
            if music.update() and active == "Music":  # redraw on playback/volume changes
                screen.music(music)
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
                        choices = load_choices(args.models)
                        page, selected = 0, None
                        if active == "Game":  # don't pull the user off the Music tab
                            draw_game()
                    elif state != "error":
                        state = "error"
                        error_title, error_detail = "Run failed", status.detail(code)
                        active = "Game"
                        draw_game()
                    continue
                if status.paused and state == "running":  # gantry paused after a limit trip
                    state = "error"
                    error_title, error_detail = "Motion paused", status.detail()
                    active = "Game"
                    draw_game()
                    continue

            # Only TJC touch-press frames (0x67 ... 1) count.
            if frame is None or len(frame) != 6 or frame[0] != 0x67 or frame[5] != 1:
                continue
            x = int.from_bytes(frame[1:3], "big")
            y = int.from_bytes(frame[3:5], "big")
            if x >= screen.WIDTH or y >= screen.HEIGHT:  # off-screen coordinates
                continue

            # Tab bar: switch to Game, or open Music and refresh its folder and volume.
            if y < 40:
                if x < 136:
                    active = "Game"
                    draw_game()
                elif active != "Music":
                    active = "Music"
                    music.browse(music.folder)
                    music.commands.put(("mixer", None))
                    screen.music(music)
                continue
            if active == "Music":  # Music tab handles its own taps
                if music.tap(x, y):  # redraw only when the screen changed
                    screen.music(music)
                continue

            if state == "error" and process is None:  # acknowledged: back to a fresh menu
                state = "menu"
                choices = load_choices(args.models)
                page, selected = 0, None
                screen.menu(choices, page, selected)
                continue
            # Acknowledging a pause or tapping Cancel stops the runner.
            if state == "error" or (state == "running" and y >= screen.ACTION_TOP):
                state = "stopping"
                process.send_signal(signal.SIGINT)
                screen.status("Stopping", "Waiting for runner cleanup", None)
                continue
            if state != "menu":  # ignore taps while running or stopping
                continue

            # Menu taps: controller rows, Prev/Next, or Launch.
            if 64 <= y < 389:
                row, offset = divmod(y - 64, 65)
                index = page * screen.ROWS + row
                if offset < 62 and index < len(choices):  # inside a controller button
                    selected = choices[index]
            elif 397 <= y < 434:
                if x < 135 and page > 0:  # Prev, or Next on the right half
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
                    error_title, error_detail = "Launch failed", str(error)
                    draw_game()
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
        runner_active = process is not None and process.poll() is None
        try:
            if runner_active and state != "stopping":  # stop it unless already stopping
                process.send_signal(signal.SIGINT)
        finally:
            music.close()
        if runner_active:  # let the runner finish its cleanup
            print("Waiting for runner cleanup", flush=True)
            process.wait()
        send(connection, "sendxy=0")


def main():
    """Parse arguments, pulse scoreboard power, open the touchscreen and run the picker."""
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
    parser.add_argument("--music", type=Path, default=Path("/home/jetson/music"))
    parser.add_argument("--scoreboard-port", help="stable serial path for the scoreboard Pico")
    parser.add_argument("--scoreboard-protocol", choices=("button-test", "gantry"))
    parser.add_argument("--font", type=int, default=0, help="panel's built-in 20 px or smaller font ID")
    parser.add_argument("--demo", action="store_true", help="simulate a launch and fault without hardware motion")
    args = parser.parse_args()
    args.launcher = args.launcher.resolve()
    args.models = args.models.resolve()
    args.music = args.music.resolve()
    # Validate scoreboard options, launcher, baud rate and font before opening the port.
    if bool(args.scoreboard_port) != bool(args.scoreboard_protocol):
        parser.error("--scoreboard-port and --scoreboard-protocol must be supplied together")
    if not args.demo and not args.launcher.is_file():
        parser.error(f"launcher not found: {args.launcher}")
    if args.baud <= 0 or not 0 <= args.font <= 255:
        parser.error("baud must be positive and font must be between 0 and 255")

    try:
        with serial.Serial(args.port, args.baud, timeout=0.1, write_timeout=1) as connection:
            if args.scoreboard_port and not args.demo:  # power the scoreboard on at startup
                pulse_scoreboard(args.scoreboard_port, args.scoreboard_protocol)
            stopping = Event()
            old_handler = signal.signal(signal.SIGTERM, lambda *_: stopping.set())
            try:
                run_picker(connection, args, stopping)
            finally:
                signal.signal(signal.SIGTERM, old_handler)
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # run as a script
    sys.exit(main())

"""Air hockey touchscreen app: a home page, a model menu and a music menu.

Run it on the Jetson with the touchscreen adapter's serial port:

    python3 ~/touchscreen/home_screen.py /dev/ttyUSB0

Models launch refactor/run_continuous.sh the same way controller_picker.py does
(this file reuses its launcher, runner status and fault reporting). Music plays
from ~/hockey_music, one playlist per subfolder, through music_player.py.
"""

import argparse
import json
from pathlib import Path
from queue import Empty, Queue
import signal
import subprocess
import sys
from time import monotonic
from typing import NamedTuple
from threading import Thread

if __package__:
    from .controller_picker import RunnerStatus as PickerRunnerStatus
    from .controller_picker import launch, load_choices, output_lines, switch_names
    from .record_benchmark import DURATION as BENCHMARK_SECONDS, DEFAULT_ROOT as BENCHMARK_ROOT
    from .music_player import DEFAULT_MUSIC, Player, ascii_text, load_library
    from .touch_test import send, touch_messages
else:
    from controller_picker import RunnerStatus as PickerRunnerStatus
    from controller_picker import launch, load_choices, output_lines, switch_names
    from record_benchmark import DURATION as BENCHMARK_SECONDS, DEFAULT_ROOT as BENCHMARK_ROOT
    from music_player import DEFAULT_MUSIC, Player, ascii_text, load_library
    from touch_test import send, touch_messages

WIDTH, HEIGHT = 272, 480
LINE_H = 20


def rgb(r, g, b):
    """24-bit color to the panel's RGB565."""
    return ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)


BG = rgb(8, 12, 28)
CARD = rgb(28, 36, 66)
CARD_HI = rgb(34, 82, 156)
EDGE = rgb(62, 76, 118)
TEXT = rgb(255, 255, 255)
DIM = rgb(150, 162, 196)
CYAN = rgb(0, 200, 255)
ICE = rgb(190, 236, 255)
PINK = rgb(255, 64, 120)
PINK_LIGHT = rgb(255, 160, 190)
GOLD = rgb(255, 196, 40)
GREEN = rgb(24, 168, 88)
RED = rgb(206, 46, 58)
RINK = rgb(16, 28, 56)
SHADOW = rgb(20, 50, 100)
ACCENTS = (GOLD, CYAN, RED, PINK, GREEN)

# 5x7 block glyphs for the title and scores; the panel's built-in font is small.
GLYPHS = {
    "A": (".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "C": (".####", "#....", "#....", "#....", "#....", "#....", ".####"),
    "E": ("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    "H": ("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "I": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "#####"),
    "K": ("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"),
    "O": (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "R": ("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    "Y": ("#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."),
    "0": (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "1": ("..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "2": (".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"),
    "3": ("####.", "....#", "....#", ".###.", "....#", "....#", "####."),
    "4": ("...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."),
    "5": ("#####", "#....", "#....", "####.", "....#", "....#", "####."),
    "6": (".###.", "#....", "#....", "####.", "#...#", "#...#", ".###."),
    "7": ("#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."),
    "8": (".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."),
    "9": (".###.", "#...#", "#...#", ".####", "....#", "....#", ".###."),
    "-": (".....", ".....", ".....", ".###.", ".....", ".....", "....."),
}

# Layout boxes: (x, y, width, height). Drawing and touch handling share them.
BACK = (8, 8, 84, 40)
HOME_PLAY = (16, 266, 240, 60)
HOME_MUSIC = (16, 334, 240, 60)
HOME_BENCHMARKS = (16, 402, 240, 60)
class Benchmark(NamedTuple):
    title: str
    script: str
    seconds: int
    pick_model: bool
    kind: str = ""
    instructions: str = ""


# Scripts live beside this module and accept the recorder CLI.
BENCHMARKS = (
    Benchmark("Trajectory planning", "record_benchmark.py", BENCHMARK_SECONDS, True),
    Benchmark("K1 Puck position", "record_timing.py", 0, False, "k1",
              "Cover the red mallet. One puck, all five blue dots visible. Measure 9+ spots."),
    Benchmark("K2 Stationary puck", "record_timing.py", 60, False, "k2-stationary",
              "Keep one puck still and all five blue dots visible."),
    Benchmark("K2 Moving puck", "record_timing.py", 60, False, "k2-moving",
              "Keep the blue dots visible. Feed the puck when Measuring appears."),
    Benchmark("K3 Pico timing", "record_timing.py", 0, False, "k3",
              "Use timing firmware and leave Pico USB connected. Home before play."),
    Benchmark("K3 Jetson timing", "record_timing.py", 90, True, "k3-jetson"),
    Benchmark("K4 Mallet position", "record_timing.py", 0, False, "k4",
              "Tape the A-D corner lines first. Motor power ON. The gantry homes, then stops 42 times."),
    Benchmark("K5 Arrival timing", "record_timing.py", 0, False, "k5",
              "Leave Pico USB connected. For powered testing, clear the gantry and table."),
    Benchmark("K6 Mallet tracking", "record_timing.py", 0, False, "k6",
              "Remove the puck, clear the table, and turn motor power ON. The gantry will home."),
)

MODEL_ROWS, MODEL_TOP, MODEL_STEP, MODEL_H = 4, 58, 72, 66
MODEL_PREV, MODEL_NEXT = (8, 348, 124, 42), (140, 348, 124, 42)
LAUNCH = (8, 398, 256, 74)
BENCH_POWER_OFF = (8, 310, 256, 72)
BENCH_CAPTURE = (8, 323, 256, 62)
BENCH_KEYS = tuple((key, (8 + (i % 3) * 87, 171 + (i // 3) * 43, 82, 39))
                   for i, key in enumerate("123456789.0<"))
BENCH_NUMBER_NEXT = (8, 347, 256, 43)
# A prompt with "done" splits the bottom row: Stop on the left, Done (sends quit) on the right.
BENCH_STOP_HALF, BENCH_DONE = (8, 398, 124, 74), (140, 398, 124, 74)
MOTOR_ON_KINDS = ("k4", "k5", "k6")
MUSIC_CARD_Y = 56
PLAYLIST_TILES = tuple((8 + col * 132, 240 + row * 64, 124, 58) for row in range(3) for col in range(2))
PLAYLIST_PREV, PLAYLIST_NEXT = (8, 434, 124, 40), (140, 434, 124, 40)
SHUFFLE = (8, 56, 256, 44)
SONG_ROWS, SONG_TOP, SONG_STEP, SONG_H = 5, 108, 56, 50
SONG_PREV, SONG_NEXT = (8, 390, 124, 40), (140, 390, 124, 40)
SONG_TOGGLE, SONG_SKIP = (8, 436, 124, 40), (140, 436, 124, 40)
RUN_MUSIC_Y = 168
RUN_MODEL = (8, 120, 168, 42)
RUN_RESET_SCORE = (182, 120, 82, 42)
LIVE_SCORE = (8, 10, 256, 104)
FINAL_SCORE = (8, 90, 256, 148)
PLAY_AGAIN, WIN_MENU = (8, 328, 256, 68), (8, 412, 256, 60)
STOP = (8, 398, 256, 74)  # On the running page, any tap at or below its top stops the robot.
RUN_MUSIC_MENU = (8, 328, 124, 58)
RUN_REHOME = (140, 328, 124, 58)
PAUSED_STOP = (8, 398, 124, 74)
PAUSED_REHOME = (140, 398, 124, 74)


VOLUME_STEP = 5
# Reset score takes a second tap within this time, so a stray touch can't clear the score.
RESET_CONFIRM_S = 3
# Give up on "Resetting..." if no reset score arrives by then (the Pico allows about 4 s).
RESET_WAIT_S = 8
# Pico scoreboard states where the runner is still settling or zeroing the score.
SYNCING_STATES = ("boot", "power_pulse", "reset_pulse", "awaiting_restore", "awaiting_reset")


def model_row_box(row):
    return (8, MODEL_TOP + row * MODEL_STEP, 256, MODEL_H)


def song_row_box(row):
    return (8, SONG_TOP + row * SONG_STEP, 256, SONG_H)


def pages_of(items, per_page):
    return max(1, -(-len(items) // per_page))


# Character widths relative to a digit, whose width --font-test measures. The panel
# font is proportional: lowercase letters, spaces and dots are narrower than digits.
# The letter widths were checked against titles the panel cut off; they err about 5%
# wide so the "..." always lands inside the box.
NARROW = set("iljI.,;:'!|`")
WIDE = set("mwMW@")


def char_units(c):
    if c in NARROW:
        return 0.5
    if c == " ":
        return 0.6
    if c in WIDE:
        return 1.43
    if c.isdigit():
        return 1.0
    if c.isupper():
        return 1.2
    if c.islower():
        return 1.0
    return 0.72


def inside(box, x, y):
    left, top, width, height = box
    return left <= x < left + width and top <= y < top + height


def music_buttons(y):
    return (("toggle", (16, y + 102, 54, 40)), ("next", (78, y + 102, 54, 40)),
            ("down", (140, y + 102, 54, 40)), ("up", (202, y + 102, 54, 40)))


def model_label(selection):
    if selection.model is None:
        return selection.name
    return selection.model.stem.replace("_", " ")


def parse_tap(frame):
    """(x, y) of a touch press frame, or None."""
    if frame is None or len(frame) != 6 or frame[0] != 0x67 or frame[5] != 1:
        return None
    x = int.from_bytes(frame[1:3], "big")
    y = int.from_bytes(frame[3:5], "big")
    return (x, y) if x < WIDTH and y < HEIGHT else None


class Painter:
    """Drawing commands for the TJC panel."""

    def __init__(self, connection, font=0, char_width=9):
        self.connection = connection
        self.font = font
        self.char_width = char_width

    def cmd(self, command):
        send(self.connection, command)

    def clear(self):
        self.cmd(f"cls {BG}")

    def fill(self, x, y, w, h, color):
        self.cmd(f"fill {x},{y},{w},{h},{color}")

    def line(self, x0, y0, x1, y1, color):
        self.cmd(f"line {x0},{y0},{x1},{y1},{color}")

    def disc(self, x, y, r, color):
        self.cmd(f"cirs {x},{y},{r},{color}")

    def ring(self, x, y, r, color):
        self.cmd(f"cir {x},{y},{r},{color}")

    def card(self, x, y, w, h, color, r=8):
        """Filled rectangle with rounded corners."""
        self.fill(x + r, y, w - 2 * r, h, color)
        self.fill(x, y + r, w, h - 2 * r, color)
        for cx in (x + r, x + w - r - 1):
            for cy in (y + r, y + h - r - 1):
                self.disc(cx, cy, r, color)

    def measure(self, text):
        """Estimated width in pixels of text in the panel font."""
        return sum(char_units(c) for c in text) * self.char_width

    def fit(self, text, width):
        """Longest prefix of text that fits in width, at least one character."""
        end = len(text)
        while end > 1 and self.measure(text[:end]) > width:
            end -= 1
        return end

    def wrap(self, label, width, lines):
        # Keep filenames and diagnostics inside the quoted serial text parameter.
        label = "".join(c if 32 <= ord(c) < 127 and c not in '"\\' else " " for c in ascii_text(label))
        rows, line = [], ""
        for word in label.split():
            candidate = f"{line} {word}" if line else word
            if self.measure(candidate) <= width:
                line = candidate
                continue
            if line:
                rows.append(line)
            while self.measure(word) > width:
                cut = self.fit(word, width)
                rows.append(word[:cut])
                word = word[cut:]
            line = word
        if line:
            rows.append(line)
        if len(rows) > lines:
            # Fill the last row with as much of the remaining text as fits, then "...".
            last = " ".join(rows[lines - 1:])
            last = last[:self.fit(last, width - self.measure("..."))].rstrip()
            rows = rows[:lines - 1] + [last + "..."]
        return rows

    def text(self, x, y, w, label, fg=TEXT, bg=BG, align=0, lines=1):
        """Up to `lines` rows of 20 px text from y. align: 0 left, 1 center, 2 right."""
        for index, row in enumerate(self.wrap(label, w, lines)):
            self.cmd(f'xstr {x},{y + index * LINE_H},{w},{LINE_H},{self.font},{fg},{bg},{align},1,1,"{row}"')

    def box_text(self, box, label, fg=TEXT, bg=CARD, lines=1, inset=2):
        """Text centered in a box."""
        x, y, w, h = box
        rows = self.wrap(label, w - 2 * inset, min(lines, h // LINE_H))
        top = y + (h - len(rows) * LINE_H) // 2
        for index, row in enumerate(rows):
            self.cmd(f'xstr {x + inset},{top + index * LINE_H},{w - 2 * inset},{LINE_H},{self.font},'
                     f'{fg},{bg},1,1,1,"{row}"')

    def button(self, box, label, color, fg=TEXT, r=8, lines=1):
        self.card(*box, color, r=r)
        self.box_text(box, label, fg, color, lines)

    def big(self, word, y, scale, color, center=WIDTH // 2):
        """Block letters centered across the screen, merged into one fill per run of pixels."""
        x = center - (6 * len(word) - 1) * scale // 2
        for index, letter in enumerate(word):
            left = x + index * 6 * scale
            for row, bits in enumerate(GLYPHS[letter]):
                column = 0
                while column < 5:
                    if bits[column] != "#":
                        column += 1
                        continue
                    start = column
                    while column < 5 and bits[column] == "#":
                        column += 1
                    self.fill(left + start * scale, y + row * scale, (column - start) * scale, scale, color)


class RunnerStatus(PickerRunnerStatus):
    def __init__(self, switches):
        super().__init__(switches)
        self.can_rehome = False
        self.rehoming = False
        self.camera_warning = False
        self.can_reset_score = False
        self.score_resetting = False
        self.score_reset_failed = False

    def consume(self, line):
        super().consume(line)
        if not line or not line.startswith("{"):
            return
        try:
            event = json.loads(line)
        except ValueError:
            return
        if not isinstance(event, dict):
            return
        kind = event.get("event")
        if kind == "score_reset_available":
            self.can_reset_score = True
        elif kind == "scoreboard_auto_reset":
            # The runner is zeroing the scoreboard on its own: show it like a tap.
            self.score_resetting, self.score_reset_failed = True, False
        elif self.score_resetting and (kind in ("score_reset_failed", "scoreboard_read_failed") or (
                kind == "scoreboard" and event.get("state") in ("offline", "fault"))):
            self.score_resetting = False
            self.score_reset_failed = True
        elif kind == "score_reset_failed":
            self.score_reset_failed = True
        elif kind == "scoreboard" and (event.get("kind") == "reset" or (
                event.get("kind") == "snapshot" and event.get("state") == "playing"
                and event.get("robot") == 0 and event.get("opponent") == 0)):
            # Done: the Pico reported its RESET press (a tap, or power coming back), or a
            # direct read shows 0-0 (the runner confirms a game-start reset that way, and
            # its reset event is then dropped as older than the read).
            self.score_resetting = self.score_reset_failed = False
        elif kind == "manual_rehome_available":
            self.can_rehome = True
        elif kind == "camera_warning":
            self.camera_warning = event.get("active") is True
        elif kind == "manual_rehome_started":
            self.rehoming = True
            self.paused = False
        elif kind == "manual_rehome_complete":
            self.rehoming = False
        elif kind in ("session_failed", "motion_paused"):
            self.can_rehome = self.can_rehome and event.get("can_rehome") is True
            self.rehoming = False


class App:
    def __init__(self, connection, args, player=None, library=None):
        self.connection = connection
        self.args = args
        self.paint = Painter(connection, args.font, args.char_width)
        self.player = player or Player(args.audio_card, args.mixer)
        self.library = load_library(args.music) if library is None else library
        self.switches = switch_names(args.launcher)
        self.choices = load_choices(args.models)
        self.page = "home"
        self.model_page = 0
        self.selected = None
        self.playlist_page = 0
        self.playlist = None
        self.song_page = 0
        self.process = self.status = self.messages = None
        self.running_name = ""
        self.reset_armed_until = self.reset_sent_at = None
        self.benchmark = None
        self.benchmark_page = 0
        self.benchmark_ready_at = None
        self.saved_capture = None
        self.benchmark_result = {}
        self.benchmark_phase = None
        self.benchmark_prompt = None
        self.benchmark_values = []
        self.benchmark_number = ""
        self.error_title = self.error_detail = ""
        self.shown = {}  # what draw_music_card and friends last put on screen

    # Main loop

    def run(self):
        send(self.connection, "vis 255,0")
        send(self.connection, "sendxy=1")
        try:
            if self.args.volume is not None:
                self.player.set_volume(self.args.volume)
            if self.args.autoplay and self.library:
                self.play_all()
            self.draw()
            for frame in touch_messages(self.connection, report_idle=True):
                self.service_runner()
                if self.player.poll():
                    self.music_changed()
                tap = parse_tap(frame)
                if tap:
                    self.tap(*tap)
        finally:
            if self.process is not None and self.process.poll() is None:
                self.process.send_signal(signal.SIGINT)
                print("Waiting for runner cleanup", flush=True)
                self.process.wait()
            self.player.stop()
            send(self.connection, "sendxy=0")

    def service_runner(self):
        if self.process is None:
            return
        while True:
            try:
                line = self.messages.get_nowait()
                self.status.consume(line)
                if self.benchmark and self.status.ready and self.benchmark_ready_at is None:
                    self.benchmark_ready_at = monotonic()
                if self.benchmark and line and line.startswith('{"event": "benchmark_'):
                    event = json.loads(line)
                    if event["event"] == "benchmark_saved":
                        self.saved_capture = event["capture"]
                        self.benchmark_result = event
                    elif event["event"] == "benchmark_phase":
                        self.benchmark_phase = event["phase"]
                    elif event["event"] == "benchmark_prompt" and self.page != "stopping":
                        self.benchmark_prompt = event
                        self.benchmark_values = []
                        self.benchmark_number = ""
                        self.show("benchmark_input")
            except Empty:
                break
        code = self.process.poll()
        if self.status.eof and code is not None:
            self.process = None
            if self.benchmark:
                if code == 0 and self.saved_capture:
                    self.show("benchmark_saved")
                elif code == 130 and self.page == "stopping":
                    self.show("benchmarks")
                else:
                    self.show_error("Capture failed", self.status.detail(code))
            elif code == 0 and self.status.final_score and self.page != "stopping":
                self.show("finished")
            elif self.page == "stopping" or code == 0:
                self.open_models()
            elif self.page != "error":
                self.show_error("Run failed", self.status.detail(code))
            return
        if self.benchmark and self.page == "benchmark_running":
            if self.status.paused:
                self.show_error("Motion paused", self.status.detail())
            else:
                self.draw_benchmark_progress()
        elif self.status.paused and (self.page in ("running", "music", "songs")
                                    or (self.page == "error" and self.error_detail != self.status.detail())):
            self.show_error("Motion paused", self.status.detail())
        elif self.page == "error" and self.error_title == "Motion paused":
            if not self.status.paused and self.status.can_rehome:
                self.show("running")
            elif self.status.paused and self.status.can_rehome:
                self.draw_rehome(PAUSED_REHOME)
        elif self.page == "running":
            self.draw_running_score()
            self.draw_running_model()
            self.draw_rehome(RUN_REHOME)
            self.draw_reset_score()
        elif self.page in ("music", "songs"):
            self.draw_music_score()

    def start_run(self):
        try:
            self.process = launch(self.args.launcher, self.selected, self.args.demo,
                                  scoreboard_game=True)
        except OSError as error:
            print(error, file=sys.stderr)
            self.show_error("Launch failed", str(error))
            return
        self.messages = Queue()
        self.status = RunnerStatus(self.switches)
        Thread(target=output_lines, args=(self.process, self.messages), daemon=True).start()
        self.running_name = model_label(self.selected)
        self.show("running")

    def start_benchmark(self, power=None):
        entry = self.benchmark
        command = [sys.executable, "-u", str(Path(__file__).with_name(entry.script)),
                   "--launcher", str(self.args.launcher), "--seconds", str(entry.seconds),
                   "--root", str(getattr(self.args, "benchmark_root", BENCHMARK_ROOT))]
        if entry.pick_model:
            command.extend(("--model", str(self.selected.model)))
        if entry.kind:
            command.extend(("--kind", entry.kind))
        if power:
            command.append(power)
        if self.args.demo:
            command = [sys.executable, "-u", "-c", 'import time; print(\'{"event": "ready"}\'); time.sleep(3); print(\'{"event": "benchmark_saved", "capture": "demo"}\')']
        try:
            stdin = subprocess.PIPE if entry.kind in ("k1", "k4", "k6") else None
            self.process = subprocess.Popen(command, stdin=stdin, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, encoding="utf-8",
                                            errors="replace", start_new_session=True)
        except OSError as error:
            self.show_error("Capture launch failed", str(error))
            return
        self.messages = Queue()
        self.status = RunnerStatus(self.switches)
        self.benchmark_ready_at = self.saved_capture = self.benchmark_phase = None
        self.benchmark_result = {}
        self.benchmark_prompt = None
        Thread(target=output_lines, args=(self.process, self.messages), daemon=True).start()
        self.show("benchmark_running")

    def request_stop(self):
        self.process.send_signal(signal.SIGINT)
        self.show("stopping")

    def request_rehome(self, box):
        if (self.status.can_rehome and not self.status.rehoming and not self.status.final_score
                and self.process is not None and self.process.poll() is None):
            try:
                self.process.send_signal(signal.SIGUSR1)
            except ProcessLookupError:
                return
            self.status.rehoming = True
            self.draw_rehome(box)

    def can_reset_score(self):
        status = self.status
        return (status.can_reset_score and status.ready and not status.score_resetting
                and not status.final_score and not status.rehoming and not status.paused
                and self.process is not None and self.process.poll() is None)

    def request_score_reset(self):
        """The first tap arms the button and the second, within RESET_CONFIRM_S, resets."""
        if not self.can_reset_score():
            return
        now = monotonic()
        if self.reset_armed_until is None or now >= self.reset_armed_until:
            self.reset_armed_until = now + RESET_CONFIRM_S
        else:
            try:
                self.process.send_signal(signal.SIGUSR2)  # the runner sends SCORE_RESET
            except ProcessLookupError:
                return
            self.reset_armed_until = None
            self.reset_sent_at = now
            self.status.score_resetting = True
            self.status.score_reset_failed = False
        self.draw_reset_score()

    # Navigation

    def show(self, page):
        self.page = page
        self.draw()

    def show_error(self, title, detail):
        self.error_title, self.error_detail = title, detail
        self.show("error")

    def open_models(self):
        self.choices = load_choices(self.args.models)
        self.model_page, self.selected = 0, None
        self.show("models")

    def open_music(self):
        self.library = load_library(self.args.music)
        self.playlist_page = 0
        self.show("music")

    def open_playlist(self, playlist):
        self.playlist, self.song_page = playlist, 0
        self.show("songs")

    # Touch handling

    def tap(self, x, y):
        page = self.page
        if page == "error":
            if (self.status and self.status.paused and self.status.can_rehome
                    and inside(PAUSED_REHOME, x, y)):
                self.request_rehome(PAUSED_REHOME)
            elif self.process is None:
                if self.benchmark:
                    self.show("benchmarks")
                else:
                    self.open_models()
            else:
                self.request_stop()
        elif page == "benchmark_running":
            if y >= STOP[1]:
                self.request_stop()
        elif page == "benchmark_input":
            self.tap_benchmark_input(x, y)
        elif page == "benchmark_saved":
            if inside(BACK, x, y) or inside(LAUNCH, x, y):
                self.show("benchmarks")
        elif page == "running":
            if y >= STOP[1]:
                self.request_stop()
            elif inside(RUN_REHOME, x, y):
                self.request_rehome(RUN_REHOME)
            elif inside(RUN_RESET_SCORE, x, y):
                self.request_score_reset()
            elif inside(RUN_MUSIC_MENU, x, y):
                self.open_music()
            else:
                self.tap_music_card(RUN_MUSIC_Y, x, y)
        elif page == "stopping":
            pass
        elif page == "finished":
            # The next game's runner zeroes the board that still shows this win.
            if inside(PLAY_AGAIN, x, y):
                self.start_run()
            elif inside(WIN_MENU, x, y):
                self.show("home")
        elif page != "home" and inside(BACK, x, y):
            if page in ("models", "benchmark_confirm") and self.benchmark:
                self.show("benchmarks")
            elif page == "songs":
                self.open_music()
            elif self.process is not None:
                self.show("running")  # music opened mid-game returns to the game
            else:
                self.show("home")
        else:
            getattr(self, "tap_" + page)(x, y)

    def tap_home(self, x, y):
        if inside(HOME_PLAY, x, y):
            self.benchmark = None
            self.open_models()
        elif inside(HOME_MUSIC, x, y):
            self.open_music()
        elif inside(HOME_BENCHMARKS, x, y):
            self.benchmark_page = 0
            self.show("benchmarks")

    def tap_benchmarks(self, x, y):
        for row, entry in enumerate(self.benchmark_rows()):
            if inside(model_row_box(row), x, y):
                self.benchmark = entry
                if entry.pick_model:
                    self.open_models()
                else:
                    self.show("benchmark_confirm")
                return
        if inside(MODEL_PREV, x, y) and self.benchmark_page:
            self.benchmark_page -= 1
            self.draw_benchmarks()
        elif inside(MODEL_NEXT, x, y) and self.benchmark_page + 1 < pages_of(BENCHMARKS, MODEL_ROWS):
            self.benchmark_page += 1
            self.draw_benchmarks()

    def tap_benchmark_confirm(self, x, y):
        if self.benchmark.kind == "k5":
            if inside(BENCH_POWER_OFF, x, y):
                self.start_benchmark("--motor-power-off")
            elif inside(LAUNCH, x, y):
                self.start_benchmark("--motor-power-on")
        elif inside(LAUNCH, x, y):
            self.start_benchmark()

    def tap_benchmark_input(self, x, y):
        if self.benchmark_prompt.get("done") and inside(BENCH_DONE, x, y):
            self.reply_to_benchmark("quit")
            return
        if y >= STOP[1] or inside(BACK, x, y):
            self.request_stop()
            return
        mode = self.benchmark_prompt["mode"]
        if mode == "continue":
            if inside(BENCH_CAPTURE, x, y):
                self.reply_to_benchmark("")
            return
        for key, box in BENCH_KEYS:
            if inside(box, x, y):
                if key == "<":
                    self.benchmark_number = self.benchmark_number[:-1]
                elif len(self.benchmark_number) < 8 and (key != "." or "." not in self.benchmark_number):
                    self.benchmark_number += key
                self.draw_benchmark_number()
                return
        if inside(BENCH_NUMBER_NEXT, x, y) and self.benchmark_number not in ("", "."):
            if mode == "radius" and float(self.benchmark_number) <= 0:
                return
            self.benchmark_values.append(self.benchmark_number)
            if len(self.benchmark_values) < len(self.benchmark_labels()):
                self.benchmark_number = ""
                self.draw_benchmark_number()
            else:
                self.reply_to_benchmark(" ".join(self.benchmark_values))

    def reply_to_benchmark(self, value):
        try:
            self.process.stdin.write(value + "\n")
            self.process.stdin.flush()
        except (OSError, ValueError):
            self.request_stop()
            return
        self.benchmark_prompt = None
        self.show("benchmark_running")

    def benchmark_rows(self):
        start = self.benchmark_page * MODEL_ROWS
        return BENCHMARKS[start:start + MODEL_ROWS]

    def tap_models(self, x, y):
        for row in range(MODEL_ROWS):
            index = self.model_page * MODEL_ROWS + row
            if index < len(self.choices) and inside(model_row_box(row), x, y):
                self.select_model(self.choices[index])
                return
        if inside(MODEL_PREV, x, y) and self.model_page > 0:
            self.model_page, self.selected = self.model_page - 1, None
            self.draw_model_list()
        elif inside(MODEL_NEXT, x, y) and self.model_page + 1 < pages_of(self.choices, MODEL_ROWS):
            self.model_page, self.selected = self.model_page + 1, None
            self.draw_model_list()
        elif inside(LAUNCH, x, y) and self.selected is not None:
            if self.benchmark:
                self.start_benchmark()
            else:
                self.start_run()

    def select_model(self, choice):
        old, self.selected = self.selected, choice
        if old == choice:
            return
        for item in (old, choice):
            row = self.model_row_of(item)
            if row is not None:
                self.draw_model_row(row)
        if old is None:
            self.draw_launch()

    def tap_music(self, x, y):
        if self.tap_music_card(MUSIC_CARD_Y, x, y):
            return
        per_page = len(PLAYLIST_TILES)
        for slot, box in enumerate(PLAYLIST_TILES):
            index = self.playlist_page * per_page + slot
            if index < len(self.library) and inside(box, x, y):
                self.open_playlist(self.library[index])
                return
        if inside(PLAYLIST_PREV, x, y) and self.playlist_page > 0:
            self.playlist_page -= 1
            self.draw_playlist_grid()
        elif inside(PLAYLIST_NEXT, x, y) and self.playlist_page + 1 < pages_of(self.library, per_page):
            self.playlist_page += 1
            self.draw_playlist_grid()

    def tap_songs(self, x, y):
        tracks = self.playlist.tracks
        if inside(SHUFFLE, x, y):
            self.player.play(tracks, shuffle=True, name=self.playlist.name)
            self.music_changed()
        elif inside(SONG_TOGGLE, x, y):
            self.music_action("toggle")
        elif inside(SONG_SKIP, x, y):
            self.music_action("next")
        elif inside(SONG_PREV, x, y) and self.song_page > 0:
            self.song_page -= 1
            self.draw_song_list()
        elif inside(SONG_NEXT, x, y) and self.song_page + 1 < pages_of(tracks, SONG_ROWS):
            self.song_page += 1
            self.draw_song_list()
        else:
            for row in range(SONG_ROWS):
                index = self.song_page * SONG_ROWS + row
                if index < len(tracks) and inside(song_row_box(row), x, y):
                    self.player.play(tracks, start=index, name=self.playlist.name)
                    self.music_changed()
                    return

    def tap_music_card(self, card_y, x, y):
        for action, box in music_buttons(card_y):
            if inside(box, x, y):
                self.music_action(action)
                return True
        return False

    # Music

    def play_all(self):
        if self.library:
            everything = self.library[0]
            self.player.play(everything.tracks, shuffle=True, name=everything.name)

    def music_action(self, action):
        player = self.player
        if action == "toggle":
            if player.playing:
                player.stop()
            elif player.queue:
                player.resume()
            else:
                self.play_all()
        elif action == "next":
            if player.queue:
                player.next()
            else:
                self.play_all()
        elif action in ("down", "up"):
            player.change_volume(-VOLUME_STEP if action == "down" else VOLUME_STEP)
        self.music_changed()

    def music_changed(self):
        """Redraw only the music parts of the page that changed."""
        if self.page == "home":
            self.draw_music_tile()
        elif self.page == "music":
            self.draw_music_card(MUSIC_CARD_Y)
            self.refresh_playlist_tiles()
        elif self.page == "running":
            self.draw_music_card(RUN_MUSIC_Y)
        elif self.page == "songs":
            self.refresh_songs()

    def playing_path(self):
        player = self.player
        return player.current.path if player.playing and player.current else None

    # Pages. draw() paints a whole page and forgets what was on screen; the
    # draw_* and refresh_* helpers below repaint single rows, buttons and labels.

    def draw(self):
        self.shown = {}
        getattr(self, "draw_" + self.page)()

    def header(self, title, right=""):
        paint = self.paint
        paint.clear()
        game = self.page == "music" and self.process is not None
        paint.button(BACK, "< Game" if game else "< Back", CARD)
        score_visible = self.process is not None and self.page in ("music", "songs")
        paint.text(100, 18, 100 if score_visible else 120 if right else 164, title, TEXT, BG)
        if right:
            self.page_label(right)
        if score_visible:
            self.draw_music_score()

    def page_label(self, label):
        top = 28 if self.process is not None and self.page in ("music", "songs") else 18
        self.paint.text(220, top, 44, label, DIM, BG, align=2)

    def draw_music_score(self):
        score = self.status.score if self.status else None
        current = self.status.score_current if self.status else False
        view = (score, current)
        if view != self.shown.get("music_score"):
            text = f"{score[0]} - {score[1]}" if score else "- - -"
            self.paint.text(202, 5, 62, text, ICE if current else DIM, BG, align=2)
            self.shown["music_score"] = view

    def draw_home(self):
        paint = self.paint
        paint.clear()
        paint.big("AIR", 19, 7, SHADOW)
        paint.big("HOCKEY", 77, 7, SHADOW)
        paint.big("AIR", 16, 7, CYAN)
        paint.big("HOCKEY", 74, 7, TEXT)
        self.draw_rink()

        paint.card(*HOME_PLAY, CARD)
        paint.disc(52, 296, 16, PINK)
        paint.ring(52, 296, 16, PINK_LIGHT)
        paint.disc(52, 296, 7, PINK_LIGHT)
        paint.text(88, 274, 160, "Start a game", TEXT, CARD)
        paint.text(88, 298, 160, "Pick a model", DIM, CARD)
        self.draw_music_tile()
        paint.card(*HOME_BENCHMARKS, CARD)
        paint.ring(52, 432, 16, CYAN)
        for x, y, end_x, end_y in ((42, 439, 48, 433), (48, 433, 54, 436), (54, 436, 63, 423)):
            paint.line(x, y, end_x, end_y, CYAN)
        paint.disc(63, 423, 2, ICE)
        paint.text(88, 410, 160, "Benchmarks", TEXT, CARD)
        paint.text(88, 434, 160, "Record a run", DIM, CARD)

    def draw_benchmarks(self):
        self.benchmark = None
        self.header("Benchmarks")
        for row, entry in enumerate(self.benchmark_rows()):
            x, y, w, h = model_row_box(row)
            self.paint.card(x, y, w, h, CARD)
            self.paint.text(x + 12, y + 10, w - 24, entry.title, TEXT, CARD)
            detail = {"k1": "9+ measured positions", "k3": "300 MOVE commands",
                      "k3-jetson": f"{entry.seconds} s of play", "k4": "42 measured stops",
                      "k5": "Pico arrival schedule", "k6": "Video path and drift"}.get(
                entry.kind, f"{entry.seconds} s capture")
            self.paint.text(x + 12, y + 34, w - 24, detail, DIM, CARD)
        if self.benchmark_page:
            self.paint.button(MODEL_PREV, "Previous", CARD_HI)
        if self.benchmark_page + 1 < pages_of(BENCHMARKS, MODEL_ROWS):
            self.paint.button(MODEL_NEXT, "Next", CARD_HI)

    def draw_benchmark_confirm(self):
        self.header("Benchmarks")
        self.paint.text(16, 84, 240, self.benchmark.title, TEXT, BG, lines=2)
        if self.benchmark.kind in MOTOR_ON_KINDS:
            self.paint.text(16, 145, 240, self.benchmark.instructions, TEXT, BG, lines=5)
            if self.benchmark.kind == "k5":
                self.paint.button(BENCH_POWER_OFF, "Motor OFF - Dry run", CARD_HI)
            self.paint.button(LAUNCH, "Motor ON - Start", GREEN)
        elif self.benchmark.kind:
            self.paint.text(16, 145, 240, "Motor power OFF.", GOLD, BG)
            self.paint.text(16, 179, 240, self.benchmark.instructions, TEXT, BG, lines=5)
            self.paint.button(LAUNCH, "Power off - Start", GREEN)
        else:
            self.paint.button(LAUNCH, f"Record {self.benchmark.seconds} s", GREEN)

    def draw_benchmark_running(self):
        paint = self.paint
        paint.clear()
        paint.text(16, 24, 240, self.benchmark.title, ICE, BG)
        if self.benchmark.pick_model:
            paint.text(16, 64, 240, model_label(self.selected), DIM, BG, lines=2)
        if self.benchmark.kind in MOTOR_ON_KINDS:
            paint.text(16, 118, 240, "Keep the table clear.", GOLD, BG)
        elif self.benchmark.kind == "k3-jetson":
            paint.text(16, 118, 240, "Play the robot.", GOLD, BG)
        elif self.benchmark.kind:
            paint.text(16, 118, 240, "Motor power stays OFF", GOLD, BG)
        self.draw_benchmark_progress()
        paint.button(STOP, "Stop test" if self.benchmark.kind else "Stop robot", RED)

    def draw_benchmark_progress(self):
        started = self.benchmark_ready_at
        elapsed = None if started is None else int(monotonic() - started)
        if self.benchmark.kind == "k3":
            message = {"rest": "Moves from rest...", "replacement": "Replacing moves...",
                       "rejection": "Checking rejections..."}.get(self.benchmark_phase, "Checking Pico...")
        elif self.benchmark.kind == "k5":
            message = {"automatic": "Automatic moves...", "scheduled": "Timed moves..."}.get(
                self.benchmark_phase, "Preparing gantry...")
        elif self.benchmark.kind == "k6":
            message = {"calibrating": "Calibrating camera...", "homing": "Homing gantry...",
                       "trajectory": "Recording moves...", "analysis": "Analyzing video..."}.get(
                self.benchmark_phase, "Preparing capture...")
        elif self.benchmark.kind == "k1":
            message = {"calibrating": "Calibrating camera...", "sampling": "Averaging frames..."}.get(
                self.benchmark_phase, "Starting camera...")
        elif self.benchmark.kind == "k4":
            message = {"homing": "Homing gantry...", "moving": "Moving to next stop..."}.get(
                self.benchmark_phase, "Connecting to Pico...")
        elif self.benchmark.kind == "k3-jetson":
            if self.benchmark_phase == "analysis":
                message = "Analyzing log..."
            elif elapsed is None:
                message = "Starting robot..."
            else:
                remaining = max(0, self.benchmark.seconds - elapsed)
                message = f"Playing   {remaining} s" if remaining else "Finishing play..."
        elif self.benchmark.kind:
            if elapsed is None:
                message = "Calibrating camera..."
            elif elapsed < 5:
                message = f"Warming up   {5 - elapsed} s"
            else:
                remaining = max(0, self.benchmark.seconds + 5 - elapsed)
                message = f"Measuring   {remaining} s" if remaining else "Saving capture..."
        else:
            remaining = None if elapsed is None else max(0, self.benchmark.seconds - elapsed)
            message = ("Starting robot..." if remaining is None else
                       f"Recording   {remaining} s" if remaining else "Saving capture...")
        if message != self.shown.get("benchmark_progress"):
            self.paint.fill(16, 152, 240, LINE_H, BG)
            self.paint.text(16, 152, 240, message, TEXT, BG)
            self.shown["benchmark_progress"] = message

    def draw_benchmark_input(self):
        mode = self.benchmark_prompt["mode"]
        self.header(self.benchmark_prompt["title"])
        self.paint.text(16, 66, 240, self.benchmark_prompt["detail"], TEXT, BG, lines=3)
        if mode == "continue":
            self.paint.button(BENCH_CAPTURE, self.benchmark_prompt.get("button", "Capture"), GREEN)
        else:
            for key, box in BENCH_KEYS:
                self.paint.button(box, key, CARD_HI)
            self.draw_benchmark_number()
        if self.benchmark_prompt.get("done"):
            self.paint.button(BENCH_STOP_HALF, "Stop test", RED)
            self.paint.button(BENCH_DONE, self.benchmark_prompt["done"], CARD_HI)
        else:
            self.paint.button(STOP, "Stop test", RED)

    def benchmark_labels(self):
        """Numbers the prompt asks for, in order. A prompt may name its own with "labels"."""
        prompt = self.benchmark_prompt
        if prompt.get("labels"):
            return list(prompt["labels"])
        return ["Radius"] if prompt["mode"] == "radius" else ["X", "Y"] if prompt["mode"] == "xy" else ["Value"]

    def draw_benchmark_number(self):
        labels = self.benchmark_labels()
        index = min(len(self.benchmark_values), len(labels) - 1)
        label = labels[index]
        self.paint.fill(16, 132, 240, LINE_H, BG)
        self.paint.text(16, 132, 240, f"{label} mm  {self.benchmark_number or '_'}", TEXT, BG)
        more = index + 1 < len(labels)
        self.paint.button(BENCH_NUMBER_NEXT, f"Enter {labels[index + 1]}" if more else "Continue", GREEN)

    def draw_benchmark_saved(self):
        self.header("Capture saved")
        y = 85
        has_verdict = "passed" in self.benchmark_result
        if has_verdict:
            passed = self.benchmark_result["passed"]
            self.paint.text(16, y, 240, "Timing passed" if passed else "Timing failed",
                            GREEN if passed else RED, BG)
            y += 35
        for metric in self.benchmark_result.get("metrics", []):
            if metric:
                self.paint.text(16, y, 240, metric, TEXT, BG)
                y += 25
        capture_y = y + 16 if y > 85 else y
        if has_verdict:
            capture_y = max(226, y + 5)
        self.paint.text(16, capture_y, 240, self.saved_capture, DIM, BG, lines=4)
        self.paint.button(LAUNCH, "Benchmarks", CARD_HI)

    def draw_rink(self):
        paint = self.paint
        paint.card(36, 136, 200, 112, EDGE, r=14)
        paint.card(38, 138, 196, 108, RINK, r=12)
        paint.line(136, 139, 136, 244, EDGE)
        paint.ring(136, 192, 22, EDGE)
        paint.fill(38, 176, 4, 32, GOLD)
        paint.fill(230, 176, 4, 32, GOLD)
        for y0, y1 in ((202, 208), (212, 212), (222, 216)):
            paint.line(116, y0, 140, y1, DIM)
        paint.disc(78, 196, 13, PINK)
        paint.disc(78, 196, 6, PINK_LIGHT)
        paint.disc(196, 176, 13, CYAN)
        paint.disc(196, 176, 6, ICE)
        paint.disc(150, 212, 7, GOLD)

    def draw_music_tile(self):
        paint, player = self.paint, self.player
        x, y, w, h = HOME_MUSIC
        track = player.current
        if player.error:
            view = (player.error, GOLD)
        elif player.playing and track:
            view = (track.title, DIM)
        else:
            view = ("Pick songs", DIM)
        shown = self.shown.get("tile")
        if shown is None:
            paint.card(x, y, w, h, CARD)
            for cx in (46, 70):
                paint.disc(cx, y + 35, 6, GOLD)
                paint.fill(cx + 3, y + 17, 3, 18, GOLD)
            paint.fill(49, y + 17, 28, 5, GOLD)
            paint.text(88, y + 8, 160, "Music", TEXT, CARD)
        if view != shown:
            detail, color = view
            paint.fill(88, y + 32, 160, LINE_H, CARD)
            paint.text(88, y + 32, 160, detail, color, CARD)
        self.shown["tile"] = view

    def draw_music_card(self, y):
        """The now-playing card. Repaints only the labels and buttons that changed."""
        paint, player = self.paint, self.player
        track = player.current
        state = "Playing" if player.playing else "Stopped" if track else "Music off"
        volume = player.volume()
        if player.error:
            song = (player.error, "", GOLD)
        elif track:
            song = (track.title, track.artist, TEXT)
        else:
            song = ("Tap Play for all songs", "", TEXT)
        view = (state, volume, song, player.playing)
        shown = self.shown.get("card")
        if shown is None:
            paint.card(8, y, 256, 150, CARD)
            for action, box in music_buttons(y)[1:]:
                paint.button(box, {"next": "Next", "down": "Vol-", "up": "Vol+"}[action], CARD_HI, r=6)
            shown = (None, -1, None, None)
        if state != shown[0]:
            paint.text(20, y + 8, 130, state, DIM, CARD)
        if volume != shown[1]:
            if volume is None:
                paint.fill(150, y + 8, 104, LINE_H, CARD)
            else:
                paint.text(150, y + 8, 104, f"Vol {volume}%", DIM, CARD, align=2)
        if song != shown[2]:
            title, artist, color = song
            paint.fill(20, y + 32, 232, 3 * LINE_H + 2, CARD)
            paint.text(20, y + 32, 232, title, color, CARD, lines=2)
            if self.page != "running":
                paint.text(20, y + 74, 232, artist, DIM, CARD)
        if player.playing != shown[3]:
            box = music_buttons(y)[0][1]
            paint.button(box, "Stop" if player.playing else "Play", RED if player.playing else GREEN, r=6)
        self.shown["card"] = view

    def draw_models(self):
        pages = pages_of(self.choices, MODEL_ROWS)
        self.header("Models", f"{self.model_page + 1}/{pages}" if pages > 1 else "")
        self.draw_model_list(clear=False)
        if not self.choices:
            self.paint.text(16, 72, 240, "No RL models found", DIM, BG)

    def draw_model_list(self, clear=True):
        """Rows, page buttons and Launch; the header stays."""
        paint = self.paint
        pages = pages_of(self.choices, MODEL_ROWS)
        if clear:
            paint.fill(0, MODEL_TOP, WIDTH, LAUNCH[1] - MODEL_TOP, BG)
            if pages > 1:
                self.page_label(f"{self.model_page + 1}/{pages}")
        for row in range(len(self.choices[self.model_page * MODEL_ROWS:][:MODEL_ROWS])):
            self.draw_model_row(row)
        if self.model_page > 0:
            paint.button(MODEL_PREV, "< Prev", CARD)
        if self.model_page + 1 < pages:
            paint.button(MODEL_NEXT, "Next >", CARD)
        self.draw_launch()

    def model_row_of(self, choice):
        if choice is None:
            return None
        page, row = divmod(self.choices.index(choice), MODEL_ROWS)
        return row if page == self.model_page else None

    def draw_model_row(self, row):
        paint = self.paint
        choice = self.choices[self.model_page * MODEL_ROWS + row]
        x, y, w, h = model_row_box(row)
        chosen = choice == self.selected
        color = CARD_HI if chosen else CARD
        paint.card(x, y, w, h, color)
        if chosen:
            paint.fill(14, y + 14, 4, h - 28, PINK)
        label = model_label(choice)
        rows = len(paint.wrap(label, 228, 3))
        paint.text(24, y + (h - rows * LINE_H) // 2, 228, label, TEXT, color, lines=3)

    def draw_launch(self):
        if self.selected is None:
            self.paint.button(LAUNCH, "Tap a model first", CARD, DIM)
        else:
            label = "Start game"
            if self.benchmark:
                label = f"Record {self.benchmark.seconds} s"
            self.paint.button(LAUNCH, label, GREEN)

    def draw_music(self):
        paint = self.paint
        pages = pages_of(self.library, len(PLAYLIST_TILES))
        self.header("Music", f"{self.playlist_page + 1}/{pages}" if pages > 1 else "")
        self.draw_music_card(MUSIC_CARD_Y)
        if not self.library:
            paint.text(16, 240, 240, f"No songs in {self.args.music}", DIM, BG, lines=4)
            return
        paint.text(16, 214, 240, "Playlists", DIM, BG)
        self.draw_playlist_grid(clear=False)

    def draw_playlist_grid(self, clear=True):
        paint = self.paint
        per_page = len(PLAYLIST_TILES)
        pages = pages_of(self.library, per_page)
        if clear:
            top = PLAYLIST_TILES[0][1]
            paint.fill(0, top, WIDTH, HEIGHT - top, BG)
            if pages > 1:
                self.page_label(f"{self.playlist_page + 1}/{pages}")
        for slot in range(len(self.library[self.playlist_page * per_page:][:per_page])):
            self.draw_playlist_tile(slot)
        if self.playlist_page > 0:
            paint.button(PLAYLIST_PREV, "< Prev", CARD)
        if self.playlist_page + 1 < pages:
            paint.button(PLAYLIST_NEXT, "Next >", CARD)
        self.shown["tiles"] = self.player.name if self.player.playing else None

    def draw_playlist_tile(self, slot):
        paint = self.paint
        index = self.playlist_page * len(PLAYLIST_TILES) + slot
        playlist = self.library[index]
        x, y, w, h = PLAYLIST_TILES[slot]
        color = CARD_HI if self.player.playing and self.player.name == playlist.name else CARD
        paint.card(x, y, w, h, color)
        paint.fill(x + 12, y + 6, w - 24, 3, ACCENTS[index % len(ACCENTS)])
        paint.text(x, y + 14, w, playlist.name, TEXT, color, align=1)
        count = len(playlist.tracks)
        paint.text(x, y + 34, w, f"{count} song{'s' if count != 1 else ''}", DIM, color, align=1)

    def refresh_playlist_tiles(self):
        if "tiles" not in self.shown:
            return
        playing = self.player.name if self.player.playing else None
        if playing == self.shown["tiles"]:
            return
        per_page = len(PLAYLIST_TILES)
        start = self.playlist_page * per_page
        for slot, playlist in enumerate(self.library[start:start + per_page]):
            if playlist.name in (playing, self.shown["tiles"]):
                self.draw_playlist_tile(slot)
        self.shown["tiles"] = playing

    def draw_songs(self):
        paint = self.paint
        tracks = self.playlist.tracks
        pages = pages_of(tracks, SONG_ROWS)
        self.header(self.playlist.name, f"{self.song_page + 1}/{pages}" if pages > 1 else "")
        self.draw_shuffle()
        self.draw_song_list(clear=False)
        paint.button(SONG_SKIP, "Next song", CARD_HI)
        self.draw_song_toggle()

    def draw_shuffle(self):
        error = self.player.error
        if self.shown.get("shuffle_error") == error:
            return
        if error:
            x, y, w, h = SHUFFLE
            self.paint.card(x, y, w, h, RED)
            self.paint.box_text((x, y + 2, w, LINE_H), error, TEXT, RED, inset=6)
            self.paint.box_text((x, y + 2 + LINE_H, w, LINE_H), "Tap to retry", TEXT, RED)
        else:
            self.paint.button(SHUFFLE, f"Shuffle {len(self.playlist.tracks)} songs", GOLD, BG)
        self.shown["shuffle_error"] = error

    def draw_song_list(self, clear=True):
        paint = self.paint
        tracks = self.playlist.tracks
        pages = pages_of(tracks, SONG_ROWS)
        if clear:
            paint.fill(0, SONG_TOP, WIDTH, SONG_TOGGLE[1] - SONG_TOP, BG)
            if pages > 1:
                self.page_label(f"{self.song_page + 1}/{pages}")
        for row in range(len(tracks[self.song_page * SONG_ROWS:][:SONG_ROWS])):
            self.draw_song_row(row)
        if self.song_page > 0:
            paint.button(SONG_PREV, "< Prev", CARD)
        if self.song_page + 1 < pages:
            paint.button(SONG_NEXT, "Next >", CARD)
        self.shown["song"] = self.playing_path()

    def draw_song_row(self, row):
        paint = self.paint
        track = self.playlist.tracks[self.song_page * SONG_ROWS + row]
        x, y, w, h = song_row_box(row)
        playing = track.path == self.playing_path()
        color = CARD_HI if playing else CARD
        paint.card(x, y, w, h, color)
        paint.text(20, y + 5, 232, ("> " if playing else "") + track.title, TEXT, color)
        paint.text(20, y + 26, 232, track.artist, DIM, color)

    def draw_song_toggle(self):
        playing = self.player.playing
        self.paint.button(SONG_TOGGLE, "Stop" if playing else "Play", RED if playing else GREEN)
        self.shown["toggle"] = playing

    def refresh_songs(self):
        self.draw_shuffle()
        current = self.playing_path()
        if current != self.shown.get("song"):
            start = self.song_page * SONG_ROWS
            visible = [track.path for track in self.playlist.tracks[start:start + SONG_ROWS]]
            for path in (self.shown.get("song"), current):
                if path is not None and path in visible:
                    self.draw_song_row(visible.index(path))
            self.shown["song"] = current
        if self.player.playing != self.shown.get("toggle"):
            self.draw_song_toggle()

    def draw_running(self):
        paint = self.paint
        paint.clear()
        self.draw_running_score()
        self.draw_running_model()
        self.draw_reset_score()
        self.draw_music_card(RUN_MUSIC_Y)
        paint.button(RUN_MUSIC_MENU, "Playlists >", CARD_HI)
        self.draw_rehome(RUN_REHOME)
        paint.button(STOP, "Stop robot", RED)

    def draw_running_model(self):
        warning = self.status.camera_warning
        view = (self.running_name, warning)
        if view != self.shown.get("running_model"):
            box = RUN_MODEL
            if warning:
                # Two lines, so a wider font wraps instead of cutting it off.
                self.paint.button(box, "Camera feed lost", GOLD, BG, lines=2)
            else:
                self.paint.card(*box, CARD)
                self.paint.box_text(box, self.running_name, DIM, CARD, lines=2, inset=10)
            self.shown["running_model"] = view

    def draw_rehome(self, box):
        busy = self.status.rehoming
        enabled = self.status.can_rehome and not busy and not self.status.final_score
        view = (box, busy, enabled)
        if self.shown.get("rehome") != view:
            self.paint.button(box, "Homing..." if busy else "Re-home",
                              GOLD if enabled else CARD, BG if enabled else DIM)
            self.shown["rehome"] = view

    def draw_reset_score(self):
        now = monotonic()
        status = self.status
        if self.reset_armed_until is not None and now >= self.reset_armed_until:
            self.reset_armed_until = None
        if not status.score_resetting:
            self.reset_sent_at = None
        elif self.reset_sent_at is None:
            self.reset_sent_at = now  # the runner started an automatic reset
        elif now - self.reset_sent_at >= RESET_WAIT_S:
            status.score_resetting = False
            status.score_reset_failed = True
            self.reset_sent_at = None
        if status.score_resetting:
            view = ("Resetting...", CARD, DIM)
        elif not self.can_reset_score():
            view = ("Reset score", CARD, DIM)
        elif self.reset_armed_until is not None:
            view = ("Tap to confirm", GOLD, BG)
        elif status.score_reset_failed:
            view = ("Reset failed", RED, TEXT)
        else:
            view = ("Reset score", CARD_HI, TEXT)
        if self.shown.get("reset_score") != view:
            label, color, fg = view
            self.paint.button(RUN_RESET_SCORE, label, color, fg, lines=2)
            self.shown["reset_score"] = view

    def draw_score(self, box, title, score, scale):
        paint = self.paint
        x, y, w, h = box
        paint.card(x, y, w, h, CARD)
        paint.text(x, y + 7, w, title, DIM, CARD, align=1)
        paint.line(x + w // 2, y + 35, x + w // 2, y + h - 13, EDGE)
        for index, (side, color) in enumerate((("Robot", CYAN), ("You", PINK_LIGHT))):
            left = x + index * w // 2
            paint.text(left, y + 30, w // 2, side, color, CARD, align=1)
            paint.big(str(score[index]) if score else "-", y + 56, scale, color, center=left + w // 4)

    def draw_running_score(self):
        score = self.status.score
        if self.status.final_score:
            title, score = "Stopping robot", self.status.final_score
        elif self.status.score_current:
            title = "Live score"
        elif self.status.score_state == "offline":
            title = "Scoreboard off"
        elif self.status.score_state in ("fault", "uncalibrated"):
            title = "Scoreboard error"
        elif self.status.score_state in SYNCING_STATES:
            title = "Syncing score"
        elif score:
            title = "Last score"
        else:
            title = "Waiting for score"
        view = (title, score)
        if view != self.shown.get("score"):
            self.draw_score(LIVE_SCORE, title, score, 5)
            self.shown["score"] = view

    def draw_finished(self):
        paint = self.paint
        score = self.status.final_score
        paint.clear()
        won = score[1] == 9
        paint.button((8, 10, 256, 62), "You win!" if won else "Robot wins!", GOLD if won else CYAN, BG)
        self.draw_score(FINAL_SCORE, "Final score", score, 10)
        paint.box_text((12, 252, 248, 54), self.running_name, DIM, BG, lines=2, inset=10)
        paint.button(PLAY_AGAIN, "Play again", GREEN)
        paint.button(WIN_MENU, "Menu", CARD_HI)

    def draw_stopping(self):
        paint = self.paint
        paint.clear()
        paint.button((8, 10, 256, 48), "Stopping", GOLD, BG)
        paint.card(8, 68, 256, 120, CARD)
        paint.box_text((8, 68, 256, 120), "Waiting for runner cleanup", TEXT, CARD, lines=3)

    def draw_error(self):
        paint = self.paint
        paint.clear()
        paint.button((8, 10, 256, 48), self.error_title, RED)
        score = self.status.score if self.status else None
        paint.card(8, 68, 256, 202 if score else 318, CARD)
        paint.text(20, 80, 232, self.error_detail, TEXT, CARD, lines=9 if score else 14)
        if score:
            self.draw_score((8, 280, 256, 104), "Last score", score, 5)
        if self.process is not None and self.status.paused and self.status.can_rehome:
            paint.button(PAUSED_STOP, "Stop robot", RED)
            self.draw_rehome(PAUSED_REHOME)
        else:
            paint.button(STOP, "Tap to acknowledge", CARD_HI)


def font_test(connection, font):
    """Show how many characters of the panel font fit across the screen."""
    send(connection, "vis 255,0")
    send(connection, f"cls {BG}")
    for y, sample in ((40, "1234567890" * 5), (80, "M" * 50), (120, "i" * 60)):
        send(connection, f'xstr 0,{y},{WIDTH},{LINE_H},{font},{TEXT},{BG},0,1,1,"{sample}"')
    for x in range(0, WIDTH, 10):
        send(connection, f"fill {x},{62},1,{10 if x % 50 == 0 else 5},{GOLD}")
    print("Count the digits on the top row: the last one fully visible, e.g. ...1234 is 34.\n"
          f"Character width = {WIDTH} / count. The M and i rows show whether the font is fixed width.")


def main():
    import serial

    repo = Path(__file__).resolve().parent.parent
    local_launcher = repo / "refactor/run_continuous.sh"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("port", help="touchscreen serial port")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--models", type=Path, default=Path.home() / "models")
    parser.add_argument("--launcher", type=Path,
                        default=local_launcher if local_launcher.is_file()
                        else Path.home() / "refactor/run_continuous.sh")
    parser.add_argument("--benchmark-root", type=Path, default=BENCHMARK_ROOT)
    parser.add_argument("--music", type=Path, default=DEFAULT_MUSIC, help="music folder (default: ~/hockey_music)")
    parser.add_argument("--audio-card", default="Audio", help="ALSA card name of the speakers (default: Audio)")
    parser.add_argument("--mixer", default="PCM", help="amixer control for volume (default: PCM)")
    parser.add_argument("--autoplay", action="store_true", help="shuffle every song at startup")
    parser.add_argument("--volume", type=int, default=15, help="speaker volume in percent at startup (default: 15)")
    parser.add_argument("--font", type=int, default=0, help="panel's built-in 20 px or smaller font ID")
    parser.add_argument("--char-width", type=int, default=9,
                        help="pixels per character of the panel font, for wrapping text (default: 9, measured)")
    parser.add_argument("--font-test", action="store_true", help="draw a ruler to measure --char-width, then exit")
    parser.add_argument("--demo", action="store_true", help="simulate a launch and fault without hardware motion")
    args = parser.parse_args()
    args.launcher = args.launcher.resolve()
    args.models = args.models.resolve()
    if not (args.demo or args.font_test) and not args.launcher.is_file():
        parser.error(f"launcher not found: {args.launcher}")
    if args.baud <= 0 or not 0 <= args.font <= 255 or args.char_width <= 0:
        parser.error("baud and char width must be positive and font must be between 0 and 255")

    try:
        with serial.Serial(args.port, args.baud, timeout=0.1, write_timeout=1) as connection:
            if args.font_test:
                font_test(connection, args.font)
            else:
                App(connection, args).run()
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

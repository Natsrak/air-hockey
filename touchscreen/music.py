"""Folder playback and ALSA controls for the touchscreen."""

from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
from threading import Event, Thread


class Music:
    ROWS = 4

    def __init__(self, root):
        self.root = self.folder = Path(root)
        self.entries = []
        self.page = 0
        self.folder_error = ""
        self.playback = "Stopped"
        self.volume = "Volume unknown"
        self.commands = Queue()
        self.updates = Queue()
        self.closing = Event()
        self.worker = Thread(target=self.run)
        self.worker.start()

    def browse(self, folder):
        self.folder = folder
        self.page = 0
        self.entries = []
        self.folder_error = ""
        try:
            self.entries = sorted(
                (entry for entry in folder.iterdir() if not entry.is_symlink()
                 and (entry.is_dir() or (entry.suffix.lower() == ".mp3" and entry.is_file()))),
                key=lambda entry: (entry.name.casefold(), entry.name),
            )
        except OSError as error:
            print(f"Cannot browse music: {error}", file=sys.stderr, flush=True)
            self.folder_error = "Folder unavailable"

    def update(self):
        changed = False
        while True:
            try:
                field, value = self.updates.get_nowait()
            except Empty:
                return changed
            if getattr(self, field) != value:
                setattr(self, field, value)
                changed = True

    def tap(self, x, y):
        if 130 <= y < 314:
            row = (y - 130) // 46
            index = self.page * self.ROWS + row
            if index >= len(self.entries):
                return False
            entry = self.entries[index]
            if entry.is_dir():
                self.browse(entry)
            else:
                tracks = [path for path in self.entries if not path.is_dir()]
                self.commands.put(("play", (tracks, tracks.index(entry))))
                return False
        elif 316 <= y < 354:
            if x < 90 and self.folder != self.root:
                self.browse(self.folder.parent)
            elif 90 <= x < 181 and self.page:
                self.page -= 1
            elif x >= 181 and (self.page + 1) * self.ROWS < len(self.entries):
                self.page += 1
            else:
                return False
        elif 356 <= y < 396:
            self.commands.put(("stop", None))
            return False
        elif 438 <= y < 480:
            setting = "5%+" if x < 90 else "5%-" if x < 181 else "unmute"
            self.commands.put(("mixer", setting))
            return False
        else:
            return False
        return True

    def close(self):
        self.closing.set()
        self.worker.join()

    def run(self):
        player = None
        tracks = []
        index = 0
        try:
            while not self.closing.is_set():
                try:
                    action, value = self.commands.get(timeout=0.1)
                except Empty:
                    action, value = None, None

                if self.closing.is_set():
                    break
                if action == "mixer":
                    self.read_mixer(value)
                if action in ("play", "stop"):
                    self.stop_player(player)
                    player = None
                    if action == "play":
                        tracks, index = value
                    else:
                        tracks = []
                        self.updates.put(("playback", "Stopped"))

                if player is not None:
                    code = player.poll()
                    if code is None:
                        continue
                    player = None
                    if code:
                        self.playback_error(f"GStreamer exited with status {code}")
                        tracks = []
                    else:
                        index = (index + 1) % len(tracks)

                if tracks and not self.closing.is_set():
                    track = tracks[index]
                    try:
                        player = subprocess.Popen([
                            "gst-launch-1.0", "-q", "playbin", "uri=" + track.as_uri(),
                            "audio-sink=alsasink device=plughw:CARD=Audio,DEV=0",
                        ], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
                    except (OSError, ValueError) as error:
                        self.playback_error(error)
                        tracks = []
                    else:
                        self.updates.put(("playback", track.name))
        finally:
            self.stop_player(player)

    @staticmethod
    def stop_player(player):
        if player is None or player.poll() is not None:
            return
        player.terminate()
        try:
            player.wait(timeout=1)
        except subprocess.TimeoutExpired:
            player.kill()
            player.wait()

    def playback_error(self, error):
        print(f"Music playback failed: {error}", file=sys.stderr, flush=True)
        self.updates.put(("playback", "Playback failed"))

    def read_mixer(self, setting):
        try:
            if setting is not None:
                subprocess.run(["amixer", "-c", "Audio", "sset", "PCM", setting],
                               check=True, timeout=2, stdout=subprocess.DEVNULL)
            result = subprocess.run(["amixer", "-c", "Audio", "sget", "PCM"],
                                    check=True, timeout=2, stdout=subprocess.PIPE,
                                    universal_newlines=True)
            levels = list(dict.fromkeys(re.findall(r"\[(\d+%)\]", result.stdout)))
            if not levels:
                raise ValueError("PCM level missing")
            label = "Volume " + "/".join(levels)
            if "[off]" in result.stdout and "[on]" not in result.stdout:
                label += " muted"
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            print(f"Mixer unavailable: {error}", file=sys.stderr, flush=True)
            label = "Volume unavailable"
        self.updates.put(("volume", label))

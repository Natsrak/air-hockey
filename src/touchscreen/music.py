"""Folder playback and ALSA controls for the touchscreen."""

from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
from threading import Event, Thread


class Music:
    """MP3 folder browser for the touchscreen, with a background GStreamer playback thread."""
    ROWS = 4

    def __init__(self, root):
        """Start at the music root folder and launch the playback worker."""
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
        """List a folder's subfolders and MP3s (no symlinks), sorted by name."""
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
        """Apply status updates from the worker; return True if anything shown changed."""
        changed = False
        # Drain every pending update without blocking.
        while True:
            try:
                field, value = self.updates.get_nowait()
            except Empty:
                return changed
            if getattr(self, field) != value:  # only real changes trigger a redraw
                setattr(self, field, value)
                changed = True

    def tap(self, x, y):
        """Handle a tap on the music screen; return True if the screen needs a redraw."""
        # Screen bands: file list, navigation, stop, volume.
        if 130 <= y < 314:
            row = (y - 130) // 46
            index = self.page * self.ROWS + row
            if index >= len(self.entries):  # tapped an empty row
                return False
            entry = self.entries[index]
            # Folders open; tracks play the folder from this track on.
            if entry.is_dir():
                self.browse(entry)
            else:
                tracks = [path for path in self.entries if not path.is_dir()]
                self.commands.put(("play", (tracks, tracks.index(entry))))
                return False
        elif 316 <= y < 354:
            # Up a folder, previous page, or next page.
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
        """Stop the playback worker and wait for it to exit."""
        self.closing.set()
        self.worker.join()

    def run(self):
        """Worker loop: handle play/stop/mixer commands and advance through the folder."""
        player = None
        tracks = []
        index = 0
        try:
            # Wake every 100 ms to check commands and the player.
            while not self.closing.is_set():
                try:
                    action, value = self.commands.get(timeout=0.1)
                except Empty:
                    action, value = None, None

                if self.closing.is_set():  # shutting down
                    break
                if action == "mixer":  # volume button or a level refresh
                    self.read_mixer(value)
                # Play and stop both end the current track first.
                if action in ("play", "stop"):
                    self.stop_player(player)
                    player = None
                    if action == "play":  # new track list and starting index
                        tracks, index = value
                    else:
                        tracks = []
                        self.updates.put(("playback", "Stopped"))

                # A finished track advances (wrapping); a failure stops playback.
                if player is not None:
                    code = player.poll()
                    if code is None:  # still playing
                        continue
                    player = None
                    if code:  # GStreamer error
                        self.playback_error(f"GStreamer exited with status {code}")
                        tracks = []
                    else:
                        index = (index + 1) % len(tracks)

                # Start the current track through the USB audio card.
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
        """Terminate a running player, killing it if it ignores SIGTERM for 1 s."""
        if player is None or player.poll() is not None:  # nothing running
            return
        player.terminate()
        try:
            player.wait(timeout=1)
        except subprocess.TimeoutExpired:
            player.kill()
            player.wait()

    def playback_error(self, error):
        """Log a playback failure and show it on screen."""
        print(f"Music playback failed: {error}", file=sys.stderr, flush=True)
        self.updates.put(("playback", "Playback failed"))

    def read_mixer(self, setting):
        """Optionally change the PCM volume, then read back the level label to display."""
        try:
            if setting is not None:  # apply a volume change first
                subprocess.run(["amixer", "-c", "Audio", "sset", "PCM", setting],
                               check=True, timeout=2, stdout=subprocess.DEVNULL)
            result = subprocess.run(["amixer", "-c", "Audio", "sget", "PCM"],
                                    check=True, timeout=2, stdout=subprocess.PIPE,
                                    universal_newlines=True)
            levels = list(dict.fromkeys(re.findall(r"\[(\d+%)\]", result.stdout)))
            if not levels:  # unexpected amixer output
                raise ValueError("PCM level missing")
            label = "Volume " + "/".join(levels)
            if "[off]" in result.stdout and "[on]" not in result.stdout:  # all channels muted
                label += " muted"
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            print(f"Mixer unavailable: {error}", file=sys.stderr, flush=True)
            label = "Volume unavailable"
        self.updates.put(("volume", label))

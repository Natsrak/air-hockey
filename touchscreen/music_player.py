"""Music library and player for the Jetson's USB speakers.

Each subfolder of the music folder is a playlist. Songs play one at a time through
gst-launch-1.0, which is already on the Jetson. Volume goes through amixer.

Check the songs from an SSH session before using the touchscreen:

    python3 music_player.py --list
    python3 music_player.py --check      # plays 3 s of every song
    python3 music_player.py --play 4     # plays song 4 from the list
"""

import argparse
import os
import random
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import NamedTuple

AUDIO_SUFFIXES = {".mp3", ".m4a", ".ogg", ".flac", ".wav"}
DEFAULT_MUSIC = Path.home() / "hockey_music"
# A bracketed or parenthesized filename part with one of these words is video-site
# noise, e.g. "[NCS Release]" or "(Official Audio)", and is left off the display title.
NOISE = re.compile(r"\s*[\(\[][^\)\]]*\b(official|lyrics?|audio|video|hd|ncs|release)\b[^\)\]]*[\)\]]",
                   re.IGNORECASE)
# A song that exits this soon with an error counts as a playback failure.
QUICK_FAILURE_S = 3.0
MAX_FAILURES = 3


class Track(NamedTuple):
    path: Path
    title: str
    artist: str


class Playlist(NamedTuple):
    name: str
    tracks: tuple


def ascii_text(text):
    """Return text the panel's ASCII font can draw, e.g. Buble for Bublé."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.encode("ascii", "replace").decode("ascii")


def parse_name(stem):
    """Split an "Artist - Title (noise)" file name into a display title and artist."""
    text = " ".join(ascii_text(NOISE.sub("", stem)).split())
    artist, separator, title = text.partition(" - ")
    if not separator or not title.strip():
        return text or stem, ""
    return title.strip(), artist.strip()


def playlist_name(folder):
    # "Arcade (Eric Skiff Resistor Anthems)" shows as "Arcade" on the small tiles.
    name = " ".join(ascii_text(re.sub(r"\s*\(.*?\)", "", folder)).split())
    return name or ascii_text(folder)


def _tracks(paths):
    tracks = []
    for path in paths:
        title, artist = parse_name(path.stem)
        tracks.append(Track(path, title, artist))
    return tuple(sorted(tracks, key=lambda t: (t.title.casefold(), t.artist.casefold(), str(t.path))))


def load_library(root):
    """Return "All songs" followed by one playlist per subfolder, plus "Other" for loose files."""
    root = Path(root)
    try:
        entries = sorted(root.iterdir(), key=lambda p: p.name.casefold())
    except OSError as error:
        print(f"Cannot list music: {error}", file=sys.stderr)
        return []

    def audio(paths):
        return [p for p in paths if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES]

    playlists = []
    for folder in (p for p in entries if p.is_dir()):
        tracks = _tracks(audio(folder.rglob("*")))
        if tracks:
            playlists.append(Playlist(playlist_name(folder.name), tracks))
    loose = _tracks(audio(entries))
    if loose:
        playlists.append(Playlist("Other", loose))
    if not playlists:
        return []
    everything = _tracks(track.path for playlist in playlists for track in playlist.tracks)
    return [Playlist("All songs", everything)] + playlists


class Player:
    """Plays a queue of tracks, one gst-launch-1.0 process per song, looping at the end."""

    def __init__(self, card="Audio", mixer="PCM", spawn=subprocess.Popen, run=subprocess.run,
                 clock=time.monotonic):
        self.card = card
        self.mixer = mixer
        self.spawn = spawn
        self.run = run
        self.clock = clock
        self.queue = []
        self.index = 0
        self.name = ""
        self.shuffle = False
        self.process = None
        self.started = 0.0
        self.failures = 0
        self.error = ""
        self._volume = None

    @property
    def playing(self):
        return self.process is not None

    @property
    def current(self):
        return self.queue[self.index] if self.queue else None

    def command(self, track):
        # playbin takes a percent-encoded URI, so spaces, apostrophes and brackets in file
        # names never reach gst-launch's pipeline parser. flags=2 plays audio only, which
        # skips album art in the MP3 tags.
        sink = f"alsasink device=plughw:CARD={self.card},DEV=0"
        return ["gst-launch-1.0", "-q", "playbin", f"uri={track.path.resolve().as_uri()}",
                "flags=2", f"audio-sink={sink}"]

    def play(self, tracks, start=0, shuffle=False, name=""):
        tracks = list(tracks)
        if not tracks:
            return
        # The speakers take one stream at a time: a second song fails while the first
        # still holds the device, and the first would keep playing out of reach.
        self.stop()
        if shuffle:
            first = tracks.pop(start) if start else None
            random.shuffle(tracks)
            if first is not None:
                tracks.insert(0, first)
            start = 0
        self.queue, self.index, self.name, self.shuffle = tracks, start % len(tracks), name, shuffle
        self.failures = 0
        self._start()

    def resume(self):
        if self.queue and self.process is None:
            self.failures = 0
            self._start()

    def stop(self):
        process, self.process = self.process, None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    def next(self):
        if self.queue:
            self.stop()
            self._advance()
            self._start()

    def poll(self):
        """Start the next song when one ends. Returns True when the display needs an update."""
        if self.process is None:
            return False
        code = self.process.poll()
        if code is None:
            return False
        self.process = None
        if code != 0 and self.clock() - self.started < QUICK_FAILURE_S:
            self.failures += 1
            if self.failures >= min(MAX_FAILURES, len(self.queue)):
                self.error = "Audio failed. Check the speaker USB."
                print(f"Music stopped after {self.failures} failed songs (exit {code})", file=sys.stderr)
                return True
        else:
            self.failures = 0
        self._advance()
        self._start()
        return True

    def _advance(self):
        self.index += 1
        if self.index >= len(self.queue):
            self.index = 0
            if self.shuffle:
                random.shuffle(self.queue)

    def _start(self):
        track = self.current
        self.error = ""
        try:
            self.process = self.spawn(self.command(track), stdin=subprocess.DEVNULL,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      start_new_session=True)
        except OSError as error:
            self.process = None
            self.error = "gst-launch-1.0 not found" if isinstance(error, FileNotFoundError) else str(error)
            print(f"Cannot play {track.path.name}: {error}", file=sys.stderr)
            return
        self.started = self.clock()
        print(f"Playing {track.path.name}", flush=True)

    def _amixer(self, *arguments):
        try:
            result = self.run(["amixer", "-c", self.card] + list(arguments), stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, universal_newlines=True, timeout=2)
        except (OSError, subprocess.SubprocessError) as error:
            print(f"amixer failed: {error}", file=sys.stderr)
            return None
        match = re.search(r"\[(\d+)%\]", result.stdout or "")
        return int(match.group(1)) if match else None

    def volume(self):
        """Mixer level in percent, or None if amixer can't read it."""
        if self._volume is None:
            self._volume = self._amixer("sget", self.mixer)
        return self._volume

    def set_volume(self, percent):
        target = max(0, min(100, int(percent)))
        level = self._amixer("sset", self.mixer, f"{target}%")
        self._volume = target if level is None else level
        return self._volume

    def change_volume(self, delta):
        current = self.volume()
        return self.set_volume((50 if current is None else current) + delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--music", type=Path, default=DEFAULT_MUSIC, help="music folder (default: ~/hockey_music)")
    parser.add_argument("--audio-card", default="Audio", help="ALSA card name (default: Audio)")
    parser.add_argument("--list", action="store_true", help="list playlists and songs")
    parser.add_argument("--check", action="store_true", help="play 3 s of every song and report failures")
    parser.add_argument("--play", type=int, metavar="N", help="play song N from --list until it ends")
    args = parser.parse_args()

    library = load_library(args.music)
    if not library:
        print(f"No songs found in {args.music}", file=sys.stderr)
        return 1
    songs = library[0].tracks
    if args.list or not (args.check or args.play):
        for playlist in library[1:]:
            print(f"{playlist.name} ({len(playlist.tracks)} songs)")
        print()
        for number, track in enumerate(songs, 1):
            print(f"{number:3}  {track.title}  |  {track.artist}  |  {track.path.name}")
        return 0

    player = Player(args.audio_card)
    try:
        if args.play:
            if not 1 <= args.play <= len(songs):
                parser.error(f"--play must be between 1 and {len(songs)}")
            player.play(songs, args.play - 1)
            while player.process is not None and player.process.poll() is None:
                time.sleep(0.2)
            return 0 if player.process and player.process.returncode == 0 else 1
        failed = 0
        for number, track in enumerate(songs, 1):
            player.play([track])
            time.sleep(3)
            code = player.process.poll() if player.process else -1
            ok = player.process is not None and code in (None, 0)
            failed += not ok
            print(f"{'OK  ' if ok else 'FAIL'} {number:3}  {track.path.name}"
                  + ("" if ok else f"  ({player.error or f'exit {code}'})"), flush=True)
            player.stop()
        print(f"\n{len(songs) - failed}/{len(songs)} songs played")
        return 1 if failed else 0
    except KeyboardInterrupt:
        return 0
    finally:
        player.stop()


if __name__ == "__main__":
    sys.exit(main())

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
import tempfile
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
MAX_FAILURES = 3
BUSY_RETRY_S = 0.5
ERROR_TAIL_BYTES = 8192
BUSY_DEVICE_ERRORS = ("device or resource busy", "device is busy", "device busy",
                      "device is being used by another application")
OUTPUT_DEVICE_ERRORS = ("alsasink", "audio device", "playback open error", "cannot find card",
                        "unknown pcm")
# Every ALSA program runs the PulseAudio hook in alsa.conf.d/pulse.conf, which connects
# to PulseAudio. The boot service has no desktop session, so libpulse can't find the
# desktop's daemon and starts a second one. That daemon takes the USB speakers for
# several seconds, and the song that started it fails as busy. Songs play straight to
# plughw, so gst-launch gets a client config with autospawn turned off.
PULSE_CLIENT_CONFIG = "autospawn = no\n"


def pulse_client_config():
    """Path of a PulseAudio client config with autospawn off, or None if it can't be written."""
    path = Path(tempfile.gettempdir()) / "hockey-music-pulse-client.conf"
    try:
        if not path.is_file() or path.read_text() != PULSE_CLIENT_CONFIG:  # (re)write only when stale
            path.write_text(PULSE_CLIENT_CONFIG)
    except OSError as error:
        print(f"Cannot write {path}: {error}", file=sys.stderr)
        return None
    return path


class Track(NamedTuple):
    """One song file with its display title and artist."""
    path: Path
    title: str
    artist: str


class Playlist(NamedTuple):
    """A named, sorted tuple of tracks."""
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
    if not separator or not title.strip():  # no artist part: whole name is the title
        return text or stem, ""
    return title.strip(), artist.strip()


def playlist_name(folder):
    """Short tile name for a playlist folder, without parenthesized parts."""
    # "Arcade (Eric Skiff Resistor Anthems)" shows as "Arcade" on the small tiles.
    name = " ".join(ascii_text(re.sub(r"\s*\(.*?\)", "", folder)).split())
    return name or ascii_text(folder)


def _tracks(paths):
    """Tracks for the given files, sorted by title, then artist, then path."""
    tracks = []
    for path in paths:  # title and artist from each file name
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
        """The audio files among paths."""
        return [p for p in paths if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES]

    playlists = []
    for folder in (p for p in entries if p.is_dir()):  # each subfolder (recursively) is a playlist
        tracks = _tracks(audio(folder.rglob("*")))
        if tracks:  # skip folders with no songs
            playlists.append(Playlist(playlist_name(folder.name), tracks))
    loose = _tracks(audio(entries))
    if loose:  # songs directly in the music folder
        playlists.append(Playlist("Other", loose))
    if not playlists:  # no songs anywhere
        return []
    everything = _tracks(track.path for playlist in playlists for track in playlist.tracks)
    return [Playlist("All songs", everything)] + playlists


class Player:
    """Plays a queue of tracks, one gst-launch-1.0 process per song, looping at the end."""

    def __init__(self, card="Audio", mixer="PCM", spawn=subprocess.Popen, run=subprocess.run,
                 clock=time.monotonic):
        """Set the ALSA card and mixer; spawn, run and clock are injectable for tests."""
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
        self._stderr = None
        self._retry_at = None
        self._retried_busy = False
        self.failures = 0
        self.error = ""
        self._volume = None

    @property
    def playing(self):
        """True while a song plays or a busy-speaker retry is pending."""
        return self.process is not None or self._retry_at is not None

    @property
    def current(self):
        """The queued track at the play position, or None."""
        return self.queue[self.index] if self.queue else None

    def command(self, track):
        """gst-launch-1.0 command line that plays one track to the USB speakers."""
        # playbin takes a percent-encoded URI, so spaces, apostrophes and brackets in file
        # names never reach gst-launch's pipeline parser. flags=2 plays audio only, which
        # skips album art in the MP3 tags.
        sink = f"alsasink device=plughw:CARD={self.card},DEV=0"
        return ["gst-launch-1.0", "-q", "playbin", f"uri={track.path.resolve().as_uri()}",
                "flags=2", f"audio-sink={sink}"]

    def play(self, tracks, start=0, shuffle=False, name=""):
        """Replace the queue and start playing at start (kept first when shuffling)."""
        tracks = list(tracks)
        if not tracks:  # nothing to play
            return
        # The speakers take one stream at a time: a second song fails while the first
        # still holds the device, and the first would keep playing out of reach.
        self.stop()
        # Shuffle the rest, keeping a chosen start song at the front.
        if shuffle:
            first = tracks.pop(start) if start else None
            random.shuffle(tracks)
            if first is not None:  # a specific song was chosen
                tracks.insert(0, first)
            start = 0
        self.queue, self.index, self.name, self.shuffle = tracks, start % len(tracks), name, shuffle
        self.failures = 0
        self._start()

    def resume(self):
        """Restart the current song after a stop or error, clearing failure counts."""
        if self.queue and not self.playing:  # something queued and nothing playing
            self._retried_busy = False
            self.failures = 0
            self._start()

    def stop(self):
        """Stop the current song (SIGTERM, then SIGKILL after 2 s) and cancel any retry."""
        self._retry_at = None
        self._retried_busy = False
        process, self.process = self.process, None
        try:
            if process is not None and process.poll() is None:  # still running
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        finally:
            if self._stderr is not None:  # release the error capture file
                self._stderr.close()
                self._stderr = None

    def next(self):
        """Skip to the next song in the queue."""
        if self.queue:  # nothing to skip without a queue
            self.stop()
            self.failures = 0
            self._advance()
            self._start()

    def poll(self):
        """Service playback and report changes that need a redraw."""
        # A pending busy-speaker retry fires once its delay has passed.
        if self._retry_at is not None:
            if self.clock() < self._retry_at:  # not yet
                return False
            self._retry_at = None
            self._start()
            return True
        if self.process is None:  # idle
            return False
        code = self.process.poll()
        if code is None:  # song still playing
            return False
        self.process = None
        detail = self._read_stderr()
        # Song ended: advance on success, otherwise classify the failure.
        if code == 0:
            self.failures = 0
            self._advance()
        else:
            print(f"Cannot play {self.current.path.name} (exit {code}): "
                  f"{detail or 'No GStreamer error output'}", file=sys.stderr, flush=True)
            message = detail.lower()
            # Busy speaker: retry the same song once after a short delay.
            if any(error in message for error in BUSY_DEVICE_ERRORS):
                if self._retried_busy:  # already retried: give up
                    self.error = "Speaker is busy"
                else:
                    self._retried_busy = True
                    self._retry_at = self.clock() + BUSY_RETRY_S
                return True
            if any(error in message for error in OUTPUT_DEVICE_ERRORS):  # speakers missing: stop
                self.error = "Speaker unavailable"
                return True
            self.failures += 1
            if self.failures >= min(MAX_FAILURES, len(self.queue)):  # too many bad songs in a row
                self.error = "Songs failed to play"
                return True
            self._advance(reshuffle=False)
        self._start()
        return True

    def _advance(self, *, reshuffle=True):
        """Move to the next song, looping at the end (reshuffling a shuffled queue)."""
        self._retried_busy = False
        self.index += 1
        if self.index >= len(self.queue):  # end of queue: loop
            self.index = 0
            if self.shuffle and reshuffle:  # new order each pass
                random.shuffle(self.queue)

    def _read_stderr(self):
        """Last ERROR_TAIL_BYTES of the finished song's stderr, and close the file."""
        output, self._stderr = self._stderr, None
        with output:
            length = output.seek(0, os.SEEK_END)
            output.seek(max(0, length - ERROR_TAIL_BYTES))
            return output.read().decode("utf-8", errors="replace").strip()

    def _start(self):
        """Launch gst-launch-1.0 for the current track, capturing its stderr to a file."""
        track = self.current
        self.error = ""
        try:
            # A file lets the child report errors without blocking on a pipe
            # while the touchscreen is waiting for input.
            self._stderr = tempfile.TemporaryFile(mode="w+b")
            env = dict(os.environ, LC_ALL="C")
            config = pulse_client_config()
            if config is not None:  # keep PulseAudio from autospawning
                env["PULSE_CLIENTCONFIG"] = str(config)
            self.process = self.spawn(self.command(track), stdin=subprocess.DEVNULL,
                                      stdout=subprocess.DEVNULL, stderr=self._stderr,
                                      env=env, start_new_session=True)
        except OSError as error:
            self.stop()
            self.error = "gst-launch-1.0 not found" if isinstance(error, FileNotFoundError) else str(error)
            print(f"Cannot play {track.path.name}: {error}", file=sys.stderr, flush=True)
            return
        print(f"Playing {track.path.name}", flush=True)

    def _amixer(self, *arguments):
        """Run amixer on the card; the first percent level it reports, or None."""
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
        if self._volume is None:  # read once, then cached
            self._volume = self._amixer("sget", self.mixer)
        return self._volume

    def set_volume(self, percent):
        """Set the mixer to percent (clamped 0-100); return the level now in effect."""
        target = max(0, min(100, int(percent)))
        level = self._amixer("sset", self.mixer, f"{target}%")
        self._volume = target if level is None else level
        return self._volume

    def change_volume(self, delta):
        """Step the volume by delta percent, from 50% if the level is unknown."""
        current = self.volume()
        return self.set_volume((50 if current is None else current) + delta)


def main():
    """Command line: list the library, check every song, or play one song."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--music", type=Path, default=DEFAULT_MUSIC, help="music folder (default: ~/hockey_music)")
    parser.add_argument("--audio-card", default="Audio", help="ALSA card name (default: Audio)")
    parser.add_argument("--list", action="store_true", help="list playlists and songs")
    parser.add_argument("--check", action="store_true", help="play 3 s of every song and report failures")
    parser.add_argument("--play", type=int, metavar="N", help="play song N from --list until it ends")
    args = parser.parse_args()

    library = load_library(args.music)
    if not library:  # empty or unreadable music folder
        print(f"No songs found in {args.music}", file=sys.stderr)
        return 1
    songs = library[0].tracks
    # Default action: list playlists, then every song numbered for --play.
    if args.list or not (args.check or args.play):
        for playlist in library[1:]:  # skip the "All songs" entry
            print(f"{playlist.name} ({len(playlist.tracks)} songs)")
        print()
        for number, track in enumerate(songs, 1):  # one numbered line per song
            print(f"{number:3}  {track.title}  |  {track.artist}  |  {track.path.name}")
        return 0

    player = Player(args.audio_card)
    try:
        # --play: play one song to the end.
        if args.play:
            if not 1 <= args.play <= len(songs):  # out of range
                parser.error(f"--play must be between 1 and {len(songs)}")
            player.play(songs, args.play - 1)
            while player.process is not None and player.process.poll() is None:  # wait for the song to end
                time.sleep(0.2)
            return 0 if player.process and player.process.returncode == 0 else 1
        failed = 0
        # --check: play 3 s of each song and report whether it started.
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


if __name__ == "__main__":  # run as a script
    sys.exit(main())

from pathlib import Path
import subprocess
from types import SimpleNamespace

from touchscreen import music_player as music


def test_names_drop_video_noise_and_accents():
    assert music.parse_name("DEAF KEV - Invincible [NCS Release]") == ("Invincible", "DEAF KEV")
    assert music.parse_name("Mariah Carey  - All I Want For Christmas Is You") == \
        ("All I Want For Christmas Is You", "Mariah Carey")
    assert music.parse_name("Michael Bublé - Holly Jolly Christmas [Official HD]") == \
        ("Holly Jolly Christmas", "Michael Buble")
    assert music.parse_name("Glee Cast - Jingle Bell Rock (Lyrics)") == ("Jingle Bell Rock", "Glee Cast")
    assert music.parse_name("Eric Skiff - Underclocked (underunderclocked mix)") == \
        ("Underclocked (underunderclocked mix)", "Eric Skiff")
    assert music.parse_name("Just a title") == ("Just a title", "")
    assert music.playlist_name("Arcade (Eric Skiff Resistor Anthems)") == "Arcade"


def test_library_has_all_songs_then_folders(tmp_path):
    assert music.load_library(tmp_path / "missing") == []
    for name in ("EDM/B - Two.mp3", "EDM/A - One [NCS Release].mp3", "Arcade (X)/C - Three.MP3",
                 "Arcade (X)/notes.txt", "loose.mp3", "Empty/cover.jpg"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    library = music.load_library(tmp_path)
    assert [(p.name, len(p.tracks)) for p in library] == [
        ("All songs", 4), ("Arcade", 1), ("EDM", 2), ("Other", 1)]
    assert [t.title for t in library[2].tracks] == ["One", "Two"]


class FakeProcess:
    def __init__(self, command, stderr):
        self.command = command
        self.stderr = stderr
        self.code = None
        self.terminated = False

    def fail(self, message):
        self.stderr.write(message.encode("utf-8"))
        self.code = 255

    def poll(self):
        return self.code

    def terminate(self):
        self.terminated = True
        self.code = -15

    def wait(self, timeout=None):
        return self.code


def make_player(clock):
    spawned = []

    def spawn(command, **options):
        assert options["start_new_session"] and options["stdout"] == subprocess.DEVNULL
        spawned.append(FakeProcess(command, options["stderr"]))
        return spawned[-1]

    return music.Player(spawn=spawn, clock=lambda: clock[0]), spawned


def tracks(*titles):
    return [music.Track(Path(f"/music/{title}.mp3"), title, "") for title in titles]


def test_command_survives_apostrophes_and_spaces():
    player = music.Player()
    track = music.Track(Path("/home/jetson/hockey_music/X/It's the Most (Official Audio).mp3"), "", "")
    command = player.command(track)
    uri = next(part for part in command if part.startswith("uri=file://"))
    assert " " not in uri and "'" not in uri and "(" not in uri
    assert command[-1] == "audio-sink=alsasink device=plughw:CARD=Audio,DEV=0"


def test_songs_play_with_pulseaudio_autospawn_off():
    options = {}

    def spawn(command, **given):
        options.update(given)
        return FakeProcess(command, given["stderr"])

    music.Player(spawn=spawn).play(tracks("a"))
    config = Path(options["env"]["PULSE_CLIENTCONFIG"])
    assert config.read_text() == "autospawn = no\n"
    assert options["env"]["LC_ALL"] == "C"


def test_songs_advance_loop_and_skip():
    clock = [0.0]
    player, spawned = make_player(clock)
    player.play(tracks("a", "b"), start=1, name="Mix")
    assert player.current.title == "b" and player.playing
    clock[0] = 200
    spawned[-1].code = 0
    assert player.poll()
    assert player.current.title == "a" and len(spawned) == 2
    assert not player.poll()
    player.next()
    assert spawned[1].terminated and player.current.title == "b"
    player.stop()
    assert spawned[2].terminated and not player.playing
    player.resume()
    assert player.current.title == "b" and len(spawned) == 4


def test_shuffle_skips_bad_tracks_and_stops_after_three(capsys):
    clock = [0.0]
    player, spawned = make_player(clock)
    player.play(tracks("a", "b", "c", "d"), shuffle=True, name="Mix")
    first = player.current
    for _ in range(3):
        spawned[-1].fail("ERROR: Could not decode stream.")
        assert player.poll()
    assert not player.playing and player.error == "Songs failed to play"
    assert len({process.command[3] for process in spawned}) == 3
    assert all(process.stderr.closed for process in spawned)
    assert "Could not decode stream" in capsys.readouterr().err
    assert player.name == "Mix" and first in player.queue
    player.resume()
    assert player.playing and player.error == ""
    player.stop()


def test_short_shuffle_does_not_retry_bad_file_at_wrap():
    player, spawned = make_player([0.0])
    player.play(tracks("a", "b"), shuffle=True)
    for _ in range(2):
        spawned[-1].fail("ERROR: Resource not found.")
        player.poll()
    assert not player.playing
    assert len(spawned) == 2
    assert "Songs failed" in player.error


def test_busy_speaker_retries_same_track_and_preserves_queue(capsys):
    clock = [0.0]
    player, spawned = make_player(clock)
    player.play(tracks("a", "b"), shuffle=True, name="Mix")
    first = player.current
    spawned[0].fail("Playback open error on device 'plughw:CARD=Audio,DEV=0': Device or resource busy")
    assert player.poll() and player.playing
    assert spawned[0].stderr.closed and len(spawned) == 1
    clock[0] = .49
    assert not player.poll() and len(spawned) == 1
    clock[0] = .5
    assert player.poll() and len(spawned) == 2
    assert player.current == first and spawned[0].command == spawned[1].command
    assert "Device or resource busy" in capsys.readouterr().err
    assert not player.poll()
    spawned[1].code = 0
    assert player.poll() and player.current != first
    player.stop()


def test_second_busy_failure_stops_and_user_can_retry():
    clock = [0.0]
    player, spawned = make_player(clock)
    player.play(tracks("a", "b"), shuffle=True)
    first = player.current
    spawned[-1].fail("Could not open audio device for playback. Device is being used by another application.")
    assert player.poll()
    clock[0] = .5
    assert player.poll()
    spawned[-1].fail("Device or resource busy")
    assert player.poll() and not player.playing
    assert player.error == "Speaker is busy" and player.current == first
    clock[0] = 10
    assert not player.poll() and len(spawned) == 2
    player.resume()
    assert player.playing and player.error == "" and player.current == first
    player.stop()


def test_stop_cancels_a_pending_speaker_retry():
    clock = [0.0]
    player, spawned = make_player(clock)
    player.play(tracks("a", "b"), shuffle=True)
    spawned[0].fail("Device or resource busy")
    assert player.poll()
    player.stop()
    clock[0] = 1
    assert not player.playing and not player.poll() and len(spawned) == 1


def test_missing_speaker_stops_without_cycling():
    player, spawned = make_player([0.0])
    player.play(tracks("a", "b"), shuffle=True)
    spawned[0].fail("Could not open audio device for playback. Playback open error: No such device")
    assert player.poll()
    assert player.error == "Speaker unavailable" and not player.playing
    assert len(spawned) == 1


def test_missing_gstreamer_reports_error():
    def spawn(command, **options):
        raise FileNotFoundError(command[0])

    player = music.Player(spawn=spawn)
    player.play(tracks("a"))
    assert not player.playing and player.error == "gst-launch-1.0 not found"


def test_volume_reads_and_clamps():
    calls = []

    def run(command, **options):
        calls.append(command)
        level = command[-1] if command[3] == "sset" else "70%"
        return SimpleNamespace(stdout=f"  Front Left: Playback 26 [{level}] [-10.00dB] [on]\n")

    player = music.Player(run=run)
    assert player.volume() == 70
    assert player.change_volume(40) == 100
    assert calls[-1] == ["amixer", "-c", "Audio", "sset", "PCM", "100%"]
    assert player.change_volume(-30) == 70
    assert player.set_volume(15) == 15


def test_starting_a_new_list_stops_the_song_already_playing():
    clock = [0.0]
    player, spawned = make_player(clock)
    player.play(tracks("a", "b"))
    player.play(tracks("c", "d"), shuffle=True)
    assert spawned[0].terminated
    assert not spawned[1].terminated and player.playing

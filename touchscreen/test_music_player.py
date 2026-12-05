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
    def __init__(self, command):
        self.command = command
        self.code = None
        self.terminated = False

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
        spawned.append(FakeProcess(command))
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


def test_repeated_quick_failures_stop_with_an_error():
    clock = [0.0]
    player, spawned = make_player(clock)
    player.play(tracks("a", "b", "c", "d"))
    for _ in range(2):
        spawned[-1].code = 1
        player.poll()
        assert player.playing
    spawned[-1].code = 1
    assert player.poll()
    assert not player.playing and "speaker" in player.error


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

from queue import Queue
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

from touchscreen.music import Music


def test_browse_paginate_and_loop_tracks(tmp_path, monkeypatch):
    folder = tmp_path / "Holiday"
    folder.mkdir()
    for name in ("other.txt", "a.mp3", "B #.MP3", "c.mp3", "d.mp3", "e.mp3"):
        (folder / name).touch()
    launches = Queue()

    def launch(command, **kwargs):
        player = Mock()
        player.poll.return_value = None
        launches.put((command, player))
        return player

    monkeypatch.setattr(subprocess, "Popen", launch)
    music = Music(tmp_path)
    try:
        music.browse(tmp_path)
        assert music.tap(10, 130)
        assert [entry.name for entry in music.entries] == [
            "a.mp3", "B #.MP3", "c.mp3", "d.mp3", "e.mp3"]
        assert music.tap(200, 321)
        music.tap(10, 130)
        command, last = launches.get(timeout=2)
        assert "uri=" + (folder / "e.mp3").as_uri() in command
        last.poll.return_value = 0
        command, first = launches.get(timeout=2)
        assert "uri=" + (folder / "a.mp3").as_uri() in command

        assert music.tap(100, 321)
        music.tap(10, 180)
        command, second = launches.get(timeout=2)
        assert "uri=" + (folder / "B #.MP3").as_uri() in command
        first.terminate.assert_called_once()
        first.wait.assert_called_once()
        music.tap(10, 360)
        while music.updates.get(timeout=2) != ("playback", "Stopped"):
            pass
        second.terminate.assert_called_once()
        assert launches.empty()
    finally:
        music.close()


def test_playback_failure_stops_queue_and_mixer_reports_volume(tmp_path, monkeypatch):
    track = tmp_path / "a.mp3"
    track.touch()
    launch = Mock(side_effect=FileNotFoundError("gst-launch-1.0"))
    mixer = Mock(return_value=SimpleNamespace(stdout="[70%] [off]"))
    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(subprocess, "run", mixer)
    music = Music(tmp_path)
    try:
        music.browse(tmp_path)
        music.tap(10, 130)
        assert music.updates.get(timeout=2) == ("playback", "Playback failed")
        music.tap(10, 440)
        assert music.updates.get(timeout=2) == ("volume", "Volume 70% muted")
        assert mixer.call_args_list[0].args[0] == ["amixer", "-c", "Audio", "sset", "PCM", "5%+"]
        assert mixer.call_args_list[1].args[0] == ["amixer", "-c", "Audio", "sget", "PCM"]
        launch.assert_called_once()
    finally:
        music.close()

import json
import signal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from touchscreen import home_screen as home
from touchscreen.controller_picker import Selection
from touchscreen.music_player import Playlist, Track


def center(box):
    x, y, w, h = box
    return x + w // 2, y + h // 2


def tap(point):
    x, y = point
    return b"\x67" + x.to_bytes(2, "big") + y.to_bytes(2, "big") + b"\x01"


class Panel:
    def __init__(self):
        self.commands = []

    def write(self, data):
        assert data.endswith(b"\xff\xff\xff")
        self.commands.append(data[:-3].decode("ascii"))


class FakePlayer:
    def __init__(self):
        self.queue, self.index, self.name, self.error = [], 0, "", ""
        self.playing = False
        self.calls = []

    @property
    def current(self):
        return self.queue[self.index] if self.queue else None

    def play(self, tracks, start=0, shuffle=False, name=""):
        self.calls.append(("play", name, start, shuffle))
        self.error = ""
        self.queue, self.index, self.name, self.playing = list(tracks), start, name, True

    def stop(self):
        self.calls.append(("stop",))
        self.playing = False

    def resume(self):
        self.playing = True

    def next(self):
        self.calls.append(("next",))

    def poll(self):
        return False

    def volume(self):
        return 70

    def change_volume(self, delta):
        self.calls.append(("volume", delta))

    def set_volume(self, percent):
        self.calls.append(("set_volume", percent))


def library():
    def songs(*titles):
        return tuple(Track(Path(f"/m/{t}.mp3"), t, "Artist") for t in titles)
    edm = Playlist("EDM", songs("Energy", "Firefly", "Mortals"))
    xmas = Playlist("Christmas", songs("Jingle Bell Rock"))
    return [Playlist("All songs", edm.tracks + xmas.tracks), xmas, edm]


def make_app(tmp_path, monkeypatch, taps):
    monkeypatch.setattr(home, "switch_names", lambda _: {})
    monkeypatch.setattr(home, "touch_messages", lambda _, report_idle: iter([tap(t) for t in taps]))
    (tmp_path / "net_a.npz").touch()
    args = SimpleNamespace(font=0, char_width=13, audio_card="Audio", mixer="PCM", music=tmp_path,
                           models=tmp_path, launcher=tmp_path / "launch.sh", demo=False, autoplay=False,
                           volume=15)
    panel, player = Panel(), FakePlayer()
    return home.App(panel, args, player=player, library=library()), panel, player


def test_home_to_models_launch_and_stop(tmp_path, monkeypatch):
    child = Mock()
    child.poll.return_value = None
    start = Mock(return_value=child)
    monkeypatch.setattr(home, "launch", start)
    monkeypatch.setattr(home, "Thread", Mock())
    first_row = (100, home.MODEL_TOP + 10)
    stop = center(home.STOP)
    app, panel, _ = make_app(tmp_path, monkeypatch,
                             [center(home.HOME_PLAY), first_row, center(home.LAUNCH), stop])
    app.run()
    start.assert_called_once_with(tmp_path / "launch.sh", Selection(tmp_path / "net_a.npz"), False,
                                  scoreboard_game=True)
    child.send_signal.assert_any_call(signal.SIGINT)
    assert app.page == "stopping"
    assert any('"net a"' in command for command in panel.commands)


def test_launch_needs_a_selection_and_back_returns_home(tmp_path, monkeypatch):
    start = Mock()
    monkeypatch.setattr(home, "launch", start)
    app, _, _ = make_app(tmp_path, monkeypatch,
                         [center(home.HOME_PLAY), center(home.LAUNCH), center(home.BACK)])
    app.run()
    start.assert_not_called()
    assert app.page == "home"


def test_music_menu_plays_a_chosen_song(tmp_path, monkeypatch):
    monkeypatch.setattr(home, "load_library", lambda _: library())
    edm_tile = center(home.PLAYLIST_TILES[2])
    second_song = (100, home.SONG_TOP + home.SONG_STEP + 10)
    app, _, player = make_app(tmp_path, monkeypatch, [
        center(home.HOME_MUSIC), edm_tile, second_song, center(home.SONG_SKIP),
        center(home.SONG_TOGGLE), center(home.BACK), center(home.BACK)])
    app.run()
    assert player.calls[1:5] == [("play", "EDM", 1, False), ("next",), ("stop",), ("stop",)]
    assert app.page == "home"


def test_shuffle_screen_shows_speaker_error_and_can_retry(tmp_path, monkeypatch):
    app, panel, player = make_app(tmp_path, monkeypatch, [])
    playlist = library()[-1]
    app.open_playlist(playlist)
    app.tap(*center(home.SHUFFLE))
    assert player.calls[-1] == ("play", "EDM", 0, True)
    player.error = "Speaker unavailable"
    player.playing = False
    app.music_changed()
    assert any('"Speaker unavailable"' in command for command in panel.commands)
    assert any('"Tap to retry"' in command for command in panel.commands)
    panel.commands.clear()
    app.tap(*center(home.SHUFFLE))
    assert player.calls[-1] == ("play", "EDM", 0, True)
    assert player.error == "" and player.playing and app.playlist == playlist
    assert any('"Shuffle 3 songs"' in command for command in panel.commands)


def test_music_card_play_shuffles_everything_and_sets_volume(tmp_path, monkeypatch):
    monkeypatch.setattr(home, "load_library", lambda _: library())
    buttons = dict(home.music_buttons(home.MUSIC_CARD_Y))
    app, _, player = make_app(tmp_path, monkeypatch, [
        center(home.HOME_MUSIC), center(buttons["toggle"]), center(buttons["up"]), center(buttons["down"])])
    app.run()
    assert player.calls[:4] == [("set_volume", 15), ("play", "All songs", 0, True), ("volume", 5), ("volume", -5)]


def test_running_page_music_buttons_do_not_stop_the_robot(tmp_path, monkeypatch):
    child = Mock()
    child.poll.return_value = None
    monkeypatch.setattr(home, "launch", Mock(return_value=child))
    monkeypatch.setattr(home, "Thread", Mock())
    buttons = dict(home.music_buttons(home.RUN_MUSIC_Y))
    first_row = (100, home.MODEL_TOP + 10)
    app, _, player = make_app(tmp_path, monkeypatch, [
        center(home.HOME_PLAY), first_row, center(home.LAUNCH), center(buttons["next"])])
    app.run()
    assert app.page == "running"
    assert player.calls[1] == ("play", "All songs", 0, True)
    child.send_signal.assert_called_once_with(signal.SIGINT)  # only from the exit cleanup


def test_rehome_keeps_score_and_does_not_disable_playlists_or_stop(tmp_path, monkeypatch):
    child = Mock()
    child.poll.return_value = None
    monkeypatch.setattr(home, "launch", Mock(return_value=child))
    monkeypatch.setattr(home, "Thread", Mock())
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    app.selected = Selection(tmp_path / "net_a.npz")
    app.start_run()

    def update(event, **fields):
        app.messages.put(json.dumps(dict(event=event, **fields)))
        app.service_runner()

    app.tap(*center(home.RUN_REHOME))
    child.send_signal.assert_not_called()
    update("manual_rehome_available")
    update("scoreboard", state="playing", robot=3, opponent=2)
    app.tap(*center(home.RUN_REHOME))
    app.tap(*center(home.RUN_REHOME))
    child.send_signal.assert_called_once_with(signal.SIGUSR1)
    app.tap(*center(home.RUN_MUSIC_MENU))
    assert app.page == "music"
    app.tap(*center(home.BACK))
    assert app.page == "running"
    update("motion_paused", reason="Switch trip", can_rehome=True)
    assert app.page == "error"
    app.tap(*center(home.PAUSED_REHOME))
    assert child.send_signal.call_count == 2
    app.messages.put('{"event":"manual_rehome_started"}')
    update("manual_rehome_complete")
    assert app.page == "running"
    assert app.shown["score"] == ("Live score", (3, 2))
    app.tap(*center(home.RUN_REHOME))
    app.tap(*center(home.STOP))
    child.send_signal.assert_called_with(signal.SIGINT)
    assert app.page == "stopping"


def test_camera_warning_keeps_gameplay_controls_and_clears_on_return(tmp_path, monkeypatch):
    child = Mock()
    child.poll.return_value = None
    monkeypatch.setattr(home, "launch", Mock(return_value=child))
    monkeypatch.setattr(home, "Thread", Mock())
    app, panel, player = make_app(tmp_path, monkeypatch, [])
    app.selected = Selection(tmp_path / "net_a.npz")
    app.start_run()

    def update(event, **fields):
        app.messages.put(json.dumps(dict(event=event, **fields)))
        app.service_runner()

    update("manual_rehome_available")
    update("scoreboard", state="playing", robot=3, opponent=2)
    update("camera_warning", active=True)
    assert app.page == "running"
    # The box is narrower beside Reset score: the whole message shows, on two lines if needed.
    rows = [command.rsplit(",", 1)[1].strip('"') for command in panel.commands if command.startswith("xstr ")]
    warning = [row for row in rows if row in ("Camera feed lost", "Camera feed", "lost")]
    assert " ".join(warning) == "Camera feed lost"
    assert app.shown["score"] == ("Live score", (3, 2))
    app.tap(*center(dict(home.music_buttons(home.RUN_MUSIC_Y))["up"]))
    assert player.calls[-1] == ("volume", 5)
    app.tap(*center(home.RUN_REHOME))
    child.send_signal.assert_called_once_with(signal.SIGUSR1)
    app.tap(*center(home.RUN_MUSIC_MENU))
    assert app.page == "music"
    app.tap(*center(home.BACK))
    assert app.page == "running" and app.shown["running_model"][1]
    panel.commands.clear()
    update("camera_warning", active=False)
    assert not app.shown["running_model"][1]
    assert any('"net a"' in command for command in panel.commands)
    update("camera_warning", active=True)
    app.tap(*center(home.STOP))
    child.send_signal.assert_called_with(signal.SIGINT)
    assert app.page == "stopping"


def test_reset_score_needs_a_confirming_tap_and_waits_for_zero_zero(tmp_path, monkeypatch):
    child = Mock()
    child.poll.return_value = None
    clock = [100.0]
    monkeypatch.setattr(home, "monotonic", lambda: clock[0])
    monkeypatch.setattr(home, "launch", Mock(return_value=child))
    monkeypatch.setattr(home, "Thread", Mock())
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    app.selected = Selection(tmp_path / "net_a.npz")
    app.start_run()

    def update(event, **fields):
        app.messages.put(json.dumps(dict(event=event, **fields)))
        app.service_runner()

    app.tap(*center(home.RUN_RESET_SCORE))
    app.tap(*center(home.RUN_RESET_SCORE))
    child.send_signal.assert_not_called()  # not offered until the runner is ready
    update("score_reset_available")
    update("ready", trigger_mode="continuous")
    update("scoreboard", state="playing", robot=3, opponent=2)

    app.tap(*center(home.RUN_RESET_SCORE))
    assert app.shown["reset_score"][0] == "Tap to confirm"
    clock[0] += home.RESET_CONFIRM_S
    app.service_runner()
    assert app.shown["reset_score"][0] == "Reset score"
    app.tap(*center(home.RUN_RESET_SCORE))
    child.send_signal.assert_not_called()  # the late tap only armed it again

    app.tap(*center(home.RUN_RESET_SCORE))
    child.send_signal.assert_called_once_with(signal.SIGUSR2)
    assert app.shown["reset_score"][0] == "Resetting..."
    app.tap(*center(home.RUN_RESET_SCORE))
    update("score_reset_accepted")
    # A goal queued before the reset is still a playing line: it must not end "Resetting...".
    update("scoreboard", kind="goal", side="robot", state="playing", robot=4, opponent=2)
    assert app.shown["reset_score"][0] == "Resetting..."
    update("scoreboard", kind="snapshot", state="reset_pulse", robot=4, opponent=2)
    assert app.shown["reset_score"][0] == "Resetting..."
    assert app.shown["score"] == ("Syncing score", (4, 2))
    update("scoreboard", kind="reset", state="playing", robot=0, opponent=0)
    assert app.shown["reset_score"][0] == "Reset score"
    assert app.shown["score"] == ("Live score", (0, 0))
    assert child.send_signal.call_count == 1

    app.tap(*center(home.RUN_RESET_SCORE))
    app.tap(*center(home.RUN_RESET_SCORE))
    assert child.send_signal.call_count == 2
    update("score_reset_failed", reason="score_reset_rejected")
    assert app.shown["reset_score"][0] == "Reset failed"
    assert app.page == "running"


def test_reset_score_gives_up_waiting(tmp_path, monkeypatch):
    child = Mock()
    child.poll.return_value = None
    clock = [100.0]
    monkeypatch.setattr(home, "monotonic", lambda: clock[0])
    monkeypatch.setattr(home, "launch", Mock(return_value=child))
    monkeypatch.setattr(home, "Thread", Mock())
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    app.selected = Selection(tmp_path / "net_a.npz")
    app.start_run()
    for event in ("score_reset_available", "ready"):
        app.messages.put(json.dumps(dict(event=event, trigger_mode="continuous")))
    app.service_runner()
    app.tap(*center(home.RUN_RESET_SCORE))
    app.tap(*center(home.RUN_RESET_SCORE))
    assert app.shown["reset_score"][0] == "Resetting..."
    clock[0] += home.RESET_WAIT_S
    app.service_runner()
    assert app.shown["reset_score"][0] == "Reset failed"


def test_scoreboard_power_loss_shows_off_then_the_runner_zeroes_it(tmp_path, monkeypatch):
    child = Mock()
    child.poll.return_value = None
    monkeypatch.setattr(home, "launch", Mock(return_value=child))
    monkeypatch.setattr(home, "Thread", Mock())
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    app.selected = Selection(tmp_path / "net_a.npz")
    app.start_run()

    def update(event, **fields):
        app.messages.put(json.dumps(dict(event=event, **fields)))
        app.service_runner()

    update("score_reset_available")
    update("ready", trigger_mode="continuous")
    update("scoreboard", kind="goal", side="robot", state="playing", robot=2, opponent=1)
    update("scoreboard", kind="power_off", state="offline")
    assert app.shown["score"] == ("Scoreboard off", (2, 1))
    update("scoreboard", kind="awaiting_reset", state="awaiting_reset")
    update("scoreboard_auto_reset", state="awaiting_reset")
    assert app.shown["score"] == ("Syncing score", (2, 1))
    assert app.shown["reset_score"][0] == "Resetting..."
    update("scoreboard", kind="reset", state="playing", robot=0, opponent=0)
    assert app.shown["score"] == ("Live score", (0, 0))
    assert app.shown["reset_score"][0] == "Reset score"
    update("scoreboard", kind="button_fault", state="fault")
    assert app.shown["score"] == ("Scoreboard error", (0, 0))
    child.send_signal.assert_not_called()  # the runner resets by itself; no tap involved


def test_game_start_reset_of_a_won_board_is_not_reported_as_failed(tmp_path, monkeypatch):
    # The 12/7 19:09 log: the runner zeroes last game's win and confirms it with a direct
    # read (kind "snapshot"); no streamed "reset" line follows.
    child = Mock()
    child.poll.return_value = None
    clock = [100.0]
    monkeypatch.setattr(home, "monotonic", lambda: clock[0])
    monkeypatch.setattr(home, "launch", Mock(return_value=child))
    monkeypatch.setattr(home, "Thread", Mock())
    app, _, _ = make_app(tmp_path, monkeypatch, [])
    app.selected = Selection(tmp_path / "net_a.npz")
    app.start_run()

    def update(event, **fields):
        app.messages.put(json.dumps(dict(event=event, **fields)))
        app.service_runner()

    update("scoreboard_auto_reset", state="won")
    update("scoreboard", kind="snapshot", state="playing", robot=0, opponent=0, seq=27)
    clock[0] += home.RESET_WAIT_S + 6  # calibration and homing before the runner is ready
    update("ready", trigger_mode="continuous")
    update("score_reset_available")
    assert app.shown["score"] == ("Live score", (0, 0))
    assert app.shown["reset_score"][0] == "Reset score"

    # A game-start reset that really fails is still reported.
    app.status = home.RunnerStatus({})
    for event in ("scoreboard_auto_reset", "scoreboard_read_failed"):
        app.status.consume(json.dumps(dict(event=event, reason="Physical scoreboard did not confirm a reset")))
    assert (app.status.score_resetting, app.status.score_reset_failed) == (False, True)


def test_now_playing_shows_the_artist_only_on_the_music_page(tmp_path, monkeypatch):
    app, panel, player = make_app(tmp_path, monkeypatch, [])
    playlist = library()[-1]
    player.play(playlist.tracks, name=playlist.name)
    app.status = home.RunnerStatus({})
    app.show("running")
    assert any('"Energy"' in command for command in panel.commands)
    assert all('"Artist"' not in command for command in panel.commands)
    panel.commands.clear()
    app.show("music")
    assert any('"Artist"' in command for command in panel.commands)


def test_game_score_survives_disconnect_then_finished_game_can_replay(tmp_path, monkeypatch):
    before, after = Mock(), Mock()
    before.poll.return_value = None
    start = Mock(side_effect=[before, after])
    monkeypatch.setattr(home, "launch", start)
    monkeypatch.setattr(home, "Thread", Mock())
    app, panel, _ = make_app(tmp_path, monkeypatch, [])
    model = Selection(tmp_path / "net_a.npz")
    app.selected = model
    app.start_run()

    def update(event, **fields):
        app.messages.put(json.dumps(dict(event=event, **fields)))
        app.service_runner()

    update("scoreboard", state="playing", robot=4, opponent=8)
    assert app.shown["score"] == ("Live score", (4, 8))
    update("pico_usb_lost")
    assert app.shown["score"] == ("Last score", (4, 8))
    update("scoreboard", state="playing", robot=4, opponent=8)
    assert app.shown["score"] == ("Live score", (4, 8))
    app.open_music()
    update("scoreboard", state="won", robot=4, opponent=9)
    assert app.page == "music"  # The runner must finish STOP and cleanup first.
    before.poll.return_value = 0
    app.messages.put(None)
    app.service_runner()
    assert app.page == "finished"
    assert any('"You win!"' in command for command in panel.commands)
    assert app.status.final_score == (4, 9)
    app.tap(*center(home.PLAY_AGAIN))
    # No reset flag: the runner zeroes a board that still shows a win when the game starts.
    start.assert_called_with(tmp_path / "launch.sh", model, False, scoreboard_game=True)
    assert app.page == "running"
    assert app.shown["score"] == ("Waiting for score", None)
    update("scoreboard", state="playing", robot=0, opponent=0)
    assert app.shown["score"] == ("Live score", (0, 0))


def test_text_is_ascii_and_cut_to_fit():
    painter = home.Painter(Panel(), char_width=9)
    assert painter.wrap('Michael Bublé "Holly"', 232, 1) == ["Michael Buble Holly"]
    # On the panel these filled a 232 px row and were clipped, so they must not count as fitting.
    for clipped in ("All I Want For Christmas Is Yo", "Underclocked (underundercloc"):
        assert painter.measure(clipped) > 232
    assert painter.wrap("All I Want For Christmas Is You", 232, 1) == ["All I Want For Christmas Is..."]
    for text, width, lines in (("Supercalifragilistic", 60, 1), ("one two three four five six", 90, 2),
                               ("It's the Most Wonderful Time of the Year", 232, 1)):
        rows = painter.wrap(text, width, lines)
        assert len(rows) == lines and rows[-1].endswith("...")
        assert all(painter.measure(row) <= width for row in rows)


def test_taps_within_a_page_repaint_only_what_changed(tmp_path, monkeypatch):
    monkeypatch.setattr(home, "load_library", lambda _: library())
    edm_tile = center(home.PLAYLIST_TILES[2])
    first_song, second_song = ((100, home.SONG_TOP + row * home.SONG_STEP + 10) for row in (0, 1))
    taps = [center(home.HOME_MUSIC), edm_tile, first_song, second_song]
    app, panel, player = make_app(tmp_path, monkeypatch, taps)
    counts = []
    original_tap = app.tap

    def counting_tap(x, y):
        before = len(panel.commands)
        original_tap(x, y)
        counts.append([c for c in panel.commands[before:]])

    app.tap = counting_tap
    app.run()
    opened, first, second = counts[1], counts[2], counts[3]
    assert opened[0].startswith("cls")
    for commands in (first, second):
        assert not any(c.startswith("cls") for c in commands)
        assert len(commands) < len(opened) // 2
    # Second tap repaints the old row, the new row, and nothing else.
    assert sum(c.startswith("xstr") and "Energy" in c for c in second) == 1
    assert sum(c.startswith("xstr") and "Firefly" in c for c in second) == 1


def test_music_pages_open_mid_game_without_stopping_the_robot(tmp_path, monkeypatch):
    child = Mock()
    child.poll.return_value = None
    monkeypatch.setattr(home, "launch", Mock(return_value=child))
    monkeypatch.setattr(home, "Thread", Mock())
    monkeypatch.setattr(home, "load_library", lambda _: library())
    first_row = (100, home.MODEL_TOP + 10)
    pages = []
    app, panel, player = make_app(tmp_path, monkeypatch, [
        center(home.HOME_PLAY), first_row, center(home.LAUNCH), center(home.RUN_MUSIC_MENU),
        center(home.PLAYLIST_TILES[1]), (100, home.SONG_TOP + 10), center(home.BACK), center(home.BACK)])
    original_tap = app.tap

    def recording_tap(x, y):
        original_tap(x, y)
        pages.append(app.page)

    app.tap = recording_tap
    app.run()
    assert pages[3:] == ["music", "songs", "songs", "music", "running"]
    assert ("play", "Christmas", 0, False) in player.calls
    assert any('"< Game"' in command for command in panel.commands)
    child.send_signal.assert_called_once_with(signal.SIGINT)  # only from the exit cleanup

def test_benchmark_menu_pages_and_keeps_recording_separate(tmp_path, monkeypatch):
    process = Mock()
    process.poll.return_value = None
    start = Mock(return_value=process)
    monkeypatch.setattr(home.subprocess, "Popen", start)
    monkeypatch.setattr(home, "Thread", Mock())
    monkeypatch.setattr(home, "BENCHMARKS", home.BENCHMARKS + tuple(
        home.Benchmark(f"Future {i}", f"record_{i}.py", i + 10, False) for i in range(4)))
    app, panel, _ = make_app(tmp_path, monkeypatch, [])
    app.tap(*center(home.HOME_BENCHMARKS))
    assert app.page == "benchmarks"
    app.tap(*center(home.MODEL_NEXT))
    assert any('"K5 Arrival timing"' in cmd for cmd in panel.commands)
    app.tap(*center(home.model_row_box(0)))
    assert app.page == "benchmark_confirm"
    app.tap(*center(home.BACK))
    app.tap(*center(home.MODEL_PREV))
    app.tap(*center(home.model_row_box(0)))
    assert len(app.choices) == 1 and app.choices[0].model.name == "net_a.npz"
    app.tap(*center(home.model_row_box(0)))
    app.tap(*center(home.LAUNCH))
    command = start.call_args.args[0]
    assert any(arg.endswith("record_benchmark.py") for arg in command)
    assert command[command.index("--seconds") + 1] == "30"
    assert app.benchmark_ready_at is None
    app.messages.put('{"event": "ready"}')
    app.service_runner()
    assert app.benchmark_ready_at is not None
    app.tap(*center(home.STOP))
    process.send_signal.assert_called_once_with(signal.SIGINT)
    app.messages.put('{"event": "benchmark_saved", "capture": "trajectory-capture.test"}')
    app.messages.put(None)
    process.poll.return_value = 0
    app.service_runner()
    assert app.page == "benchmark_saved"
    app.tap(*center(home.BACK))
    assert app.page == "benchmarks"


def test_timing_benchmarks_require_motor_power_confirmation_and_show_result(tmp_path, monkeypatch):
    process = Mock()
    process.poll.return_value = None
    start = Mock(return_value=process)
    monkeypatch.setattr(home.subprocess, "Popen", start)
    monkeypatch.setattr(home, "Thread", Mock())
    app, panel, _ = make_app(tmp_path, monkeypatch, [])

    app.tap(*center(home.HOME_BENCHMARKS))
    app.tap(*center(home.model_row_box(3)))
    assert app.page == "benchmark_confirm"
    assert any("Motor power OFF" in command for command in panel.commands)
    start.assert_not_called()
    app.tap(*center(home.LAUNCH))
    command = start.call_args.args[0]
    assert command[command.index("--kind") + 1] == "k2-moving"
    assert "--model" not in command
    app.messages.put('{"event": "ready"}')
    app.messages.put('{"event": "benchmark_saved", "capture": "k2-moving.demo", '
                     '"passed": false, "metrics": ["Max 21.00 ms", "Mean 14.00 ms", '
                     '"P95 20.00 ms", "1 over 20 ms", "Superseded: 3", "No puck fix: 2"]}')
    app.messages.put(None)
    process.poll.return_value = 0
    app.service_runner()
    assert app.page == "benchmark_saved"
    assert any("Timing failed" in command for command in panel.commands)
    assert any("Max 21.00 ms" in command for command in panel.commands)
    assert any("Mean 14.00 ms" in command for command in panel.commands)
    assert any("P95 20.00 ms" in command for command in panel.commands)
    assert any("Superseded: 3" in command for command in panel.commands)
    assert any("No puck fix: 2" in command for command in panel.commands)
    assert any(command.startswith("xstr 16,275,") and "k2-moving.demo" in command
               for command in panel.commands)

    app.tap(*center(home.BACK))
    app.tap(*center(home.MODEL_NEXT))
    app.tap(*center(home.model_row_box(0)))
    assert app.page == "benchmark_confirm"
    app.tap(*center(home.LAUNCH))
    process.poll.return_value = None
    command = start.call_args.args[0]
    assert command[command.index("--kind") + 1] == "k3"
    assert "--model" not in command
    app.messages.put('{"event": "benchmark_phase", "phase": "rejection"}')
    app.service_runner()
    assert app.benchmark_phase == "rejection"
    app.tap(*center(home.STOP))
    process.send_signal.assert_called_once_with(signal.SIGINT)


def test_motion_benchmarks_launch_and_present_values(tmp_path, monkeypatch):
    process = Mock()
    process.poll.return_value = None
    start = Mock(return_value=process)
    monkeypatch.setattr(home.subprocess, "Popen", start)
    monkeypatch.setattr(home, "Thread", Mock())
    app, panel, _ = make_app(tmp_path, monkeypatch, [])

    app.tap(*center(home.HOME_BENCHMARKS))
    app.tap(*center(home.MODEL_NEXT))
    app.tap(*center(home.model_row_box(3)))
    app.tap(*center(home.BENCH_POWER_OFF))
    assert "--motor-power-off" in start.call_args.args[0]
    assert "k5" in start.call_args.args[0]
    app.messages.put(json.dumps(dict(event="benchmark_saved", capture="k5.test", metrics=["P95 abs 2.300 ms"])))
    app.messages.put(None)
    process.poll.return_value = 0
    app.service_runner()
    assert app.page == "benchmark_saved"
    assert any("P95 abs 2.300 ms" in command for command in panel.commands)
    assert not any("Timing failed" in command or "Timing passed" in command for command in panel.commands)

    app.tap(*center(home.BACK))
    app.tap(*center(home.MODEL_NEXT))
    app.tap(*center(home.model_row_box(0)))
    app.tap(*center(home.LAUNCH))
    process.poll.return_value = None
    assert "k6" in start.call_args.args[0]
    assert start.call_args.kwargs["stdin"] == home.subprocess.PIPE

    app.messages.put(json.dumps(dict(event="benchmark_prompt", mode="xy", title="Calibration 1/5", detail="Measure")))
    app.service_runner()
    assert app.page == "benchmark_input"
    keys = dict(home.BENCH_KEYS)
    for key in "330.5":
        app.tap(*center(keys[key]))
    app.tap(*center(home.BENCH_NUMBER_NEXT))
    for key in "200":
        app.tap(*center(keys[key]))
    app.tap(*center(home.BENCH_NUMBER_NEXT))
    process.stdin.write.assert_called_once_with("330.5 200\n")
    assert app.page == "benchmark_running"
    app.messages.put(json.dumps(dict(event="benchmark_prompt", mode="continue", title="Reference", detail="Clear")))
    app.service_runner()
    app.tap(*center(home.BENCH_CAPTURE))
    assert process.stdin.write.call_args.args == ("\n",)


def bench_entry(kind):
    return next(entry for entry in home.BENCHMARKS if entry.kind == kind)


def open_bench_row(app, kind):
    """Tap through the Benchmarks pages to the entry for kind."""
    index = home.BENCHMARKS.index(bench_entry(kind))
    app.tap(*center(home.HOME_BENCHMARKS))
    for _ in range(index // home.MODEL_ROWS):
        app.tap(*center(home.MODEL_NEXT))
    app.tap(*center(home.model_row_box(index % home.MODEL_ROWS)))


def test_k1_and_k4_take_measurements_on_the_panel_and_done_sends_quit(tmp_path, monkeypatch):
    process = Mock()
    process.poll.return_value = None
    start = Mock(return_value=process)
    monkeypatch.setattr(home.subprocess, "Popen", start)
    monkeypatch.setattr(home, "Thread", Mock())
    app, panel, _ = make_app(tmp_path, monkeypatch, [])
    keys = dict(home.BENCH_KEYS)

    open_bench_row(app, "k1")
    assert app.page == "benchmark_confirm"
    assert any("Motor power OFF" in command for command in panel.commands)
    app.tap(*center(home.LAUNCH))
    command = start.call_args.args[0]
    assert command[command.index("--kind") + 1] == "k1"
    assert start.call_args.kwargs["stdin"] == home.subprocess.PIPE
    app.messages.put(json.dumps(dict(event="benchmark_prompt", mode="xy", title="Position 1",
                                     detail="Measure", done="Done")))
    app.service_runner()
    assert app.page == "benchmark_input"
    assert any('"Done"' in command for command in panel.commands)
    for value in ("120", "340.5"):
        for key in value:
            app.tap(*center(keys[key]))
        app.tap(*center(home.BENCH_NUMBER_NEXT))
    process.stdin.write.assert_called_once_with("120 340.5\n")
    app.messages.put(json.dumps(dict(event="benchmark_prompt", mode="xy", title="Position 2",
                                     detail="Measure", done="Done")))
    app.service_runner()
    app.tap(*center(home.BENCH_DONE))
    assert process.stdin.write.call_args.args == ("quit\n",)
    process.send_signal.assert_not_called()
    assert app.page == "benchmark_running"

    # Stop is the left half of the bottom row when Done is offered.
    app.messages.put(json.dumps(dict(event="benchmark_prompt", mode="xy", title="Position 3",
                                     detail="Measure", done="Done")))
    app.service_runner()
    app.tap(*center(home.BENCH_STOP_HALF))
    process.send_signal.assert_called_once_with(signal.SIGINT)

    app.messages.put(None)
    process.poll.return_value = 130
    app.service_runner()
    process.poll.return_value = None
    open_bench_row(app, "k4")
    assert app.page == "benchmark_confirm"
    assert any('"Motor ON - Start"' in command for command in panel.commands)
    app.tap(*center(home.LAUNCH))
    command = start.call_args.args[0]
    assert command[command.index("--kind") + 1] == "k4"
    assert start.call_args.kwargs["stdin"] == home.subprocess.PIPE
    app.messages.put(json.dumps(dict(event="benchmark_prompt", mode="continue", title="Home the gantry",
                                     detail="Clear", button="Home")))
    app.service_runner()
    assert any('"Home"' in command for command in panel.commands)
    app.tap(*center(home.BENCH_CAPTURE))
    assert process.stdin.write.call_args.args == ("\n",)
    app.messages.put(json.dumps(dict(event="benchmark_prompt", mode="xy", labels=["L", "R", "N", "F"],
                                     title="Stop 1/42 at B", detail="Gaps", done="Done")))
    app.service_runner()
    for value in ("10", "12", "9", "8.5"):
        for key in value:
            app.tap(*center(keys[key]))
        app.tap(*center(home.BENCH_NUMBER_NEXT))
    assert process.stdin.write.call_args.args == ("10 12 9 8.5\n",)


def test_k3_jetson_picks_a_model_and_counts_down_play(tmp_path, monkeypatch):
    process = Mock()
    process.poll.return_value = None
    start = Mock(return_value=process)
    monkeypatch.setattr(home.subprocess, "Popen", start)
    monkeypatch.setattr(home, "Thread", Mock())
    app, panel, _ = make_app(tmp_path, monkeypatch, [])

    open_bench_row(app, "k3-jetson")
    assert app.page == "models"
    app.tap(*center(home.model_row_box(0)))
    app.tap(*center(home.LAUNCH))
    command = start.call_args.args[0]
    assert command[command.index("--kind") + 1] == "k3-jetson"
    assert command[command.index("--seconds") + 1] == "90"
    assert command[command.index("--model") + 1].endswith("net_a.npz")
    assert start.call_args.kwargs["stdin"] is None
    assert any("Play the robot." in command for command in panel.commands)
    app.messages.put('{"event": "ready"}')
    app.service_runner()
    assert app.shown["benchmark_progress"].startswith("Playing")
    app.messages.put('{"event": "benchmark_phase", "phase": "analysis"}')
    app.service_runner()
    assert app.shown["benchmark_progress"] == "Analyzing log..."


def test_benchmark_prompts_fit_the_panel():
    paint = home.Painter(None, 0, 9)
    k1 = "Last 13.4 mm, 100% seen. Center: rail/wall to edge + radius. Done after 9+."
    k4 = "Gaps from the tape lines to the rim: L/R = -X/+X edge, N/F = -Y/+Y edge."
    for detail in (k1, k4):
        assert len(paint.wrap(detail, 240, 3)) <= 3 and "".join(paint.wrap(detail, 240, 3)).replace(" ", "") \
            == detail.replace(" ", "")
    for entry in home.BENCHMARKS:
        if entry.instructions:
            assert "".join(paint.wrap(entry.instructions, 240, 5)).replace(" ", "") \
                == entry.instructions.replace(" ", "")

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
    second_row = (100, home.MODEL_TOP + home.MODEL_STEP + 10)
    stop = center(home.STOP)
    app, panel, _ = make_app(tmp_path, monkeypatch,
                             [center(home.HOME_PLAY), second_row, center(home.LAUNCH), stop])
    app.run()
    start.assert_called_once_with(tmp_path / "launch.sh", Selection(tmp_path / "net_a.npz"), False)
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

from queue import Queue
import signal
from types import SimpleNamespace
from unittest.mock import Mock

from touchscreen import controller_picker as picker


def test_builtin_available_with_empty_or_missing_model_folder(tmp_path):
    assert picker.load_choices(tmp_path) == [picker.Selection(None)]
    assert picker.load_choices(tmp_path / 'missing') == [picker.Selection(None)]
    for name in ('z.npz', 'Deterministic.npz', 'a.npz', 'other.txt'):
        (tmp_path / name).touch()
    choices = picker.load_choices(tmp_path)
    assert [entry.name for entry in choices] == ['Deterministic', 'a.npz', 'Deterministic.npz', 'z.npz']
    assert choices[0].model is None
    assert choices[2].model == tmp_path / 'Deterministic.npz'


def test_launch_uses_default_play_modes_for_both_controllers(tmp_path, monkeypatch):
    monkeypatch.setenv('MODEL', 'stale.npz')
    monkeypatch.setenv('CONTROLLER', 'stale-mode')
    script = tmp_path / 'launch.sh'
    script.write_text('printf "%s\\n" "$CONTROLLER" "${MODEL-unset}" "$#" "$@"\n')
    model = tmp_path / 'a model.npz'
    expected = [(picker.Selection(None), 'deterministic\nunset\n0\n'),
                (picker.Selection(model), f'rl\n{model}\n0\n')]
    for selection, output in expected:
        process = picker.launch(script, selection, demo=False)
        stdout, _ = process.communicate(timeout=2)
        assert stdout == output
        assert process.returncode == 0


def test_starting_deterministic_shows_running_and_cancel_signals_same_child(tmp_path, monkeypatch):
    def tap(x, y):
        return b'\x67' + x.to_bytes(2, 'big') + y.to_bytes(2, 'big') + b'\x01'

    child = Mock()
    child.poll.side_effect = [None, 130]
    status = Mock()
    monkeypatch.setattr(picker, 'switch_names', lambda _: {})
    start = Mock(return_value=child)
    monkeypatch.setattr(picker, 'launch', start)
    monkeypatch.setattr(picker.Screen, 'status', status)
    monkeypatch.setattr(picker, 'Thread', Mock())
    monkeypatch.setattr(picker, 'touch_messages', lambda _, report_idle:
                        iter((tap(100, 80), tap(100, 450), tap(100, 440))))
    connection = Mock()
    launcher = tmp_path / 'launch.sh'
    args = SimpleNamespace(launcher=launcher, models=tmp_path, font=0, demo=False)
    picker.run_picker(connection, args)
    start.assert_called_once_with(launcher, picker.Selection(None), False)
    child.send_signal.assert_called_once_with(signal.SIGINT)
    status.assert_any_call('Running', 'Deterministic', 'Cancel')
    status.assert_any_call('Stopping', 'Waiting for runner cleanup', None)


def test_preserves_limit_switch_demo_and_runner_errors(tmp_path):
    process = picker.launch(tmp_path / 'unused.sh', picker.Selection(None), demo=True)
    messages = Queue()
    picker.output_lines(process, messages)
    assert process.wait(timeout=2) == 1
    status = picker.RunnerStatus({131072: 'top left'})
    while not messages.empty():
        status.consume(messages.get_nowait())
    assert status.eof
    assert status.detail(1) == 'Limit switch: top left. Limit switch interrupted motion'
    fresh = picker.RunnerStatus({})
    fresh.consume('Interception failed: Confirm the physical deterministic geometry')
    assert fresh.detail(1) == 'Confirm the physical deterministic geometry'


def test_motion_fault_returns_from_music_to_game(tmp_path, monkeypatch):
    def tap(x, y):
        return b'\x67' + x.to_bytes(2, 'big') + y.to_bytes(2, 'big') + b'\x01'

    child = Mock()
    child.poll.return_value = None
    status = Mock(spec=picker.RunnerStatus)
    status.eof = False
    status.paused = False
    status.detail.return_value = 'Limit switch'
    draw_status = Mock()
    draw_music = Mock()
    monkeypatch.setattr(picker, 'switch_names', lambda _: {})
    monkeypatch.setattr(picker, 'launch', Mock(return_value=child))
    monkeypatch.setattr(picker, 'RunnerStatus', Mock(return_value=status))
    monkeypatch.setattr(picker.Screen, 'status', draw_status)
    monkeypatch.setattr(picker.Screen, 'music', draw_music)
    monkeypatch.setattr(picker, 'Thread', Mock())
    music = Mock()
    music.update.return_value = False
    monkeypatch.setattr(picker, 'Music', Mock(return_value=music))

    def frames(_, report_idle):
        yield tap(100, 80)
        yield tap(100, 450)
        yield tap(200, 20)
        draw_music.assert_called_once()
        child.send_signal.assert_not_called()
        status.paused = True
        yield None
        draw_status.assert_called_with('Motion paused', 'Limit switch', 'Tap to acknowledge')

    monkeypatch.setattr(picker, 'touch_messages', frames)
    args = SimpleNamespace(launcher=tmp_path / 'launch.sh', models=tmp_path, font=0, demo=False)
    picker.run_picker(Mock(), args)
    child.send_signal.assert_called_once_with(signal.SIGINT)
    music.close.assert_called_once()

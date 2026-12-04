"""Exercise the real runner loop with deterministic camera and hardware stand-ins."""
import json
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pytest

from decision_making.hardware import run_policy as runner
from test_hardware_policy import Client, Controller, META, state


def test_center_requires_fresh_stopped_telemetry_and_empty_queue():
    c = Controller(Client(), META, state(moving=False, vx_mm_ms=0), clock=lambda: 10)
    mid = .33147
    assert not c.settled_at(mid, 10)
    c._receive(state(moving=False, vx_mm_ms=0), 10.01)
    assert c.settled_at(mid, 10.01)
    c.target(.5)
    assert not c.settled_at(mid, 10.01)
    c._service(10.01)
    assert not c.target(mid)
    c._receive(dict(id=10, status='ACCEPTED', t_ms=500), 10.02)
    assert c.target(mid)
    c._service(10.03)
    c._receive(dict(id=11, status='ACCEPTED', t_ms=500), 10.04)
    assert not c.settled_at(mid, 10.04)
    c._receive(state(moving=True, vx_mm_ms=0), 10.05)
    assert not c.settled_at(mid, 10.05)
    c._receive(state(moving=False, vx_mm_ms=0, x_mm=332.1), 10.06)
    assert not c.settled_at(mid, 10.06)
    c._receive(state(moving=False, vx_mm_ms=0), 10.07)
    assert c.settled_at(mid, 10.07)
    with pytest.raises(RuntimeError, match='Stale'):
        c.settled_at(mid, 11)


def simulate(monkeypatch, capsys, pucks, extra=(), settle=True, interrupt=False, quit_at=None, continuous=True, stale_camera=False, two_d=False, sensed=False):
    counts = dict(home=0, calibration=0, center=0, closed=0, camera_closed=0, frames=0)
    clock = [0.]
    def module(name, **attrs):
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))
    def home(*a, **kw):
        assert counts['calibration'] == 0
        counts['home'] += 1
    def calibrate(*a):
        assert counts['home'] == 1
        counts['calibration'] += 1
        return dict(matrix=np.eye(3).tolist(), image_size=[4, 4])
    class Camera:
        cap = object()
        reconnects = 0
        received = 0
        def __init__(self, *a): pass
        def open(self): pass
        def read(self, *a):
            counts['frames'] += 1
            clock[0] += .02
            self.received = clock[0] - (.2 if stale_camera else 0)
            if interrupt and counts['frames'] == 5: raise KeyboardInterrupt()
            return np.zeros((2, 2, 3))
        def close(self): counts['camera_closed'] += 1
    class Gantry:
        ser = None
        def __init__(self, **kw): pass
        def move_and_wait(self, *a, **kw):
            assert counts['home'] == counts['calibration'] == 1
        def close(self): counts['closed'] += 1
    class Control:
        def __init__(self, *a, workspace=None): pass
        def start(self): pass
        def heartbeat(self): pass
        def check(self): pass
        def drain_events(self): return []
        def target(self, x):
            if x == ([.33147, .207645] if two_d else .33147): counts['center'] += 1
            return True
        def settled_at(self, *a): return settle
        def snapshot(self, *a): return ((.33147, .207645, 0, 0), None)
        def close(self, force=False): counts['force'] = force
    class Policy:
        is_2d = two_d
        meta = dict(META, max_acceleration_x=7., max_acceleration_y=7.)
        if two_d:
            meta.update(interface='interception_2d_v3', y_min=.08, y_max=.6, contact_radius=.05)
        mid = .33147
        def __init__(self, *a): pass
        observation_size = 16 if sensed else 8
        def observation(self, *a, **kw):
            if sensed:
                assert kw['opponent'] == ((.18,1.15),True,0.)
                counts['fixed_observation'] = True
            return np.zeros(self.observation_size)
        def predict(self, *a): return [.5, -.5] if two_d else .5
        def target(self, *a): return [.45, .3] if two_d else .45
    samples = iter(pucks)
    class Tracker:
        def update(self, *a): return next(samples, None)
    monkeypatch.setattr(runner, 'Policy', Policy)
    monkeypatch.setattr(runner, 'Controller', Control)
    monkeypatch.setattr(runner, 'PuckTracker', Tracker)
    monkeypatch.setattr(runner.time, 'monotonic', lambda: clock[0])
    module('cv2', imshow=lambda *a: None, waitKey=lambda *a: ord('q') if counts['frames'] == quit_at else -1, destroyAllWindows=lambda: None)
    module('calibration', project=lambda *a: None)
    module('diagnostics', load_settings=lambda *a: ({'hsv': {}}, None))
    module('nano.vision', analyze_red=lambda *a: ([], None))
    module('puckIntercept.camera', LatestCamera=Camera)
    module('puckIntercept.intercept', auto_calibrate=calibrate)
    module('puckIntercept.processing', tracking_matrix=lambda *a: None, detector_settings=lambda *a: None)
    module('puckIntercept.controller', disable_stream=lambda *a: None, idle_state=lambda *a: {}, set_motion_limits=lambda *a, **kw: None)
    module('camera_contact', query=None, homed_session=lambda *a: (None, {'workspace_mm': dict(xmin=0, xmax=700, ymin=0, ymax=1400)}, None))
    module('gantry.home_pico', run=home)
    module('trajectory_planning.serial_controller', SerialGantry=Gantry)
    monkeypatch.setattr(sys, 'argv', ['run_policy', 'fake.npz', '--execute', '--port', 'fake', '--seconds', '2']+(['--continuous'] if continuous else [])+list(extra))
    error = None
    try:
        runner.main()
    except (RuntimeError, KeyboardInterrupt) as exc:
        error = exc
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{')]
    return counts, events, error


ABOVE = [.3, 1., 0, -1]
CROSS = [.3, .85, 0, -1]
OUT = [.3, .8, 0, 1]
NEAR = [.3, .32, 0, -1]


@pytest.mark.parametrize('ending', [OUT, NEAR])
def test_two_shots_and_fresh_rearming(monkeypatch, capsys, ending):
    counts, events, error = simulate(monkeypatch, capsys,
        [ABOVE, CROSS, ending, CROSS, None, ABOVE, CROSS, ending])
    assert error is None
    assert counts['home'] == counts['calibration'] == 1
    assert counts['center'] == 2
    assert counts['closed'] == counts['camera_closed'] == 1
    assert [e['shot_id'] for e in events if e['event'] == 'shot_started'] == [1, 2]
    assert [e['completed'] for e in events if e['event'] == 'trial_complete'] == [1, 2]
    assert len([e for e in events if e['event'] == 'ready_for_next_trial']) == 2


def test_horizon(monkeypatch, capsys):
    _, events, error = simulate(monkeypatch, capsys, [ABOVE]+[CROSS]*160, extra=['--seconds', '3.5'])
    assert error is None
    assert any(e['event'] == 'trial_complete' for e in events)


def test_center_timeout(monkeypatch, capsys):
    counts, _, error = simulate(monkeypatch, capsys, [ABOVE, CROSS, OUT], extra=['--seconds', '12'], settle=False)
    assert 'Return to center timed out' in str(error)
    assert counts['closed'] == 1


def test_tracking_loss_rearms(monkeypatch, capsys):
    counts, events, error = simulate(monkeypatch, capsys, [ABOVE, CROSS, None])
    assert error is None
    assert any(e['event'] == 'trial_lost' for e in events)
    assert any(e['event'] == 'ready_for_next_trial' for e in events)
    assert counts['closed'] == 1


def test_short_tracking_gap_recovers(monkeypatch, capsys):
    _, events, error = simulate(monkeypatch, capsys,
        [ABOVE, CROSS, None, None, CROSS, OUT])
    assert error is None
    decisions = [e for e in events if e['event'] == 'decision']
    assert any(e['puck_extrapolated'] for e in decisions)
    assert any(e['event'] == 'trial_complete' for e in events)


def test_coast_expires_without_extending_prediction_deadline():
    from decision_making.hardware.policy import PuckCoast
    coast = PuckCoast(.12)
    coast.update(1., [.3, .8, .1, -1.])
    predicted, age = coast.update(1.06, None)
    assert predicted == pytest.approx([.306, .74, .1, -1.])
    assert age == pytest.approx(.06)
    assert coast.update(1.121, None)[0] is None
    assert coast.update(.9, None)[0] is None
    measured = [.31, .7, .2, -.9]
    assert coast.update(1.14, measured)[0] == pytest.approx(measured)


def test_zero_grace_ends_trial_without_ending_session(monkeypatch, capsys):
    _, events, error = simulate(monkeypatch, capsys, [ABOVE, CROSS, None],
                           extra=['--tracking-grace-ms', '0'])
    assert error is None
    assert any(e['event'] == 'trial_lost' for e in events)


def test_start_on_approach_without_trigger_crossing(monkeypatch, capsys):
    _, events, error = simulate(monkeypatch, capsys, [CROSS, OUT, CROSS, OUT],
                               extra=['--start-on-approach'])
    assert error is None
    assert len([e for e in events if e['event'] == 'shot_started']) == 2


def test_visible_mode_controls_stationary_outgoing_and_past_horizon(monkeypatch, capsys):
    _, events, error = simulate(monkeypatch, capsys,
        [[.3, .5, 0, 0]]*10+[[.3, .5, 0, 1]]*180,
        extra=['--control-when-visible', '--seconds', '3.5'], two_d=True)
    assert error is None
    assert len([e for e in events if e['event'] == 'shot_started']) == 1
    assert not any(e['event'] == 'trial_complete' for e in events)
    assert any(e['elapsed_s'] > 3 for e in events if e['event'] == 'decision')


def test_visible_mode_does_not_interrupt_centering(monkeypatch, capsys):
    _, events, error = simulate(monkeypatch, capsys,
        [CROSS]+[None]*10+[CROSS]*40,
        extra=['--control-when-visible'], two_d=True, settle=False)
    assert error is None
    assert any(e['event'] == 'trial_lost' for e in events)
    assert len([e for e in events if e['event'] == 'shot_started']) == 1


def test_visible_mode_controls_only_defensive_side_without_crossing(monkeypatch, capsys):
    _, events, error = simulate(monkeypatch, capsys,
        [ABOVE]*5+[[.3, .5, 0, 0]]*5+[ABOVE]*5+[[.3, .5, 0, 1]]*5,
        extra=['--control-when-visible', '--seconds', '.4'], two_d=True)
    assert error is None
    decisions = [e for e in events if e['event'] == 'decision']
    assert decisions
    # Each synthetic frame advances time by 20 ms; opponent-side intervals are excluded.
    assert all(.119999 <= e['monotonic_s'] <= .200001 or .319999 <= e['monotonic_s'] <= .400001
               for e in decisions)


@pytest.mark.parametrize('interrupt,quit_at', [(True, None), (False, 5)])
def test_unlimited_cancellation_during_center(monkeypatch, capsys, interrupt, quit_at):
    counts, _, error = simulate(monkeypatch, capsys, [ABOVE, CROSS, OUT],
        extra=['--seconds', '0', '--preview'], settle=False, interrupt=interrupt, quit_at=quit_at)
    assert isinstance(error, KeyboardInterrupt) if interrupt else error is None
    assert counts['force'] and counts['camera_closed'] == 1


def test_launcher(tmp_path):
    script = Path(runner.__file__).with_name('run_continuous.sh')
    fake = tmp_path/'python3'
    fake.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    fake.chmod(0o755)
    import os
    env = dict(os.environ, PATH=str(tmp_path)+':'+os.environ['PATH'])
    model = tmp_path/'my model.npz'
    model.touch()
    for arg, expected in [('./my model.npz', model), (str(model), model),
                          ('interception_1d_banks.npz', script.parent/'models/bad/interception_1d_banks.npz')]:
        result = subprocess.run(['bash', str(script), arg, '--port', 'custom', '--seconds', '5'], cwd=str(tmp_path), env=env, text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        argv = result.stdout.splitlines()
        assert Path(argv[1]).resolve() == expected.resolve()
        assert '--continuous' in argv and argv[-4:] == ['--port', 'custom', '--seconds', '5']
    assert subprocess.run(['bash', str(script)], capture_output=True).returncode == 2
    assert subprocess.run(['bash', str(script), 'missing.npz'], capture_output=True).returncode == 2
    subprocess.run(['bash', '-n', str(script)], check=True)


@pytest.mark.parametrize('ending', [OUT, NEAR])
def test_single_shot_unchanged(monkeypatch, capsys, ending):
    counts, events, error = simulate(monkeypatch, capsys,
        [ABOVE, CROSS, ending, ABOVE, CROSS, ending], continuous=False)
    assert error is None
    assert counts['center'] == 0
    assert len([e for e in events if e['event'] == 'trial_complete']) == 1
    assert all('shot_id' not in e for e in events)


def test_stale_camera_aborts(monkeypatch, capsys):
    counts, _, error = simulate(monkeypatch, capsys, [], stale_camera=True)
    assert 'Camera frame too old' in str(error)
    assert counts['closed'] == counts['camera_closed'] == 1


def test_zero_duration_requires_continuous(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['run_policy', 'unused.npz', '--seconds', '0'])
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2


@pytest.mark.parametrize('ending', [OUT, [.3, .02, 0, -1]])
def test_2d_repeated_trials(monkeypatch, capsys, ending):
    counts, events, error = simulate(monkeypatch, capsys,
        [ABOVE, CROSS, NEAR, ending, ABOVE, CROSS, ending], two_d=True)
    assert error is None
    assert counts['center'] == 2
    assert counts['home'] == counts['calibration'] == 1
    assert not any(e['event'] == 'holding_final_target' for e in events)
    decisions = [e for e in events if e['event'] == 'decision']
    assert any(e['observation'] == [0]*8 for e in decisions)
    assert all(e['target_y_m'] == .3 and len(e['action']) == 2 for e in decisions)
    assert len([e for e in events if e['event'] == 'trial_complete']) == 2


def test_stationary_defender_serve_input(monkeypatch, capsys):
    counts, _, error = simulate(monkeypatch,capsys,[[.3,.35,0,0]]*5,two_d=True,sensed=True,
                                extra=('--control-when-visible','--stationary-opponent-m','.18','1.15'))
    assert error is None and counts['fixed_observation']

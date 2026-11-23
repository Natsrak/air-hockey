"""Deployment contract, export parity and bounded serial behavior (no hardware)."""
import ast
import json
from pathlib import Path
import sys
import time
import threading
import queue
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from decision_making.hardware.policy import Policy, Reference, PuckTracker
from decision_making.hardware.controller import Controller, validate_state
from decision_making.hardware.run_policy import verify_workspace

META = dict(format_version=1, interface='interception_1d_v3', hidden_sizes=[32, 32],
            x_min=.059864, x_max=.603076, max_speed=1.5, max_acceleration=7.,
            defense_y=.207645, episode_seconds=3., control_period=.02)


@pytest.fixture
def policy(tmp_path):
    rng = np.random.RandomState(2)
    arrays = dict(metadata=np.array(json.dumps(META)))
    for i, (ni, no) in enumerate(zip([8, 32, 32], [32, 32, 1])):
        arrays['w'+str(i)] = rng.normal(0, .1, (no, ni)).astype(np.float32)
        arrays['b'+str(i)] = rng.normal(0, .1, no).astype(np.float32)
    path = tmp_path/'policy.npz'
    np.savez(str(path), **arrays)
    return Policy(path)


def state(**updates):
    value = dict(type='state', homed=True, position_source='switch_homing',
                 moving=True, x_mm=331.47, y_mm=207.645, vx_mm_ms=.2, vy_mm_ms=0)
    value.update(updates)
    return value


def test_telemetry_uses_firmware_workspace_without_expanding_model_targets():
    meta = dict(META, interface='interception_2d_velocity_v5', action_size=4,
                y_min=.062245, y_max=.632445)
    workspace = dict(xmin=54.864, xmax=608.076, ymin=55.245, ymax=639.445)
    # The previous abort at Y=62 mm is within the physical workspace.
    assert validate_state(state(y_mm=62), meta, workspace)[1] == .062
    for key, value in [('x_mm', 54.864), ('x_mm', 608.076),
                       ('y_mm', 55.245), ('y_mm', 639.445)]:
        validate_state(state(**{key: value}), meta, workspace)
    for key, value in [('x_mm', 54.7), ('x_mm', 608.2),
                       ('y_mm', 55.1), ('y_mm', 639.6)]:
        with pytest.raises(RuntimeError, match='firmware workspace'):
            validate_state(state(**{key: value}), meta, workspace)
    with pytest.raises(RuntimeError, match='Unsafe controller state'):
        validate_state(state(limits=1), meta, workspace)
    controller = Controller(None, meta, state(), workspace=workspace)
    with pytest.raises(ValueError, match='Target outside trained workspace'):
        controller.target((.3, .06, 0., 0.))
    controller.state = state(y_mm=62)
    controller.snapshot(controller.state_at)
    controller.state = state(y_mm=55)
    with pytest.raises(RuntimeError, match='firmware workspace'):
        controller.snapshot(controller.state_at)


def test_numpy_actor_matches_torch(policy):
    torch = pytest.importorskip('torch')
    for observation in np.random.RandomState(3).normal(size=(100, 8)):
        expected = torch.tensor(observation, dtype=torch.float32)
        for w, b in policy.layers:
            expected = torch.tanh(torch.tensor(w) @ expected+torch.tensor(b))
        assert policy.predict(observation) == pytest.approx(expected.item(), abs=2e-6)
    assert policy.meta['max_acceleration_x'] == policy.meta['max_acceleration_y'] == 7.
    assert policy.target(-1) == pytest.approx(META['x_min'])
    assert policy.target(1) == pytest.approx(META['x_max'])
    with pytest.raises(ValueError):
        policy.predict([float('nan')]*8)


def test_observation_matches_training_during_preemption(policy):
    pytest.importorskip('mujoco')
    from decision_making.rl.interception_env import InterceptionEnv
    env = InterceptionEnv(randomize_mallet=True)
    try:
        expected, _ = env.reset(seed=21)
        for action in [0.8, -.8, .5, -.3, 0.]:
            s = env.physics.get_state()
            puck, mallet = env._sensor_values()
            actual = policy.observation(puck, mallet, None, s['time'])
            np.testing.assert_array_equal(actual, expected)
            expected, _, _, _, _ = env.step([action])
    finally:
        env.close()


def test_reference_continuous_preemption_and_endpoint():
    r = Reference(.3)
    r.accept(.5, 10, 1)
    before = r.state(10.4)
    r.accept(.1, 10.4, .8)
    assert r.state(10.4)[:2] == pytest.approx(before[:2])
    assert r.state(12) == (.1, 0., .1, 0.)
    with pytest.raises(ValueError):
        r.accept(.2, 12, 0)


def test_tracker_loss_gap_and_bank_velocity():
    t = PuckTracker()
    assert t.update(1, [.3, 1.]) is None
    assert t.update(1.02, [.302, .98]) == pytest.approx([.302, .98, .1, -1])
    assert t.update(1.03, None) is None
    assert t.update(1.04, [.3, .96]) is None
    assert t.update(1.3, [.3, .7]) is None
    t = PuckTracker()
    for i in range(10):
        result = t.update(2+i*.01, [.6-i*.005, 1-i*.01])
    assert result[2:] == pytest.approx([-.5, -1])


class Serial:
    def __init__(self):
        self.writes = []
        self.incoming = queue.Queue()
        self.timeout = .005

    def write(self, data):
        self.writes.append(json.loads(data))

    def flush(self):
        pass

    def readline(self):
        try:
            return self.incoming.get(timeout=self.timeout)
        except queue.Empty:
            return b''


class Client:
    def __init__(self):
        self.ser = Serial()
        self.next_id = 10
        self.safety_recovery_active = False
        self.stops = []

    def observe_response(self, message):
        if isinstance(message, dict) and message.get('reason') == 'limit_switch':
            self.safety_recovery_active = True

    def stop(self, force=False):
        if force or not self.safety_recovery_active:
            self.stops.append(force)


def test_one_outstanding_and_reference_only_on_acceptance():
    c = Controller(Client(), META, state(), clock=lambda: 10)
    assert c.target(.5)
    c._service(10)
    assert not c.target(.1)
    assert c.reference.target == pytest.approx(.33147)
    packet = c.client.ser.writes[-1]
    assert packet == dict(id=10, cmd='MOVE', x_mm=500., y_mm=207.645, v_mm_ms=0, t_ms=0)
    c._receive(dict(id=9, status='PREEMPTED'), 10.005)
    assert c.pending is not None
    c._receive(dict(id=10, status='ACCEPTED', t_ms=500), 10.01)
    assert c.reference.target == .5
    assert c.target(.1)
    c._service(10.02)
    previous = c.reference.target
    with pytest.raises(RuntimeError, match='rejected'):
        c._receive(dict(id=11, status='ERROR', reason='infeasible'), 10.03)
    assert c.reference.target == previous


@pytest.mark.parametrize('override', [dict(homed=False), dict(limits=1), dict(faults=2),
    dict(homing=True), dict(position_source='SET_POS'), dict(y_mm=220), dict(x_mm=float('nan'))])
def test_unsafe_states_rejected(override):
    with pytest.raises(RuntimeError):
        validate_state(state(**override), META)


def test_watchdog_stops_without_main_thread():
    client = Client()
    c = Controller(client, META, state(), timeout=.03)
    c.start()
    c.thread.join(timeout=.5)
    assert not c.thread.is_alive()
    assert client.stops == [False]
    with pytest.raises(RuntimeError, match='watchdog'):
        c.check()


def test_timeout_no_retry_and_recovery_preserved():
    client = Client()
    c = Controller(client, META, state(), clock=lambda: 10)
    c.target(.5)
    c._service(10)
    c.heartbeat_at = c.state_at = 10.2
    with pytest.raises(RuntimeError, match='acknowledgement'):
        c._service(10.2)
    assert len(client.ser.writes) == 1
    client.ser.incoming.put(b'{"status":"ERROR","reason":"limit_switch"}\n')
    c.start()
    c.thread.join(timeout=.5)
    assert client.safety_recovery_active and not client.stops


def test_workspace_and_runtime_python36_syntax():
    verify_workspace(META, dict(xmin=59.864, xmax=603.076, ymin=100, ymax=600))
    with pytest.raises(ValueError):
        verify_workspace(META, dict(xmin=100, xmax=600, ymin=100, ymax=600))
    for name in ('policy.py', 'controller.py', 'run_policy.py'):
        ast.parse((Path(__file__).parents[1]/'hardware'/name).read_text(), feature_version=(3, 6))


def test_serial_partial_lines_are_reassembled():
    client = Client()
    c = Controller(client, META, state(), timeout=.3)
    packet = (json.dumps(state(x_mm=400))+'\n').encode()
    client.ser.incoming.put(packet[:20])
    client.ser.incoming.put(packet[20:])
    c.start()
    deadline = time.monotonic()+.2
    while c.state['x_mm'] != 400 and time.monotonic() < deadline:
        time.sleep(.002)
    c.close()
    c.check()
    assert c.state['x_mm'] == 400
    assert not c.receive_buffer


@pytest.mark.parametrize('environment,actions', [('interception_1d_banks', 1), ('interception_2d', 2)])
@pytest.mark.parametrize('legacy', [False, True])
def test_export_round_trip_and_unsupported_checkpoint(tmp_path, environment, actions, legacy):
    torch = pytest.importorskip('torch')
    pytest.importorskip('mujoco')
    from decision_making.hardware.export_policy import export
    from decision_making.rl.networks import ActorCritic
    from decision_making.rl.train_ppo import _resolve_config
    config = _resolve_config(json.loads((Path(__file__).parents[1]/('rl/configs/'+environment+'.json')).read_text()))
    if legacy:
        limits = config['environment_kwargs']['limits']
        limits.pop('max_acceleration_x')
        limits.pop('max_acceleration_y')
        limits['max_acceleration'] = 7.
    network = ActorCritic(8, actions)
    source, destination = tmp_path/'source.pt', tmp_path/'actor.npz'
    checkpoint = dict(format_version=1, config=config, agent=dict(network=network.state_dict()),
                      environment_steps=0, best_success_rate=0.)
    torch.save(checkpoint, source)
    result = export(source, destination)
    assert result['maximum_action_error'] < 2e-6
    assert result['observations_checked'] > 10
    loaded = Policy(destination)
    assert loaded.meta['control_period'] == .02
    assert loaded.meta['max_acceleration'] == (7. if legacy else 11.)
    assert loaded.meta['max_acceleration_x'] == (7. if legacy else 11.)
    assert loaded.meta['max_acceleration_y'] == 7.
    with pytest.raises(FileExistsError):
        export(source, destination)
    config['environment_kwargs']['continuous'] = True
    torch.save(checkpoint, source)
    with pytest.raises(ValueError, match='single-shot'):
        export(source, tmp_path/'unsupported.npz')
    assert not (tmp_path/'unsupported.npz').exists()


@pytest.mark.parametrize('environment,defense_y', [('match_2d', .066), ('return_2d', .100)])
def test_goal_aware_xy_export_is_available_for_offline_inference(tmp_path, monkeypatch, capsys,
                                                                environment, defense_y):
    torch = pytest.importorskip('torch')
    pytest.importorskip('mujoco')
    from decision_making.hardware.export_policy import export
    from decision_making.hardware.run_policy import main
    from decision_making.rl.networks import ActorCritic
    from decision_making.rl.train_ppo import _resolve_config

    config_path = Path(__file__).parents[1] / 'rl/configs' / (environment + '.json')
    config = json.loads(config_path.read_text())
    config['environment_kwargs'].update(defense_y=defense_y, action_mode='xy')
    if environment == 'match_2d':
        config['environment_kwargs']['episode_seconds'] = .1
    config.pop('observation_schema', None)
    config = _resolve_config(config)
    source, destination = tmp_path/'policy.pt', tmp_path/'policy.npz'
    network = ActorCritic(12, 2, tuple(config['network']['hidden_sizes']))
    torch.save(dict(format_version=1, config=config, agent=dict(network=network.state_dict()),
                    environment_steps=0, best_success_rate=0.), source)

    result = export(source, destination)
    assert result['maximum_action_error'] <= 2e-6
    assert result['observations_checked'] > 10
    policy = Policy(destination)
    assert policy.meta['interface'] == environment + '_v4'
    assert policy.meta['observation_schema'] == 'goal_v1'
    assert policy.meta['defense_y'] == defense_y
    assert len(policy.predict(np.zeros(12))) == 2
    assert policy.target([-1, 1]) == pytest.approx([policy.meta['x_min'], policy.meta['y_max']])

    monkeypatch.setattr(sys, 'argv', ['run_policy', str(destination), '--execute', '--port', 'unused'])
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 2
    assert 'offline inference only' in capsys.readouterr().err


def test_xy_controller_bounds_and_settling():
    meta = dict(META, interface='interception_2d_v3', y_min=.08, y_max=.6)
    client = Client()
    c = Controller(client, meta, state(), clock=lambda: 10)
    assert c.target([.4, .4])
    c._service(10)
    assert client.ser.writes[-1]['y_mm'] == 400
    assert not c.target([.3, .3])
    c._receive(dict(id=10, status='ACCEPTED', t_ms=500), 10.01)
    assert c.y_reference.state(10.5)[0] == .4
    c._receive(state(x_mm=400, y_mm=401, vx_mm_ms=0, moving=False), 10.02)
    assert not c.settled_at([.4, .4], 10.02)
    c._receive(state(x_mm=400, y_mm=400, vx_mm_ms=0, moving=False), 10.03)
    assert c.settled_at([.4, .4], 10.03)
    with pytest.raises(ValueError):
        c.target([.4, .7])
    with pytest.raises(RuntimeError):
        validate_state(state(y_mm=700), meta)
    with pytest.raises(RuntimeError, match='Stale'):
        c.snapshot(11)
    with pytest.raises(ValueError):
        verify_workspace(meta, dict(xmin=0, xmax=700, ymin=0, ymax=500))


def test_xy_policy_units_and_actions(tmp_path):
    meta = dict(META, interface='interception_2d_v3', y_min=.08, y_max=.6, contact_radius=.05)
    arrays = dict(metadata=np.array(json.dumps(meta)))
    for i, (ni, no) in enumerate(zip([8, 32, 32], [32, 32, 2])):
        arrays['w'+str(i)] = np.zeros((no, ni), dtype=np.float32)
        arrays['b'+str(i)] = np.zeros(no, dtype=np.float32)
    path = tmp_path/'xy.npz'
    np.savez(str(path), **arrays)
    p = Policy(path)
    assert p.predict(np.zeros(8)) == [0, 0]
    assert p.target([-1, 1]) == pytest.approx([meta['x_min'], .6])
    np.testing.assert_array_equal(p.observation([1, 2, 3, 4], [5, 6, 7, 8], None, 0), range(1, 9))
    for invalid in ([1], [0, float('nan')], [0, 2]):
        with pytest.raises(ValueError):
            p.target(invalid)
    meta['y_max'] = .01
    arrays['metadata'] = np.array(json.dumps(meta))
    np.savez(str(path), **arrays)
    with pytest.raises(ValueError):
        Policy(path)

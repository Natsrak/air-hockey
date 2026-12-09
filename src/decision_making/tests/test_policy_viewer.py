# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Checkpoint/environment compatibility and playback without opening a GUI."""
from pathlib import Path
from queue import SimpleQueue

import numpy as np
import pytest

from decision_making.rl.ppo_agent import PPOAgent
from decision_making.rl.evaluate import load_agent
from decision_making.rl.train_ppo import DEFAULT_CONFIG, load_config, make_env, save_checkpoint
from decision_making.visualization.view_policy import play, resolve_checkpoint


@pytest.mark.parametrize('config_path', sorted(DEFAULT_CONFIG.parent.glob('*.json')),
                         ids=lambda p: p.stem)
def test_all_configs_load_and_play(tmp_path, config_path):
    config = load_config(config_path)
    env = make_env(config)
    try:
        agent = PPOAgent(env.observation_space.shape[0], env.action_space.shape[0], config)
        checkpoint = tmp_path / 'checkpoints' / 'best.pt'
        save_checkpoint(checkpoint, agent, config, environment_steps=0, update_count=0,
                        best_success_rate=0.)
    finally:
        env.close()
    loaded, saved = load_agent(resolve_checkpoint(tmp_path))
    env = make_env(saved)
    try:
        before = {k: v.clone() for k, v in loaded.network.state_dict().items()}
        results = play(loaded, env, saved['environment'], episodes=2, seed_start=10)
        assert [r['seed'] for r in results] == [10, 11]
        assert all(np.isfinite(r['reward']) for r in results)
        assert len(loaded.buffer) == 0
        for key, value in loaded.network.state_dict().items():
            assert (before[key] == value).all()
        assert not loaded.network.training
    finally:
        env.close()


def test_checkpoint_selection(tmp_path):
    folder = tmp_path / 'checkpoints'
    folder.mkdir()
    latest = folder / 'latest.pt'
    latest.touch()
    assert resolve_checkpoint(tmp_path, 'latest') == latest
    assert resolve_checkpoint(folder, 'latest') == latest
    assert resolve_checkpoint(latest) == latest
    with pytest.raises(FileNotFoundError, match='--checkpoint latest'):
        resolve_checkpoint(tmp_path)


@pytest.mark.parametrize('reset_options', [None, dict(
    puck_position=(.04, .65), puck_velocity=(0., -.5), mallet_x=.33)])
def test_viewer_sync_and_replay_controls(monkeypatch, reset_options):
    from decision_making.visualization import view_policy
    monkeypatch.setattr(view_policy.time, 'sleep', lambda _: None)
    config = load_config(DEFAULT_CONFIG)
    config['environment_kwargs']['episode_seconds'] = .02
    env = make_env(config)
    commands = SimpleQueue()
    class Viewer:
        frames = 0
        def is_running(self):
            return self.frames < 6
        def set_texts(self, texts):
            assert 'P pause' in texts[2]
        def sync(self):
            self.frames += 1
            # Replay same seed, skip to next seed, pause, resume, quit.
            commands.put(ord({1: 'R', 2: 'N', 3: 'P', 4: 'P', 5: 'Q'}.get(self.frames, 'Q')))
    class Agent:
        def predict(self, obs):
            return np.zeros(1)
    try:
        results = play(Agent(), env, config['environment'], viewer=Viewer(),
                       commands=commands, episodes=0, hold_seconds=100, reset_options=reset_options)
        assert [r['seed'] for r in results] == [10000, 10000, 10001]
        if reset_options is not None:
            assert results[0]['info']['state'] == results[1]['info']['state']
            assert results[0]['info']['state'] == results[2]['info']['state']
    finally:
        env.close()


def custom_args(**overrides):
    from argparse import Namespace
    values = dict(rail=None, rail_gap=None, launch_y=None, shot_speed=None,
                  puck_position=None, puck_velocity=None, mallet_x=None, seed_start=10000)
    values.update(overrides)
    return Namespace(**values)


@pytest.mark.parametrize('rail', ['left', 'right'])
def test_rail_shot_and_deterministic_replay(rail):
    from decision_making.rl.interception_env import InterceptionEnv
    from decision_making.visualization.view_policy import shot_options
    env = InterceptionEnv(randomize_mallet=True)
    class Agent:
        def predict(self, obs):
            return np.zeros(1)
    try:
        options = shot_options(custom_args(rail=rail), env, 'interception_1d')
        table = env.physics.model.geom('table')
        radius = env.physics.model.geom_size[env.puck_geom, 0]
        edge = table.pos[0] + (-table.size[0] if rail == 'left' else table.size[0])
        assert abs(options['puck_position'][0] - edge) == pytest.approx(radius + .005)
        assert options['puck_position'][1] == .65
        assert options['puck_velocity'] == (0., -.5)
        assert options['mallet_x'] == pytest.approx((env.limits.x_min + env.limits.x_max) / 2)
        first = play(Agent(), env, 'interception_1d', episodes=2, reset_options=options)
        replay = play(Agent(), env, 'interception_1d', episodes=1, reset_options=options)
        assert first[0] == replay[0]
        assert first[0]['info']['state'] == first[1]['info']['state']
    finally:
        env.close()


@pytest.mark.parametrize('overrides,match', [
    ({'rail': 'left', 'puck_position': (.1, .65)}, 'cannot be combined'),
    ({'rail_gap': .005}, 'require --rail'),
    ({'puck_position': (.1, .65)}, 'Provide both'),
    ({'rail': 'left', 'rail_gap': -1}, 'rail-gap'),
    ({'rail': 'left', 'rail_gap': 1}, 'rail-gap'),
    ({'rail': 'left', 'shot_speed': 0}, 'shot-speed'),
    ({'rail': 'left', 'shot_speed': float('nan')}, 'shot-speed'),
    ({'rail': 'left', 'launch_y': float('inf')}, 'finite'),
    ({'rail': 'left', 'launch_y': .01}, 'inside the table'),
    ({'puck_position': (-1, .65), 'puck_velocity': (0, -.5)}, 'inside the table'),
    ({'puck_position': (.1, .65), 'puck_velocity': (0, .5)}, 'negative vy'),
    ({'mallet_x': 100}, 'outside motion limits'),
])
def test_invalid_custom_shots(overrides, match):
    from decision_making.rl.interception_env import InterceptionEnv
    from decision_making.visualization.view_policy import shot_options
    env = InterceptionEnv()
    try:
        with pytest.raises(ValueError, match=match):
            shot_options(custom_args(**overrides), env, 'interception_1d')
    finally:
        env.close()


def test_explicit_shot_and_unsupported_environments():
    from decision_making.rl.interception_env import InterceptionEnv
    from decision_making.visualization.view_policy import shot_options
    env = InterceptionEnv()
    args = custom_args(puck_position=(.1, .7), puck_velocity=(.1, -.8), mallet_x=.2)
    try:
        options = shot_options(args, env, 'interception_1d')
        assert options == dict(puck_position=(.1, .7), puck_velocity=(.1, -.8), mallet_x=.2)
        with pytest.raises(ValueError, match='single-shot interception_1d'):
            shot_options(args, env, 'interception_2d')
        env.continuous = True
        with pytest.raises(ValueError, match='single-shot interception_1d'):
            shot_options(args, env, 'interception_1d')
    finally:
        env.close()

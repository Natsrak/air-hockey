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


def test_viewer_sync_and_replay_controls(monkeypatch):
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
                       commands=commands, episodes=0, hold_seconds=100)
        assert [r['seed'] for r in results] == [10000, 10000, 10001]
    finally:
        env.close()

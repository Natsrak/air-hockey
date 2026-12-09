# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Training helper contracts; train() deliberately remains an exercise."""
import copy
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from decision_making.rl.ppo_agent import PPOAgent
from decision_making.rl.rollout_buffer import RolloutBuffer
from decision_making.rl.train_ppo import (
    DEFAULT_CONFIG, collect_rollout, create_run_directory, load_checkpoint,
    load_config, make_env, save_checkpoint,
)


def small_config():
    config = load_config(DEFAULT_CONFIG)
    config['ppo'].update(rollout_steps=5, batch_size=2, update_epochs=2)
    return config


@pytest.mark.parametrize('environment,obs_size,action_size', [
    ('interception_1d', 8, 1), ('interception_2d', 8, 2), ('return_2d', 12, 2),
])
def test_real_environment_update_and_checkpoint(tmp_path, environment, obs_size, action_size):
    config = small_config()
    config['environment'] = environment
    config['interface_version'] = 4 if environment == 'return_2d' else 3
    env = make_env(config)
    try:
        agent = PPOAgent(obs_size, action_size, config)
        observation, _ = env.reset(seed=0)
        result = collect_rollout(agent, env, observation, 0., 0, 5)
        assert len(agent.buffer) == 5
        assert result[0].shape == (obs_size,)
        metrics = agent.update()
        assert all(np.isfinite(value) for value in metrics.values())
        assert len(agent.buffer) == 0
        prediction = agent.predict(result[0])
        path = tmp_path / 'latest.pt'
        save_checkpoint(path, agent, config, environment_steps=5,
                        update_count=1, best_success_rate=0.)
        expected = (random.random(), np.random.random(), torch.rand(3), agent.rng.random())
        resumed_config = copy.deepcopy(config)
        resumed_config['training']['total_steps'] += 100
        restored = PPOAgent(obs_size, action_size, resumed_config)
        counters = load_checkpoint(path, restored, resumed_config)
        assert counters == dict(environment_steps=5, update_count=1, best_success_rate=0.,
                                early_stopping_streak=0)
        np.testing.assert_array_equal(restored.predict(result[0]), prediction)
        assert random.random() == expected[0]
        assert np.random.random() == expected[1]
        torch.testing.assert_close(torch.rand(3), expected[2], rtol=0, atol=0)
        assert restored.rng.random() == expected[3]
        assert restored.optimizer.state_dict()['state']
        # Configuration rejection happens before parameters are changed.
        incompatible = copy.deepcopy(config)
        incompatible['ppo']['gamma'] = 0.5
        before = copy.deepcopy(restored.network.state_dict())
        with pytest.raises(ValueError, match='incompatible'):
            load_checkpoint(path, restored, incompatible)
        for key, value in before.items():
            torch.testing.assert_close(restored.network.state_dict()[key], value)
    finally:
        env.close()


def test_terminal_timeout_and_observation_reuse():
    class Env:
        def __init__(self):
            self.obs = np.array([0.], dtype=np.float32)
            self.count = 0
        def step(self, action):
            self.count += 1
            self.obs[:] = self.count
            return self.obs, 1., self.count == 1, self.count == 2, {'outcome': 'end'}
        def reset(self):
            self.obs[:] = 0
            return self.obs, {}

    class Agent:
        def __init__(self):
            self.buffer = RolloutBuffer(3)
        def action_select(self, obs):
            return SimpleNamespace(action=np.zeros(1), raw_action=np.zeros(1),
                                   log_prob=0., value=0.)
        def value(self, obs):
            return float(obs[0] * 10)
        def store_transition(self, transition):
            self.buffer.add(transition)

    agent, env = Agent(), Env()
    observation, episode_return, length, completed = collect_rollout(
        agent, env, env.obs, 0., 0, 3)
    assert [t.next_value for t in agent.buffer.transitions] == [0., 20., 30.]
    assert [t.observation.item() for t in agent.buffer.transitions] == [0., 0., 0.]
    assert len(completed) == 2
    assert episode_return == 1. and length == 1 and observation.item() == 3
    with pytest.raises(ValueError, match='capacity'):
        collect_rollout(agent, env, observation, episode_return, length, 1)
    assert env.count == 3


def test_config_validation_and_run_isolation(tmp_path):
    config = small_config()
    assert config['environment_kwargs']['render_mode'] is None
    assert 'max_speed' in config['environment_kwargs']['limits']
    first = create_run_directory(config, output_root=tmp_path)
    second = create_run_directory(config, output_root=tmp_path,
                                  resumed_from=first / 'checkpoints/latest.pt')
    assert first != second
    assert json.loads((first / 'config.json').read_text()) == config
    metadata = json.loads((second / 'metadata.json').read_text())
    assert metadata['resumed_from'] == str(first / 'checkpoints/latest.pt')
    assert metadata['source_sha256']
    assert (first / 'metrics.csv').read_text().startswith('environment_steps,update_count')
    for section, key, value in [('ppo', 'batch_size', True),
                                ('ppo', 'gamma', float('nan')),
                                ('environment_kwargs', 'render_mode', 'human')]:
        bad = copy.deepcopy(config)
        bad[section][key] = value
        path = tmp_path / 'bad.json'
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load_config(path)


@pytest.mark.parametrize('device', ['cpu', pytest.param('mps', marks=pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason='MPS unavailable'))])
def test_train_evaluate_resume_end_to_end(tmp_path, device):
    from decision_making.rl.train_ppo import train
    from decision_making.rl.evaluate import load_agent, evaluate

    config = small_config()
    config['environment_kwargs']['episode_seconds'] = 0.04
    config['training'].update(total_steps=7, evaluation_episodes=2,
                              evaluate_every_updates=10, checkpoint_every_updates=1)
    run = train(config, output_root=tmp_path, device=device)
    with (run / 'metrics.csv').open() as stream:
        import csv
        rows = list(csv.DictReader(stream))
    assert [int(row['environment_steps']) for row in rows] == [5, 7]
    assert rows[0]['success_rate'] == ''
    assert rows[-1]['success_rate'] != ''
    assert float(rows[-1]['elapsed_seconds']) > 0
    assert float(rows[-1]['steps_per_second']) > 0
    assert float(rows[-1]['estimated_remaining_seconds']) == 0
    summary = json.loads((run / 'summary.json').read_text())
    assert summary['session_environment_steps'] == 7
    assert summary['elapsed_seconds'] >= float(rows[-1]['elapsed_seconds'])
    assert summary['steps_per_second'] == pytest.approx(7 / summary['elapsed_seconds'])
    assert (run / 'checkpoints/best.pt').exists()
    assert (run / 'checkpoints/step_000000007.pt').exists()
    checkpoint = run / 'checkpoints/latest.pt'
    # Accelerated checkpoints must also load on CPU for portable evaluation.
    agent, saved_config = load_agent(checkpoint, device='cpu')
    env = make_env(saved_config)
    try:
        first = evaluate(agent, env, [10000, 10001])
        second = evaluate(agent, env, [10000, 10001])
        assert first == second
        assert not agent.network.training
        assert len(agent.buffer) == 0
    finally:
        env.close()
    config['training']['total_steps'] = 9
    resumed = train(config, resume=checkpoint, output_root=tmp_path, device=device)
    state = torch.load(resumed / 'checkpoints/latest.pt', weights_only=False, map_location='cpu')
    assert state['environment_steps'] == 9
    assert state['update_count'] == 3
    assert resumed != run
    summary = json.loads((resumed / 'summary.json').read_text())
    assert summary['session_environment_steps'] == 2
    assert summary['steps_per_second'] == pytest.approx(2 / summary['elapsed_seconds'])
    if device == 'mps':
        assert state['rng']['mps'] is not None


def test_unavailable_device_fails_before_creating_run(tmp_path, monkeypatch):
    from decision_making.rl.train_ppo import train
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    with pytest.raises(ValueError, match='MPS was requested'):
        train(small_config(), output_root=tmp_path, device='mps')
    assert not list(tmp_path.iterdir())


def test_evaluation_schedule_does_not_change_training(tmp_path):
    from decision_making.rl.train_ppo import train
    config = small_config()
    config['environment_kwargs']['episode_seconds'] = 0.04
    config['training'].update(total_steps=7, evaluation_episodes=2,
                              evaluate_every_updates=1)
    first = train(config, output_root=tmp_path)
    config['training']['evaluate_every_updates'] = 10
    second = train(config, output_root=tmp_path)
    states = [torch.load(run / 'checkpoints/latest.pt', weights_only=False,
                         map_location='cpu') for run in (first, second)]
    for key, value in states[0]['agent']['network'].items():
        torch.testing.assert_close(value, states[1]['agent']['network'][key], rtol=0, atol=0)
    torch.testing.assert_close(states[0]['rng']['torch'], states[1]['rng']['torch'],
                               rtol=0, atol=0)


def test_early_stopping_warmup_reset_and_checkpoint(tmp_path, monkeypatch):
    from decision_making.rl.train_ppo import train
    from decision_making.rl import evaluate as evaluation_module
    config = small_config()
    config['training'].update(total_steps=60, evaluate_every_updates=1,
                              checkpoint_every_updates=100)
    config['early_stopping'] = dict(enabled=True, target_success_rate=.98,
                                    consecutive_evaluations=2, minimum_steps=10)
    scores = iter([1., 1., 0.5, 1., 1.])
    def evaluate(*args):
        return dict(success_rate=next(scores), mean_return=0., mean_length=1., timeout_rate=0.)
    monkeypatch.setattr(evaluation_module, 'evaluate', evaluate)
    run = train(config, output_root=tmp_path)
    summary = json.loads((run / 'summary.json').read_text())
    assert summary['environment_steps'] == 25
    assert summary['stop_reason'] == 'target_success_rate_reached'
    checkpoint = run / 'checkpoints/latest.pt'
    state = torch.load(checkpoint, weights_only=False)
    assert state['early_stopping_streak'] == 2
    assert state['environment_steps'] == 25
    assert (run / 'checkpoints/best.pt').exists()
    # A satisfied streak is preserved; resume must not take another update.
    resumed = train(config, resume=checkpoint, output_root=tmp_path)
    assert json.loads((resumed / 'summary.json').read_text())['environment_steps'] == 25
    summary = json.loads((resumed / 'summary.json').read_text())
    assert summary['session_environment_steps'] == 0
    assert summary['steps_per_second'] == 0
    # Changing the stopping rule is permitted and resets accumulated evidence.
    changed = copy.deepcopy(config)
    changed['early_stopping']['enabled'] = False
    agent = PPOAgent(8, 1, changed)
    restored = load_checkpoint(checkpoint, agent, changed)
    assert restored['early_stopping_streak'] == 0


def test_legacy_checkpoint_can_enable_early_stopping(tmp_path):
    config = small_config()
    agent = PPOAgent(8, 1, config)
    path = tmp_path / 'old.pt'
    save_checkpoint(path, agent, config, environment_steps=0, update_count=0,
                    best_success_rate=0.)
    state = torch.load(path, weights_only=False)
    state['config'].pop('early_stopping')
    state.pop('early_stopping_streak')
    torch.save(state, path)
    config['early_stopping'] = dict(enabled=True)
    restored = load_checkpoint(path, agent, config)
    assert restored['early_stopping_streak'] == 0


@pytest.mark.parametrize('early', [dict(enabled=1), dict(minimum_steps=-1),
                                  dict(target_success_rate=1.1),
                                  dict(consecutive_evaluations=0)])
def test_invalid_early_stopping(tmp_path, early):
    config = small_config()
    config['early_stopping'] = early
    path = tmp_path / 'invalid.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        load_config(path)


@pytest.mark.parametrize('dimension,size', [('1d', 8), ('2d', 8)])
def test_recovery_training_config_and_checkpoint(tmp_path, dimension, size):
    from decision_making.rl.train_ppo import train
    from decision_making.rl.evaluate import load_agent
    config = load_config(DEFAULT_CONFIG.with_name(f'interception_{dimension}_recovery.json'))
    config['ppo'].update(rollout_steps=4, batch_size=2, update_epochs=1)
    config['environment_kwargs']['episode_seconds'] = .1
    config['training'].update(total_steps=4, evaluation_episodes=1)
    run = train(config, output_root=tmp_path, device='cpu')
    agent, restored = load_agent(run/'checkpoints/latest.pt')
    env = make_env(restored)
    try:
        obs, info = env.reset(seed=8)
        assert obs.shape == (size,)
        assert agent.predict(obs).shape == env.action_space.shape
        assert info['shot']['shot_type'] in ('direct', 'left_bank', 'right_bank')
    finally:
        env.close()

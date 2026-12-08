# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Semantic actor transfer, fresh training state and provenance across resumes."""
import csv
import hashlib
import json

import numpy as np
import pytest
import torch

from decision_making.rl.ppo_agent import PPOAgent
from decision_making.rl.train_ppo import (
    DEFAULT_CONFIG, collect_rollout, load_checkpoint, load_config, make_env,
    save_checkpoint, train,
)
from decision_making.rl.transfer import (
    ActionField, ObservationField, copy_actor,
    select_adapter, transfer_checkpoint,
)


def config_for(name):
    config = load_config(DEFAULT_CONFIG.with_name(name + '.json'))
    config['ppo'].update(rollout_steps=4, batch_size=2, update_epochs=1)
    config['training'].update(total_steps=4, evaluation_episodes=2,
                              evaluate_every_updates=1, checkpoint_every_updates=1)
    config['early_stopping']['enabled'] = False
    return config


def agent_for(config):
    env = make_env(config)
    try:
        return PPOAgent(env.observation_space.shape[0], env.action_space.shape[0], config)
    finally:
        env.close()


@pytest.fixture
def source_checkpoint(tmp_path):
    config = config_for('interception_2d')
    agent = agent_for(config)
    env = make_env(config)
    try:
        obs, _ = env.reset(seed=3)
        collect_rollout(agent, env, obs, 0., 0, 4)
        agent.update()
    finally:
        env.close()
    assert agent.optimizer.state_dict()['state']
    checkpoint = tmp_path / 'source.pt'
    save_checkpoint(checkpoint, agent, config, environment_steps=1234,
                    update_count=100, best_success_rate=.99, early_stopping_streak=3)
    return checkpoint, agent, config


def test_transfer_preserves_sensor_actions_and_resets_training(source_checkpoint, tmp_path):
    path, source, source_config = source_checkpoint
    original = path.read_bytes()
    target_config = config_for('return_2d')
    target_config['environment_kwargs']['shot_mixture'] = None
    output = transfer_checkpoint(path, target_config, tmp_path / 'transfer')
    state = torch.load(output, weights_only=False)
    assert state['environment_steps'] == state['update_count'] == state['early_stopping_streak'] == 0
    assert not state['agent']['optimizer']['state']
    target = agent_for(target_config)
    restored = load_checkpoint(output, target, target_config)
    assert restored['transfer_provenance']['source_environment_steps'] == 1234
    rng = np.random.default_rng(10)
    for _ in range(3):
        observation = rng.normal(size=8).astype(np.float32)
        np.testing.assert_allclose(source.predict(observation), target.predict(np.concatenate((observation, [1., 0., 3., 2.])).astype(np.float32)), atol=1e-7)
    torch.manual_seed(target_config['seed'])
    fresh = agent_for(target_config)
    for key, value in fresh.network.critic.state_dict().items():
        torch.testing.assert_close(value, target.network.critic.state_dict()[key], rtol=0, atol=0)
    assert path.read_bytes() == original
    report = json.loads((output.parent / 'transfer.json').read_text())
    assert report['source_sha256'] == hashlib.sha256(original).hexdigest()
    assert report['zero_initialized_inputs'] == ['goal_scored', 'goal_conceded',
                                                'goals_scored_total', 'goals_conceded_total']
    assert not target.network.actor[0].weight[:, -4:].any()
    assert all(m['multiplier'] == 1 for m in report['observation_mapping'])
    assert 'fresh_policy' in report['evaluation']
    assert report['evaluation']['episodes'] == 2
    with pytest.raises(FileExistsError):
        transfer_checkpoint(path, target_config, output.parent)


def test_affine_mapping_uses_names_and_offsets():
    config = config_for('interception_2d')
    source = PPOAgent(2, 2, config)
    target = PPOAgent(3, 2, config)
    source_fields = [ObservationField('x', 2, 3), ObservationField('y', .5, -1)]
    target_fields = [ObservationField('y', 3, 2), ObservationField('new'), ObservationField('x', 4, -2)]
    actions = [ActionField('x_target', 0, 1), ActionField('y_target', 0, 1)]
    source.network.log_std.data.fill_(-2)
    copy_actor(source, target, source_fields, target_fields, actions, actions, reset_exploration=True)
    for x, y in ((.1, .2), (1., -3)):
        np.testing.assert_allclose(source.predict(np.array([2*x+3, .5*y-1], dtype=np.float32)),
                                   target.predict(np.array([3*y+2, 99, 4*x-2], dtype=np.float32)), atol=1e-7)
    assert (target.network.log_std == -.5).all()
    with pytest.raises(ValueError, match='Action'):
        copy_actor(source, target, source_fields, target_fields, actions, list(reversed(actions)))
    with pytest.raises(ValueError, match='missing source'):
        copy_actor(source, target, source_fields, [ObservationField('z')], actions, actions)


@pytest.mark.parametrize('pair', [('interception_1d', 'return_2d'), ('return_2d', 'game'),
                                 ('game', 'self_play'), ('return_2d', 'interception_2d')])
def test_unsupported_pairs_fail_explicitly(pair):
    with pytest.raises(ValueError, match='No verified transfer adapter'):
        select_adapter({'environment': pair[0]}, {'environment': pair[1]})


@pytest.mark.parametrize('change', ['limits', 'axis_limits', 'frame_skip', 'network'])
def test_incompatible_targets_rejected_before_writing(source_checkpoint, tmp_path, change):
    source, _, _ = source_checkpoint
    config = config_for('return_2d')
    if change == 'axis_limits':
        config['environment_kwargs']['limits']['max_acceleration_y'] = 6.
    elif change == 'limits':
        config['environment_kwargs']['limits']['max_speed'] = .5
    elif change == 'frame_skip':
        config['environment_kwargs']['frame_skip'] = 20
    else:
        config['network']['hidden_sizes'] = [64, 64]
    output = tmp_path / 'invalid'
    with pytest.raises(ValueError):
        transfer_checkpoint(source, config, output)
    assert not output.exists()


def test_transfer_train_resume_and_provenance(source_checkpoint, tmp_path):
    path, _, _ = source_checkpoint
    config = config_for('return_2d')
    config['environment_kwargs'].update(shot_mixture=None, episode_seconds=.04)
    initialized = transfer_checkpoint(path, config, tmp_path / 'init', evaluation_episodes=1)
    config = load_config(initialized.parent / 'config.json')
    assert config['training']['evaluation_episodes'] == 1
    # A perfect initial success score ensures subsequent training can't replace best.
    state = torch.load(initialized, weights_only=False)
    state['best_success_rate'] = 1.
    torch.save(state, initialized)
    run = train(config, resume=initialized, output_root=tmp_path / 'runs')
    latest = torch.load(run / 'checkpoints/latest.pt', weights_only=False)
    best = torch.load(run / 'checkpoints/best.pt', weights_only=False)
    assert latest['environment_steps'] == 4 and latest['update_count'] == 1
    assert latest['agent']['optimizer']['state']
    assert latest['transfer_provenance'] == state['transfer_provenance']
    assert best['environment_steps'] == 0
    rows = list(csv.DictReader((run / 'metrics.csv').open()))
    assert [r['environment_steps'] for r in rows] == ['0', '4']
    assert json.loads((run / 'transfer.json').read_text()) == latest['transfer_provenance']
    config['training']['total_steps'] = 8
    second = train(config, resume=run / 'checkpoints/latest.pt', output_root=tmp_path / 'runs')
    resumed = torch.load(second / 'checkpoints/latest.pt', weights_only=False)
    assert resumed['environment_steps'] == 8 and resumed['update_count'] == 2
    assert resumed['transfer_provenance'] == latest['transfer_provenance']


def test_reproducible_initialization_and_return_to_return(source_checkpoint, tmp_path):
    path, _, _ = source_checkpoint
    config = config_for('return_2d')
    config['environment_kwargs'].update(shot_mixture=None, episode_seconds=.04)
    first = transfer_checkpoint(path, config, tmp_path / 'first')
    torch.manual_seed(987)
    second = transfer_checkpoint(path, config, tmp_path / 'second')
    a, b = [torch.load(p, weights_only=False) for p in (first, second)]
    for key, value in a['agent']['network'].items():
        torch.testing.assert_close(value, b['agent']['network'][key], rtol=0, atol=0)
    assert a['transfer_provenance']['evaluation'] == b['transfer_provenance']['evaluation']
    third = transfer_checkpoint(first, config, tmp_path / 'third')
    c = torch.load(third, weights_only=False)
    assert c['transfer_provenance']['parent_transfer'] == a['transfer_provenance']
    assert c['transfer_provenance']['zero_initialized_inputs'] == []

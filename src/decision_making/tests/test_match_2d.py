# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
import json
from pathlib import Path
import numpy as np
import pytest
from decision_making.rl.match_2d_env import Match2DEnv
from decision_making.rl.train_ppo import train, make_env
from decision_making.rl.evaluate import load_agent, evaluate
from decision_making.visualization.view_policy import play


def test_match_contract():
    env = Match2DEnv(episode_seconds=.06)
    try:
        a, _ = env.reset(seed=4)
        b, _ = env.reset(seed=4)
        np.testing.assert_array_equal(a, b)
        assert a.shape == (12,)
        with pytest.raises(ValueError):
            env.step([0, 0, 0, 0])
        while True:
            _, reward, terminated, done, info = env.step([0, 0])
            assert reward in (-1, 0, 1)
            if done:
                break
        assert not terminated and info['outcome'] == 'draw'
        assert info['elapsed_seconds'] >= .06 - 1e-9
    finally:
        env.close()


def test_training_roundtrip(tmp_path):
    config = json.loads(Path('decision_making/rl/configs/match_2d.json').read_text())
    config['environment_kwargs']['episode_seconds'] = .04
    config['training'].update(total_steps=8, evaluation_episodes=1, evaluate_every_updates=1)
    config['ppo'].update(rollout_steps=8, batch_size=4, update_epochs=1)
    run = train(config, output_root=tmp_path)
    agent, resolved = load_agent(run / 'checkpoints/latest.pt')
    env = make_env(resolved)
    try:
        result = evaluate(agent, env, [100])
        assert result['win_rate'] + result['loss_rate'] + result['draw_rate'] == 1
        play(agent, env, 'match_2d', episodes=1)
    finally:
        env.close()


def test_goal_serve_preserves_clock(monkeypatch):
    env = Match2DEnv(episode_seconds=.1)
    try:
        env.reset(seed=0)
        monkeypatch.setattr(env.physics, 'check_goal', lambda: 'opponent')
        obs, reward, _, _, info = env.step([0, 0])
        assert reward == 1 and info['score']['robot'] == 1
        assert info['server'] == 'opponent'
        assert info['controller_mode'] == 'defend'
        elapsed = info['elapsed_seconds']
        monkeypatch.setattr(env.physics, 'check_goal', lambda: None)
        _, reward, _, _, info = env.step([0, 0])
        assert reward == 0 and info['score']['robot'] == 1
        assert info['elapsed_seconds'] > elapsed
    finally:
        env.close()


def test_stationary_serve_and_targets():
    env = Match2DEnv()
    try:
        env.reset(seed=1, options={'server': 'opponent'})
        modes = set()
        for _ in range(100):
            env.step([0, 0])
            modes.add(env.controller_mode)
            target = env._opponent_target(env.physics.get_state())
            assert np.all(target >= env.opponent_bounds[:, 0])
            assert np.all(target <= env.opponent_bounds[:, 1])
        assert 'strike' in modes
        assert env.physics.get_state()['puck_y'] < env.serve_positions['opponent'][1]
    finally:
        env.close()

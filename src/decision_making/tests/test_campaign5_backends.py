# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Exercise the shared collector and optional MJX backend using real game states."""
from functools import partial

import numpy as np
import pytest
import torch

from decision_making.rl.campaign5_env import Campaign5FeedEnv
from decision_making.rl.ppo_agent import PPOAgent
from decision_making.rl.self_play_env import Campaign5SelfPlayEnv
from decision_making.rl.table_rollouts import TableRollouts
from decision_making.rl.train_ppo import DEFAULT_CONFIG, load_config


def config_for_test():
    config = load_config(DEFAULT_CONFIG.parent / 'interception_2d.json')
    config['ppo'].update(rollout_steps=8, batch_size=4, update_epochs=1)
    return config


def collect_and_update(agent, lanes):
    completed = lanes.collect(agent, 8)
    assert [entry.environment_id for entry in agent.buffer.transitions] == [0, 1] * 4
    metrics = agent.update()
    assert all(np.isfinite(value) for value in metrics.values())
    return completed


def test_cpu_collector_keeps_independent_trajectories():
    config = config_for_test()
    agent = PPOAgent(8, 2, config)
    lanes = TableRollouts(partial(Campaign5SelfPlayEnv, agent, config, agent, config),
                          count=2, seed=700)
    try:
        assert all(env.physics.step_backend is None for env in lanes.envs)
        collect_and_update(agent, lanes)
    finally:
        lanes.close()


def test_mjx_collects_banks_and_self_play_with_reference_checkpoints():
    pytest.importorskip('mujoco.mjx')
    from decision_making.physics.mjx_physics import MjxKernels

    torch.set_num_threads(1)
    config = config_for_test()
    agent = PPOAgent(8, 2, config)
    kernels = MjxKernels('cpu')
    banks = TableRollouts(partial(Campaign5FeedEnv, config), 2, 700, make_kernel=kernels)
    try:
        for bank in banks.envs:
            assert bank.shot_metadata['shot_type'] in ('left_bank', 'right_bank')
            assert bank.physics.step_backend is not None
        collect_and_update(agent, banks)

        # Compare the 1.5-second post-hit result for a direct own goal.
        state = dict(puck_x=.3282, puck_y=.2, puck_vx=0., puck_vy=-.8)
        native = Campaign5FeedEnv(config)
        try:
            assert native.rollout_after_contact(state) == ('robot', False)
            assert banks.run([partial(bank.rollout_after_contact, state)
                              for bank in banks.envs]) == [('robot', False)] * 2
        finally:
            native.close()
    finally:
        banks.close()

    matches = TableRollouts(partial(Campaign5SelfPlayEnv, agent, config, agent, config),
                            2, 700, make_kernel=kernels)
    try:
        assert {env.controller.side.opposite for env in matches.envs} == {False}
        matches.run([partial(env.reset, seed=i, options={'learner_far': bool(i)})
                     for i, env in enumerate(matches.envs)])
        assert {env.controller.side.opposite for env in matches.envs} == {False, True}
        matches.observations = np.asarray([env.observation() for env in matches.envs])
        collect_and_update(agent, matches)
    finally:
        matches.close()

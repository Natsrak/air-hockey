"""Exercise 5: evaluate checkpoints without modifying their training state."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence


def load_agent(checkpoint_path: Path, device: str = 'cpu'):
    """Load a trusted checkpoint for inference without restoring training RNGs."""
    import torch
    from .ppo_agent import PPOAgent
    from .train_ppo import _resolve_config, make_env, validate_device

    device = str(validate_device(device))
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if checkpoint.get('format_version') != 1:
        raise ValueError('Unsupported checkpoint format')
    config = _resolve_config(checkpoint['config'])
    env = make_env(config)
    try:
        agent = PPOAgent(env.observation_space.shape[0], env.action_space.shape[0],
                         config, device=device)
    finally:
        env.close()
    agent.network.load_state_dict(checkpoint['agent']['network'])
    agent.network.eval()
    return agent, config


def evaluate(agent, env, seeds: Sequence[int]) -> dict[str, float]:
    """Measure deterministic actions on fixed seeds, without buffer writes."""
    if len(seeds) == 0:
        raise ValueError('At least one evaluation seed is required')
    returns, lengths, successes, timeouts = [], [], [], []
    was_training = agent.network.training
    agent.network.eval()
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=int(seed))
            total, length = 0.0, 0
            while True:
                observation, reward, terminated, truncated, info = env.step(
                    agent.predict(observation))
                total += float(reward)
                length += 1
                if terminated or truncated:
                    returns.append(total)
                    lengths.append(length)
                    successes.append(bool(info.get('is_success', False)))
                    timeouts.append(bool(truncated and not terminated))
                    break
    finally:
        agent.network.train(was_training)
    count = len(seeds)
    return {'success_rate': sum(successes) / count,
            'mean_return': sum(returns) / count,
            'mean_length': sum(lengths) / count,
            'timeout_rate': sum(timeouts) / count}


def main() -> None:
    import argparse
    from .train_ppo import make_env
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--seed-start', type=int, default=10000)
    parser.add_argument('--device', default='cpu', help='cpu, mps, or cuda:0')
    args = parser.parse_args()
    agent, config = load_agent(args.checkpoint, device=args.device)
    env = make_env(config)
    try:
        print(evaluate(agent, env, range(args.seed_start, args.seed_start+args.episodes)))
    finally:
        env.close()


if __name__ == '__main__':
    main()


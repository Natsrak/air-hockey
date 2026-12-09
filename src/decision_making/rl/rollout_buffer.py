# Attribution: hand-written by Karstan Bock, with guidance from AI assistants. See ATTRIBUTION.md.
"""Exercise 2: recent trajectories, replacing the DQN replay buffer.

Preserve collection order until computing GAE. Shuffle only for minibatches.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch


@dataclass
class Transition:
    observation: np.ndarray
    raw_action: np.ndarray       # Gaussian sample BEFORE tanh
    reward: float
    old_log_prob: float          # Raw Gaussian log density, summed over actions
    old_value: float
    next_value: float            # Evaluate final observation BEFORE env.reset()
    terminated: bool
    truncated: bool
    environment_id: int = 0


@dataclass
class RolloutBatch:
    observations: torch.Tensor  # [B, observation_size]
    raw_actions: torch.Tensor   # [B, action_size]
    old_log_probs: torch.Tensor  # [B], detached
    old_values: torch.Tensor     # [B], detached
    advantages: torch.Tensor    # [B], detached
    returns: torch.Tensor       # [B], detached critic targets


class RolloutBuffer:
    def __init__(self, capacity: int):
        """Create an empty buffer holding up to capacity steps."""
        # A rollout needs room for at least one step.
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        
        self.capacity = capacity
        self.transitions: list[Transition] = []
        self.advantages = None
        self.returns = None
    

    def __len__(self) -> int:
        """Return the number of stored steps."""
        return len(self.transitions)

    @property
    def full(self) -> bool:
        """Whether the rollout has reached capacity."""
        return len(self) >= self.capacity
    
    def clear(self) -> None:
        """Drop all steps and any computed advantages."""
        self.transitions.clear()
        self.advantages = None
        self.returns = None

    def add(self, transition: Transition) -> None:
        """Store a copy of one step and invalidate old advantages."""
        # Do not store autograd graphs or overwrite old-policy statistics.
        if self.full:
            raise ValueError("Rollout buffer is full")
        
        stored = Transition(
            observation=transition.observation.copy(),
            raw_action=transition.raw_action.copy(),
            reward=transition.reward,
            old_log_prob=transition.old_log_prob,
            old_value=transition.old_value,
            next_value=transition.next_value,        
            terminated=transition.terminated,
            truncated=transition.truncated, environment_id=transition.environment_id
        )

        self.transitions.append(stored)
        self.advantages = None
        self.returns = None

    def compute_advantages(self, gamma: float, gae_lambda: float, normalize: bool = False) -> None:
        """Compute GAE backwards and fixed critic return targets.

        delta = reward + gamma * (1-terminated) * next_value - old_value
        A[t] = delta + gamma*lambda*(1-(terminated or truncated))*A[t+1]

        Start with A beyond the buffer = 0. At a nonterminal rollout cutoff,
        next_value still bootstraps delta. Never connect GAE across resets.
        Compute returns = unnormalized_advantages + old_values FIRST.
        Then optionally normalize actor advantages over the entire rollout.
        """
        # Validate the buffer and discount parameters.
        if len(self) == 0:
            raise ValueError("Cannot compute advantages for an empty buffer")
    
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1")
    
        if not 0.0 <= gae_lambda <= 1.0:
            raise ValueError("gae_lambda must be between 0 and 1")

        advantages = np.zeros(len(self), dtype=np.float32)
        returns = np.zeros(len(self),dtype=np.float32)
        next_advantages = {}

        # Walk backwards so each step sees its successor's advantage, per environment.
        for t in reversed(range(len(self))):
            current = self.transitions[t]
            # A true terminal state has no future reward to estimate.
            bootstrap_mask = 1.0 - float(current.terminated)
                        
            # Neither termination nor truncation connects to a new episode.
            continue_mask = 1.0 - float(current.terminated or current.truncated)

            delta = current.reward + gamma * bootstrap_mask * current.next_value - current.old_value
            advantage = delta + gamma*gae_lambda*continue_mask*next_advantages.get(current.environment_id, 0.)

            advantages[t] = advantage
            returns[t] = advantage + current.old_value

            next_advantages[current.environment_id] = advantage

        # Normalizing needs at least two samples for a std.
        if normalize and len(advantages) > 1:
            advantages = ((advantages - advantages.mean())/ (advantages.std() + 1e-8))

        self.advantages = advantages
        self.returns = returns


    def minibatches(self, batch_size: int, device: torch.device,
                    rng: np.random.Generator) -> Iterator[RolloutBatch]:
        """Yield shuffled minibatches covering the whole rollout once."""
        # Convert selected data to tensors on device. Scalar fields have [B]
        # shape, never [B, 1], to avoid accidental broadcasting in the loss.
        # Sampling needs a valid batch size, data and computed advantages.
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if len(self) == 0:
            raise ValueError("Cannot sample an empty rollout buffer")

        if self.advantages is None or self.returns is None:
            raise RuntimeError("Compute advantages before sampling minibatches")
        
        indices = rng.permutation(len(self))
        
        # Slice the shuffled order into consecutive batches.
        for start in range(0, len(self), batch_size):
            batch_indices = indices[start:start + batch_size]

            transitions = [self.transitions[i] for i in batch_indices]
            yield RolloutBatch(
                observations=self.to_tensor(np.stack([t.observation for t in transitions]), device),
                raw_actions=self.to_tensor(np.stack([t.raw_action for t in transitions]), device),
                old_log_probs=self.to_tensor([t.old_log_prob for t in transitions], device),
                old_values=self.to_tensor([t.old_value for t in transitions], device),
                advantages=self.to_tensor(self.advantages[batch_indices], device),
                returns=self.to_tensor(self.returns[batch_indices], device),
                )

    def to_tensor(self, data, device):
        """Convert data to a float32 tensor on the device."""
        return torch.as_tensor(data, dtype=torch.float32, device=device)
        

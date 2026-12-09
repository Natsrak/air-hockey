# Attribution: hand-written by Karstan Bock, with guidance from AI assistants. See ATTRIBUTION.md.
"""Exercise 1: neural networks (the equivalent of your homework's NeuralNet).

This module defines computation only: no environment creation or training loop.
Requires PyTorch. All methods below are intentionally unfinished.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Normal

class ActorCritic(nn.Module):
    def __init__(self, observation_size: int, action_size: int,
                 hidden_sizes: tuple[int, ...] = (32, 32)):
        """Build separate actor and critic MLPs and a learned action log std."""
        super().__init__()
        # Start with explicit nn.Linear layers, as in your homework.
        self.actor = self.build_mlp(observation_size, hidden_sizes, action_size)
        self.critic = self.build_mlp(observation_size, hidden_sizes, 1)

        self.log_std = nn.Parameter(torch.full((action_size,), -0.5))

    def forward(self, observations: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        """Return Gaussian distribution and state values.

        Input: [B, observation_size] or a single [observation_size] observation.
        Distribution parameters: [B, action_size] or [action_size].
        Values: [B] or scalar; squeeze ONLY the final singleton dimension.
        """
        # Return the UNSQUASHED Gaussian; the agent applies tanh to samples.
        mean = self.actor(observations)
        value = self.critic(observations).squeeze(-1)

        std = self.log_std.exp().expand_as(mean)
        distribution = Normal(mean, std)

        return distribution, value

    @staticmethod
    def build_mlp(input_size, hidden_sizes, output_size):
        """Build a tanh MLP with a linear output layer."""
        layers = []
        previous_size = input_size

        # Each hidden layer is Linear followed by tanh.
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(previous_size, hidden_size))
            layers.append(nn.Tanh())
            previous_size = hidden_size

        layers.append(nn.Linear(previous_size, output_size))
        return nn.Sequential(*layers)
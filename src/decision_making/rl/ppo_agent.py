# Attribution: hand-written by Karstan Bock, with guidance from AI assistants. See ATTRIBUTION.md.
"""Exercise 3: PPOAgent, analogous to your LunarLanderAgent.

Sampling and storing happen during collection; optimization happens only after
collecting a rollout. This template uses tanh-squashed Gaussian actions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .rollout_buffer import Transition, RolloutBuffer
from .networks import ActorCritic

import torch.optim as optim
import torch

@dataclass
class ActionSample:
    action: np.ndarray       # [action_size], tanh(raw_action), sent to env
    raw_action: np.ndarray   # [action_size], stored for PPO likelihood ratios
    log_prob: float          # Raw Gaussian log density summed over dimensions
    value: float


class PPOAgent:
    def __init__(self, observation_size: int, action_size: int,
                 config: dict[str, Any], device: str = 'cpu'):
        """Build the actor-critic, Adam optimizer and rollout buffer from config."""
        # config is the full JSON config; PPO settings are config['ppo'].
        self.device = torch.device(device)
        self.ppo_config = config["ppo"].copy()

        self.network = ActorCritic(
            observation_size=observation_size,
            action_size=action_size,
            hidden_sizes=tuple(config["network"]["hidden_sizes"]),
        ).to(self.device)

        # Optionally override the starting exploration noise.
        if 'initial_std' in config['network']:
            with torch.no_grad():
                self.network.log_std.fill_(float(np.log(config['network']['initial_std'])))

        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=self.ppo_config["learning_rate"],
        )

        self.value_criterion = torch.nn.MSELoss()
    
        self.buffer = RolloutBuffer(
            capacity=self.ppo_config["rollout_steps"]
        )

        self.rng = np.random.default_rng(config["seed"])

    @torch.no_grad()
    def action_select(self, observation: np.ndarray) -> ActionSample:
        """Training: sample with torch.no_grad(), preserving old statistics."""
        # Store log_prob(raw_sample).sum(-1), NOT log_prob(bounded_action).
        observation_tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device)

        distribution, value = self.network(observation_tensor)

        raw_action = distribution.sample()
        action = torch.tanh(raw_action)

        log_prob = distribution.log_prob(raw_action).sum(dim=-1)

        return ActionSample(
            action=action.cpu().numpy(),
            raw_action=raw_action.cpu().numpy(),
            log_prob=log_prob.item(),
            value=value.item(),
        )
        
    @torch.no_grad()
    def predict(self, observation: np.ndarray) -> np.ndarray:
        """Evaluation: return tanh(Gaussian mean), without sampling or learning."""
        observation_tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device)

        distribution, _ = self.network(observation_tensor)

        return torch.tanh(distribution.mean).cpu().numpy()

    @torch.no_grad()
    def value(self, observation: np.ndarray) -> float:
        """Evaluate critic under no_grad; used before resetting the environment."""
        observation_tensor = torch.as_tensor(
            observation,
            dtype=torch.float32,
            device=self.device,
        )
        _, value = self.network(observation_tensor)
        return value.item()

    def store_transition(self, transition: Transition) -> None:
        """Append one collected step to the rollout buffer."""
        self.buffer.add(transition)

    def update(self) -> dict[str, float]:
        """Compute GAE, train for update_epochs, clear buffer, return metrics.

        For each minibatch:
          new_log_prob = distribution.log_prob(raw_actions).sum(-1)
          ratio = exp(new_log_prob - old_log_probs)
          actor_loss = -mean(min(ratio*A, clip(ratio, 1-eps, 1+eps)*A))
          critic_loss = mean((values - returns)**2) (MSE Loss)
          loss = actor_loss + value_loss_coefficient * critic_loss
          zero_grad -> backward -> clip_grad_norm_ -> optimizer.step

        The tanh Jacobian cancels in this ratio because stored raw actions are
        fixed. Raw Gaussian entropy is NOT bounded-action entropy; initially
        omit an entropy bonus rather than mixing the two distributions.
        Old values/log-probs, returns and advantages remain detached/fixed.
        Log actor_loss, critic_loss, approximate KL and clipping fraction.
        """
        epochs = self.ppo_config["update_epochs"]
        # At least one pass over the rollout is required.
        if epochs <= 0:
            raise ValueError("update_epochs must be positive")
    
        self.buffer.compute_advantages(
            gamma=self.ppo_config["gamma"],
            gae_lambda=self.ppo_config["gae_lambda"],
        )
    
        totals = {
            "actor_loss": 0.0,
            "critic_loss": 0.0,
            "approx_kl": 0.0,
            "clip_fraction": 0.0,
        }
        sample_count = 0
        epsilon = self.ppo_config["clip_epsilon"]

        # Several passes over the same rollout.
        for _ in range(epochs):
            # One clipped-PPO gradient step per shuffled minibatch.
            for batch in self.buffer.minibatches(
                batch_size = self.ppo_config["batch_size"],
                device=self.device,
                rng=self.rng
                ):
                
                distribution, values = self.network(batch.observations)

                new_log_prob = distribution.log_prob(batch.raw_actions).sum(dim=-1)
                log_ratio = new_log_prob-batch.old_log_probs
                ratio = torch.exp(log_ratio)

                clipped_ratio = torch.clamp(ratio, 1-epsilon, 1+epsilon)

                actor_loss = -torch.minimum(ratio*batch.advantages, clipped_ratio*batch.advantages).mean()

                critic_loss = self.value_criterion(values, batch.returns)

                loss = actor_loss + self.ppo_config["value_loss_coefficient"] * critic_loss

                with torch.no_grad():
                    approx_kl = ((ratio-1) - log_ratio).mean()
                    clip_fraction = ((ratio-1).abs() > epsilon).float().mean()

                self.optimizer.zero_grad()
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.network.parameters(),
                    self.ppo_config["max_grad_norm"],
                )

                self.optimizer.step()


                batch_count = batch.observations.shape[0]
                sample_count += batch_count

                totals["actor_loss"] += actor_loss.item() * batch_count
                totals["critic_loss"] += critic_loss.item() * batch_count
                totals["approx_kl"] += approx_kl.item() * batch_count
                totals["clip_fraction"] += clip_fraction.item() * batch_count

        self.buffer.clear()
        return{
            name: total / sample_count
            for name, total in totals.items()
        }

    def state_dict(self) -> dict[str, Any]:
        """Package agent state for a checkpoint after an update."""
        # Unused experience would be lost from the checkpoint.
        if len(self.buffer) != 0:
            raise RuntimeError(
                "Save checkpoints after an update, with an empty buffer"
            )

        return {
            "network": self.network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "rng": self.rng.bit_generator.state,
        }


    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore state into an agent with a compatible architecture."""
        self.network.load_state_dict(state["network"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.rng.bit_generator.state = state["rng"]

        # Existing experience belongs to the policy from before loading.
        self.buffer.clear()

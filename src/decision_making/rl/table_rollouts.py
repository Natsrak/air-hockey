# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Rollout transport for existing table environments and batched physics."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
from decision_making.physics.batched_physics import BatchedPhysics
from .parallel import BatchedRollouts


class TableRollouts(BatchedRollouts):
    """One PPO batch across independently reset table environments."""

    def __init__(self, env_factory, count, seed, *, make_kernel=None):
        """Build the environments and reset each with its own seed."""
        super().__init__(count)
        self.envs = []
        self.physics = BatchedPhysics(count, make_kernel) if make_kernel is not None else None
        self.pool = ThreadPoolExecutor(max_workers=count) if self.physics is None else None
        try:
            # Create each environment; batched physics adopts its tables.
            for i in range(count):
                env = env_factory()
                self.envs.append(env)
                # Only the batched kernel needs the tables registered.
                if self.physics is not None:
                    # Attach every MuJoCo table this environment steps.
                    for table in env.training_physics():
                        self.physics.attach(table)
            resets = [partial(env.reset, seed=(seed + i) % 2**32)
                      for i, env in enumerate(self.envs)]
            self.observations = np.asarray([obs for obs, _ in self.run(resets)])
        except BaseException:
            self.close()
            raise

    def run(self, calls):
        """Run one call per environment and return their results in order."""
        # Batched physics steps all tables together; otherwise use threads.
        if self.physics is not None:
            return self.physics.run(calls)
        return list(self.pool.map(lambda call: call(), calls))

    @staticmethod
    def step_one(env, action):
        """Step one environment, auto-resetting it when the episode ends."""
        obs, reward, terminated, truncated, info = env.step(action)
        final = obs.copy()
        # Keep the final observation for bootstrapping, then start a new episode.
        if terminated or truncated:
            obs, _ = env.reset()
        return obs, final, reward, terminated, truncated, info

    def step_batch(self, actions):
        """Step every environment with its own action."""
        return self.run([partial(self.step_one, env, action)
                         for env, action in zip(self.envs, actions)])

    def close(self):
        """Release the physics kernel, thread pool and environments."""
        # Shut down whichever stepping backend was created.
        if self.physics is not None:
            self.physics.close()
        if self.pool is not None:  # thread-pool backend
            self.pool.shutdown()
        # Close each environment's simulator.
        for env in self.envs:
            env.close()

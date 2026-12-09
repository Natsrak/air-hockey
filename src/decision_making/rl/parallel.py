# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Spawned rollout workers; inference and optimizer remain in the parent."""
import multiprocessing as mp
import traceback
import numpy as np
import torch
from .rollout_buffer import Transition


def _worker(connection, config, seed, completed_steps, env_factory=None):
    """Run one simulation lane in a child process, stepping actions sent over a pipe."""
    env = None
    try:
        torch.set_num_threads(1)
        use_default_env = env_factory is None
        # Fall back to the training script's env builder.
        if use_default_env:
            from .train_ppo import make_env
            env_factory = make_env
        env = env_factory(config)
        track_modes = use_default_env and 'serve_curriculum' in config['environment_kwargs']
        # Serve curriculum needs the global training step.
        if track_modes:
            env.training_step = completed_steps
        # Start at the curriculum stage for the steps done so far.
        if use_default_env and 'curriculum' in config:
            from .curriculum import apply
            apply(env, config['curriculum'], completed_steps)
        connection.send(('ok', env.reset(seed=seed)[0]))
        # Serve requests from the parent until told to stop.
        while True:
            action = connection.recv()
            # A dict is a curriculum progress update, not an action.
            if isinstance(action, dict):
                from .curriculum import apply
                apply(env, config['curriculum'], action['completed_steps'])
                connection.send(('ok', None))
                continue
            # None is the shutdown signal.
            if action is None:
                break
            # Actions arrive paired with the batch's step count.
            if track_modes:
                action, batch_end = action
                # Resets following this synchronous batch see the aggregate count.
                env.training_step = batch_end - 1
            obs, reward, terminated, truncated, info = env.step(action)
            final = obs.copy()
            # Auto-reset; the final observation is kept for bootstrapping.
            if terminated or truncated:
                obs, _ = env.reset()
            connection.send(('ok', (obs, final, reward, terminated, truncated, info)))
    except BaseException:
        connection.send(('error', traceback.format_exc()))
    finally:
        # Close the env only if it was built.
        if env is not None:
            env.close()
        connection.close()


class BatchedRollouts:
    """Shared policy inference and PPO records for independent simulation lanes."""

    def __init__(self, count, completed_steps=0, *, track_modes=False):
        """Set up per-lane returns, lengths and serve-mode counters."""
        self.completed_steps = completed_steps
        self.track_modes = track_modes
        self.mode_counts = {mode: dict(attempts=0, transitions=0) for mode in ('practice', 'live')}
        self.placement_counts = {}
        self.late_counts = {key: value.copy() for key, value in self.mode_counts.items()}
        self.returns = np.zeros(count)
        self.lengths = np.zeros(count, dtype=int)

    def collect(self, agent, steps):
        """Step all lanes until steps transitions are stored; return finished episodes."""
        completed = []
        # Each pass steps up to one action per lane.
        while steps:
            count = min(steps, len(self.observations))
            obs = self.observations[:count].copy()
            with torch.no_grad():
                distribution, values = agent.network(torch.as_tensor(obs, dtype=torch.float32, device=agent.device))
                raw = distribution.sample()
                actions = torch.tanh(raw).cpu().numpy()
                logs = distribution.log_prob(raw).sum(-1).cpu().numpy()
                raw = raw.cpu().numpy()
                values = values.cpu().numpy()
            self.completed_steps += count
            results = self.step_batch(actions)
            with torch.no_grad():
                _, next_values = agent.network(torch.as_tensor(np.array([r[1] for r in results]), dtype=torch.float32, device=agent.device))
                next_values = next_values.cpu().numpy()
            # Store each lane's transition and update its episode stats.
            for i, (next_obs, final, reward, terminated, truncated, info) in enumerate(results):
                agent.store_transition(Transition(obs[i], raw[i], float(reward), float(logs[i]),
                    float(values[i]), 0. if terminated else float(next_values[i]), terminated, truncated, i))
                self.observations[i] = next_obs
                self.returns[i] += reward
                # Count practice vs live serves; episode start counts an attempt.
                if self.track_modes:
                    counters = self.mode_counts['practice' if info['serve_practice'] else 'live']
                    counters['attempts'] += int(self.lengths[i] == 0)
                    counters['transitions'] += 1
                    # Separate tally after the first 500k training steps.
                    if self.completed_steps - count + i >= 500000:
                        late = self.late_counts['practice' if info['serve_practice'] else 'live']
                        late['attempts'] += int(self.lengths[i] == 0)
                        late['transitions'] += 1
                geometry = info.get('practice_geometry')
                # Record practice placement ranges once per episode start.
                if geometry is not None and self.lengths[i] == 0:
                    phase = self.placement_counts.setdefault(geometry['phase'], {'attempts': 0, 'ranges': {}})
                    phase['attempts'] += 1
                    # Widen each field's observed [min, max].
                    for field in ('bearing_deg', 'gap_m', 'paddle_x', 'defender_x'):
                        value = geometry[field]
                        limits = phase['ranges'].setdefault(field, [value, value])
                        limits[0] = min(limits[0], value)
                        limits[1] = max(limits[1], value)
                self.lengths[i] += 1
                # Episode over: record its summary and reset the lane's stats.
                if terminated or truncated:
                    completed.append(dict(return_=self.returns[i], length=int(self.lengths[i]),
                                          success=bool(info.get('is_success', False)),
                                          outcome=info.get('outcome'),
                                          curriculum_phase=info.get('curriculum_phase'),
                                          opponent_speed=info.get('opponent_speed'), opponent_acceleration=info.get('opponent_acceleration'),
                                          contacted=bool(info.get('contacted',info.get('is_success',False))),
                                          successful_return=bool(info.get('successful_return',False))))
                    from .train_ppo import EPISODE_DIAGNOSTIC_FIELDS
                    completed[-1].update({key:info[key] for key in EPISODE_DIAGNOSTIC_FIELDS if key in info})
                    completed[-1]['return'] = completed[-1].pop('return_')
                    self.returns[i] = self.lengths[i] = 0
            steps -= count
        return completed

class RolloutWorkers(BatchedRollouts):
    def __init__(self, config, count, completed_steps=0, *, env_factory=None):
        """Spawn count worker processes and collect their first observations."""
        context = mp.get_context('spawn')
        self.connections, self.processes = [], []
        track_modes = env_factory is None and 'serve_curriculum' in config['environment_kwargs']
        super().__init__(count, completed_steps, track_modes=track_modes)
        try:
            # One process and pipe per lane, each with its own seed.
            for i in range(count):
                parent, child = context.Pipe()
                process = context.Process(
                    target=_worker,
                    args=(child, config, (config['seed']+i) % 2**32, completed_steps, env_factory),
                )
                process.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
            self.observations = np.array([self.receive(c) for c in self.connections])
        except BaseException:
            self.close()
            raise

    @staticmethod
    def receive(connection):
        """Wait for a worker reply and re-raise any worker error here."""
        # Give up on a worker silent for 120 s.
        if not connection.poll(120):
            raise RuntimeError('Rollout worker timed out')
        status, payload = connection.recv()
        # Propagate the worker's traceback.
        if status != 'ok':
            raise RuntimeError(payload)
        return payload

    def set_progress(self, completed_steps):
        """Tell every worker the step count so it applies the curriculum stage."""
        # Send to every worker before waiting on any.
        for connection in self.connections:
            connection.send(dict(completed_steps=completed_steps))
        for connection in self.connections:  # Wait for each acknowledgement.
            self.receive(connection)

    def step_batch(self, actions):
        """Send one action per lane and gather the step results."""
        # Lanes beyond len(actions) stay idle.
        for connection, action in zip(self.connections, actions):
            connection.send((action, self.completed_steps) if self.track_modes else action)
        return [self.receive(c) for c in self.connections[:len(actions)]]

    def close(self):
        """Ask workers to stop, terminate stragglers and close the pipes."""
        # Send the shutdown signal, ignoring workers already gone.
        for c in self.connections:
            try:
                c.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
        # Wait 5 s per worker, then force-kill it.
        for p in self.processes:
            p.join(timeout=5)
            if p.is_alive():  # Still hung after the timeout.
                p.terminate()
                p.join()
        for c in self.connections:  # Release the parent's pipe ends.
            c.close()

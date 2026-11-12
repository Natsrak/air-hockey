"""Single-mallet XY interception, without an opponent or match serve logic."""
import numpy as np
from gymnasium import spaces

from decision_making.rl.interception_env import InterceptionEnv


class Interception2DEnv(InterceptionEnv):
    """One incoming shot. Success is first contact anywhere in the robot half.

    Uses the same single-mallet physics, shot sampler, rendering and damping as
    1D. Commands go directly to position servos: no 2D hardware trajectory model.
    A miss means puck has passed the *lowest reachable* mallet contact line,
    not the mallet's current Y. This allows recovery while the puck is reachable.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.bounds = np.array([self.physics.model.actuator(f'mallet_{a}_target').ctrlrange
                                for a in ('x', 'y')])
        self.action_space = spaces.Box(-1., 1., (2,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (9,), dtype=np.float32)

    def _observation(self):
        s = self.physics.get_state()
        # Physical SI state plus elapsed time fraction. No planner hidden state.
        return np.array([s[f'{body}_{axis}'] for body in ('puck', 'mallet')
                         for axis in ('x', 'y', 'vx', 'vy')]
                        + [s['time']/self.episode_seconds], dtype=np.float32)

    def _info(self, accepted=True):
        return {'outcome': self.outcome, 'is_success': self.outcome == 'contact',
                'state': self.physics.get_state(), 'opponent_present': False}

    def step(self, action):
        if self._finished:
            raise RuntimeError('Call reset() before stepping a new episode')
        action = np.asarray(action, dtype=float)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError('Expected finite [x, y] action')
        target = self.bounds[:, 0]+(np.clip(action, -1, 1)+1)*.5*(self.bounds[:, 1]-self.bounds[:, 0])
        terminated = truncated = False
        reward = 0.
        for _ in range(self.frame_skip):
            s = self.physics.step(mallet_target=tuple(target))
            if self._contact():
                self.outcome, reward, terminated = 'contact', 1., True
            elif (s['puck_y'] < self.bounds[1, 0]-self.contact_radius
                  or self.physics.check_goal() == 'robot'):
                self.outcome, reward, terminated = 'miss', -1., True
            elif s['time'] >= self.episode_seconds-1e-10:
                self.outcome, truncated = 'timeout', True
            if terminated or truncated:
                break
        self._finished = terminated or truncated
        if self.render_mode == 'human':
            self.render()
        return self._observation(), reward, terminated, truncated, self._info()

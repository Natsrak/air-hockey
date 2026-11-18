"""Single-mallet return drill: play each incoming puck until a goal or horizon."""
import numpy as np
from gymnasium import spaces
from decision_making.hardware.observations import encode_goal_features

from .interception_2d_env import Interception2DEnv
from .rejection import account_step


class Return2DEnv(Interception2DEnv):
    """Reward a contacted puck crossing center toward the opponent once (+.25).

    Goals scored earn +1 and concessions -1. Contact alone earns nothing. The
    puck is never respawned and recovery is always controlled by the policy.
    There is no opponent yet; this is a bridge from interception to match play.
    """

    supports_recovery = True

    def __init__(self, *, return_bonus=.25, **kwargs):
        if type(return_bonus) not in (int, float) or not np.isfinite(return_bonus) or return_bonus < 0:
            raise ValueError("return_bonus must be finite and nonnegative")
        self.return_bonus = float(return_bonus)
        if kwargs.get('continuous', False):
            raise ValueError('return_2d does not support automatic continuous-shot recovery')
        self.contacted = self.returned = False
        self.goals_scored = self.goals_conceded = 0
        self.goal_scored = self.goal_conceded = False
        kwargs.setdefault('episode_seconds', 6.)
        super().__init__(**kwargs)
        self.return_y = float(self.physics.model.geom('table').pos[1])
        self.observation_space = spaces.Box(-np.inf, np.inf, (12,), dtype=np.float32)

    def _observation(self):
        return np.concatenate((super()._observation(), encode_goal_features(
            self.goal_scored, self.goal_conceded, self.goals_scored, self.goals_conceded)))

    def _info(self, accepted=True):
        info = super()._info(accepted)
        info.update(is_success=self.returned, contacted=self.contacted,
                    successful_return=self.returned, goals_scored=self.goals_scored,
                    goals_conceded=self.goals_conceded)
        return info

    def reset(self, *, seed=None, options=None):
        self.contacted = self.returned = False
        self.goals_scored = self.goals_conceded = 0
        self.goal_scored = self.goal_conceded = False
        return super().reset(seed=seed, options=options)

    @account_step
    def step(self, action):
        if self._finished:
            raise RuntimeError('Call reset() before stepping a new episode')
        action = np.asarray(action, dtype=float)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError(f'Expected finite action with shape {self.action_space.shape}')
        self.goal_scored = self.goal_conceded = False
        accepted = self._command(self._action_target(np.clip(action, -1., 1.)))
        reward = 0.
        terminated = truncated = False
        for _ in range(self.frame_skip):
            before_y = self.physics.get_state()['puck_y']
            state = self._advance()
            self.contacted = self.contacted or self._contact()
            if (self.contacted and not self.returned
                    and before_y < self.return_y <= state['puck_y']
                    and state['puck_vy'] > 0):
                self.returned = True
                if self.scenario_stats is not None:
                    self.scenario_stats['clearance_time'] = float(state['time'])
                reward += self.return_bonus
            goal = self.physics.check_goal()
            if goal is not None:
                self.goal_scored = goal == 'opponent'
                self.goal_conceded = goal == 'robot'
                self.goals_scored += int(self.goal_scored)
                self.goals_conceded += int(self.goal_conceded)
                reward += int(self.goal_scored) - int(self.goal_conceded)
                self.outcome = 'goal_scored' if self.goal_scored else 'goal_conceded'
                terminated = True
            elif state['time'] >= self.episode_seconds - 1e-10:
                self.outcome = 'timeout'
                truncated = True
            if terminated or truncated:
                self.shot_counts = {'contact': int(self.contacted),
                                    'miss': int(not self.contacted and terminated),
                                    'timeout': int(truncated)}
                self.shot_results = [{'shot_type': self.shot_metadata['shot_type'],
                                      'outcome': self.outcome, 'is_success': self.returned}]
                break
        self._finished = terminated or truncated
        if self.render_mode == 'human':
            self.render()
        return self._observation(), reward, terminated, truncated, self._info(accepted)

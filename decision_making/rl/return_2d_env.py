"""Single-mallet return drill: play each incoming puck until a goal or horizon."""
import numpy as np
from gymnasium import spaces
from decision_making.hardware.observations import encode_goal_features

from .interception_2d_env import Interception2DEnv
from .rejection import account_step


class Return2DEnv(Interception2DEnv):
    """Play one puck using the legacy clearance drill or the back-wall drill."""

    supports_recovery = True

    def __init__(self, *, return_bonus=.25, return_profile='legacy', **kwargs):
        if return_profile not in ('legacy', 'back_wall_v1'):
            raise ValueError('Invalid return_profile')
        if type(return_bonus) not in (int, float) or not np.isfinite(return_bonus) or return_bonus < 0:
            raise ValueError("return_bonus must be finite and nonnegative")
        self.return_bonus = float(return_bonus)
        self.back_wall_drill = return_profile == 'back_wall_v1'
        if kwargs.get('continuous', False):
            raise ValueError('return_2d does not support automatic continuous-shot recovery')
        self.contacted = self.returned = False
        self.goals_scored = self.goals_conceded = 0
        self.goal_scored = self.goal_conceded = False
        kwargs.setdefault('episode_seconds', 6.)
        super().__init__(**kwargs)
        self.return_y = float(self.physics.model.geom('table').pos[1])
        if self.back_wall_drill:
            model = self.physics.model
            self.back_wall_geoms = {
                model.geom(name).id for name in (
                    'rail_end_pos_left', 'rail_end_pos_right',
                    'corner_ul_end_straight', 'corner_ur_end_straight',
                    'nub_ul_end', 'nub_ur_end')
            }
        self.observation_space = spaces.Box(-np.inf, np.inf, (12,), dtype=np.float32)

    def _back_wall_contact(self):
        for contact in self.physics.data.contact:
            if contact.dist <= 0 and (
                (contact.geom1 == self.puck_geom and contact.geom2 in self.back_wall_geoms)
                or (contact.geom2 == self.puck_geom and contact.geom1 in self.back_wall_geoms)
            ):
                return True
        return False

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
            if not self.contacted and self._contact():
                self.contacted = True
                if self.back_wall_drill:
                    reward += .25
            if (self.contacted and not self.returned
                    and before_y < self.return_y <= state['puck_y']
                    and state['puck_vy'] > 0):
                self.returned = True
                if self.scenario_stats is not None:
                    self.scenario_stats['clearance_time'] = float(state['time'])
                if not self.back_wall_drill:
                    reward += self.return_bonus
            goal = self.physics.check_goal()
            if goal is not None:
                self.goal_scored = goal == 'opponent'
                self.goal_conceded = goal == 'robot'
                self.goals_scored += int(self.goal_scored)
                self.goals_conceded += int(self.goal_conceded)
                reward += (10 if self.back_wall_drill else 1) * (
                    int(self.goal_scored) - int(self.goal_conceded))
                self.outcome = 'goal_scored' if self.goal_scored else 'goal_conceded'
                terminated = True
            elif self.back_wall_drill and self._back_wall_contact():
                self.outcome = 'opponent_back_wall'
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

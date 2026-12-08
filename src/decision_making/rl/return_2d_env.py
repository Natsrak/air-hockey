# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Single-mallet return drill: play each incoming puck until a goal or horizon."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from decision_making.hardware.observations import PositionHistory, encode_goal_features

from .interception_2d_env import Interception2DEnv
from .rejection import account_step
from .shot_sampler import slow_opening

AIM_EPISODE_FIELDS = ('aimed_shot', 'aim_reward_total', 'rejected_seconds')
AIM_METRIC_FIELDS = ('goal_difference_per_100', 'aimed_shot_rate', 'aimed_shot_conversion',
                     'mean_aim_reward_total', 'mean_rejected_seconds')
REFIRE_METRIC_FIELDS = ('mean_refires', 'refire_episode_rate', 'post_refire_goal_rate',
                        'post_refire_concession_rate', 'post_refire_timeout_rate',
                        'post_refire_wall_rate')


def refire_metrics(episodes):
    refired = [ep for ep in episodes if ep['refire_count']]
    return dict(mean_refires=sum(ep['refire_count'] for ep in episodes) / len(episodes),
                refire_episode_rate=len(refired) / len(episodes),
                **{f'post_refire_{name}_rate': sum(ep['outcome'] == outcome for ep in refired) / max(1, len(refired))
                   for name, outcome in (('goal', 'goal_scored'), ('concession', 'goal_conceded'),
                                         ('timeout', 'timeout'), ('wall', 'opponent_back_wall'))})


def aim_metrics(episodes):
    aimed = [ep for ep in episodes if ep['aimed_shot']]
    return dict(
        goal_difference_per_100=100 * sum(ep['goals_scored'] - ep['goals_conceded']
                                          for ep in episodes) / len(episodes),
        aimed_shot_rate=len(aimed) / len(episodes),
        aimed_shot_conversion=sum(ep['goals_scored'] for ep in aimed) / max(1, len(aimed)),
        mean_aim_reward_total=sum(ep['aim_reward_total'] for ep in episodes) / len(episodes),
        mean_rejected_seconds=sum(ep['rejected_seconds'] for ep in episodes) / len(episodes))


def back_wall_geoms(model, *, end='pos'):
    corners = ('ul', 'ur') if end == 'pos' else ('ll', 'lr')
    names = [f'rail_end_{end}_{side}' for side in ('left', 'right')]
    names += [f'corner_{corner}_end_straight' for corner in corners]
    names += [f'nub_{corner}_end' for corner in corners]
    return {model.geom(name).id for name in names}


class Return2DEnv(Interception2DEnv):
    """Play one puck using the legacy clearance drill or the back-wall drill."""

    supports_recovery = True

    def __init__(self, *, return_bonus=.25, return_profile='legacy', aim_bonus=None,
                 near_miss_bonus=None, refire=None, opening_focus=False, opening_goal_bonus=0.,
                 opening_near_miss_bonus=0., stop_at_first_refire=False, **kwargs):
        if return_profile not in ('legacy', 'back_wall_v1'):
            raise ValueError('Invalid return_profile')
        if type(return_bonus) not in (int, float) or not np.isfinite(return_bonus) or return_bonus < 0:
            raise ValueError("return_bonus must be finite and nonnegative")
        self.return_bonus = float(return_bonus)
        self.back_wall_drill = return_profile == 'back_wall_v1'
        if refire is not None and (type(refire) is not bool or not self.back_wall_drill):
            raise ValueError('refire requires the back-wall return drill')
        self.refire = refire
        if type(stop_at_first_refire) is not bool or (stop_at_first_refire and refire is not True):
            raise ValueError('stop_at_first_refire requires refire')
        self.stop_at_first_refire = stop_at_first_refire
        if (type(opening_goal_bonus) not in (int, float) or not np.isfinite(opening_goal_bonus)
                or opening_goal_bonus < 0 or (opening_goal_bonus and refire is not True)):
            raise ValueError('Opening goal bonus requires refire and a finite nonnegative value')
        self.opening_goal_bonus = opening_goal_bonus
        if (type(opening_near_miss_bonus) not in (int, float) or not np.isfinite(opening_near_miss_bonus)
                or opening_near_miss_bonus < 0 or (opening_near_miss_bonus and refire is not True)):
            raise ValueError('Opening near-miss bonus requires refire and a finite nonnegative value')
        self.opening_near_miss_bonus = opening_near_miss_bonus
        if type(opening_focus) is not bool or (opening_focus and (
                refire is not True or not kwargs.get('shot_mixture')
                or kwargs.get('scenario_mixture') is not None)):
            raise ValueError('Opening focus requires sampled refire openings')
        self.opening_focus = opening_focus
        self.refire_count = 0
        if aim_bonus is not None and (not self.back_wall_drill or type(aim_bonus) not in (int, float)
                                     or not np.isfinite(aim_bonus) or aim_bonus < 0):
            raise ValueError('aim_bonus requires back_wall_v1 and a finite nonnegative value')
        self.aim_bonus = aim_bonus
        if near_miss_bonus is not None and (
                not self.back_wall_drill or type(near_miss_bonus) not in (int, float)
                or not np.isfinite(near_miss_bonus) or near_miss_bonus < 0):
            raise ValueError('near_miss_bonus requires back_wall_v1 and a finite nonnegative value')
        self.near_miss_bonus = near_miss_bonus
        self.near_miss_reward_total = 0.
        self.aimed_shot = False
        self.rejected_seconds = 0.
        self._scoring_curriculum = None
        if kwargs.get('continuous', False):
            raise ValueError('return_2d does not support automatic continuous-shot recovery')
        self.contacted = self.returned = False
        self.goals_scored = self.goals_conceded = 0
        self.goal_scored = self.goal_conceded = False
        kwargs.setdefault('episode_seconds', 12. if refire else 6.)
        super().__init__(**kwargs)
        table = self.physics.model.geom('table')
        self.return_y = float(table.pos[1])
        if self.refire:
            self.refire_y = float(table.pos[1] + table.size[1] - .100)
            left, right = self.physics.goal_puck_center_bounds('rail_end_neg')
            self.robot_goal = np.array([(left + right) / 2, table.pos[1] - table.size[1]])
        if aim_bonus is not None:
            self.opponent_goal_y = float(table.pos[1] + table.size[1])
        if aim_bonus is not None or near_miss_bonus is not None or opening_near_miss_bonus:
            self.opponent_mouth = self.physics.goal_puck_center_bounds('rail_end_pos')
        if self.back_wall_drill:
            self.back_wall_geoms = back_wall_geoms(self.physics.model)
        self.observation_space = spaces.Box(-np.inf, np.inf, (12,), dtype=np.float32)

    def _back_wall_contact(self):
        for contact in self.physics.data.contact:
            if contact.dist <= 0 and (
                (contact.geom1 == self.puck_geom and contact.geom2 in self.back_wall_geoms)
                or (contact.geom2 == self.puck_geom and contact.geom1 in self.back_wall_geoms)
            ):
                return True
        return False

    def _wall_miss_reward(self, x, bonus):
        left, right = self.opponent_mouth
        distance = max(0., left - x, x - right)
        return bonus * max(0., 1. - distance / .100)

    def _observation(self):
        return np.concatenate((super()._observation(), encode_goal_features(
            self.goal_scored, self.goal_conceded, self.goals_scored, self.goals_conceded)))

    def _opening_shot_seconds(self):
        return 6. if self.refire else super()._opening_shot_seconds()

    def _sample_shot(self, options):
        if not self.opening_focus or {'shot_type', 'puck_position', 'puck_velocity'} & options.keys():
            return super()._sample_shot(options)
        draw = self.np_random.random()
        if draw < .75:
            branch = 'original' if draw < .5 else 'right_bank'
            sampled = super()._sample_shot(options if draw < .5 else dict(options, shot_type='right_bank'))
        else:
            branch = 'slow'
            for _ in range(128):
                sampled = super()._sample_shot(options)
                if slow_opening(self.shot_metadata):
                    break
            else:
                raise ValueError('Could not sample a slow opening in 128 proposals')
        self.shot_metadata['opening_focus_branch'] = branch
        return sampled

    def _refire_puck(self, x):
        position = (x, self.refire_y)
        direction = self.robot_goal - position
        self._spawn_puck(position, direction / np.linalg.norm(direction))
        self.puck_history = PositionHistory()
        self.refire_count += 1
        self.refire_armed = self.rally_contacted = False

    def _info(self, accepted=True):
        info = super()._info(accepted)
        info.update(is_success=self.returned, contacted=self.contacted,
                    successful_return=self.returned, goals_scored=self.goals_scored,
                    goals_conceded=self.goals_conceded)
        if self.aim_bonus is not None:
            info.update(aimed_shot=self.aimed_shot,
                        aim_reward_total=self.aim_bonus if self.aimed_shot else 0.,
                        rejected_seconds=self.rejected_seconds)
        if self._scoring_curriculum is not None:
            info.update(curriculum_phase=self.curriculum_phase, easy_scoring_feed=self.easy_scoring_feed)
        if self.near_miss_bonus is not None:
            info['near_miss_reward_total'] = self.near_miss_reward_total
        if self.refire is not None:
            info['refire_count'] = self.refire_count
        return info

    def set_scoring_curriculum(self, curriculum, completed_steps):
        self._scoring_curriculum = curriculum
        self._scoring_steps = completed_steps

    def reset(self, *, seed=None, options=None):
        self.contacted = self.returned = False
        self.refire_count = 0
        self.refire_armed = self.rally_contacted = False
        self.aimed_shot = False
        self.near_miss_reward_total = 0.
        self.rejected_seconds = 0.
        self.goals_scored = self.goals_conceded = 0
        self.goal_scored = self.goal_conceded = False
        if self._scoring_curriculum is not None:
            from .curriculum import phase_at
            self.curriculum_phase, phase = phase_at(self._scoring_curriculum, self._scoring_steps)
            self.easy_scoring_feed = False
            probability = phase['easy_feed_probability']
            if probability and not options:
                gym.Env.reset(self, seed=seed)
                seed = None
                rng = self.np_random
                if rng.random() < probability:
                    self.easy_scoring_feed = True
                    center_x = float(self.physics.model.geom('table').pos[0])
                    x = rng.uniform(center_x - .120, center_x + .120)
                    options = dict(puck_position=(x, rng.uniform(.240, .430)),
                                   puck_velocity=(0., -rng.uniform(.06, .22)),
                                   mallet_x=x + rng.uniform(-.045, .045))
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
            before = self.physics.get_state()
            state = self._advance()
            contact = (self.refire or not self.contacted) and self._contact()
            if contact and not self.contacted:
                self.contacted = True
                if self.back_wall_drill:
                    reward += .25
            if self.refire:
                self.rally_contacted |= contact
                if state['puck_y'] < self.refire_y:
                    self.refire_armed = False
                elif (self.rally_contacted and before['puck_y'] < self.refire_y
                      and state['puck_vy'] > 0.):
                    self.refire_armed = True
            if (self.contacted and not self.returned
                    and before['puck_y'] < self.return_y <= state['puck_y']
                    and state['puck_vy'] > 0):
                self.returned = True
                if self.scenario_stats is not None:
                    self.scenario_stats['clearance_time'] = float(state['time'])
                if not self.back_wall_drill:
                    reward += self.return_bonus
                if self.aim_bonus is not None:
                    projected_x = state['puck_x'] + ((self.opponent_goal_y - state['puck_y'])
                                                   * state['puck_vx'] / state['puck_vy'])
                    self.aimed_shot = self.opponent_mouth[0] <= projected_x <= self.opponent_mouth[1]
                    if self.aimed_shot:
                        reward += self.aim_bonus
            goal = self.physics.check_goal()
            if goal is not None:
                self.goal_scored = goal == 'opponent'
                self.goal_conceded = goal == 'robot'
                self.goals_scored += int(self.goal_scored)
                self.goals_conceded += int(self.goal_conceded)
                reward += (10 if self.back_wall_drill else 1) * (
                    int(self.goal_scored) - int(self.goal_conceded))
                if self.goal_scored and self.refire_count == 0:
                    reward += self.opening_goal_bonus
                self.outcome = 'goal_scored' if self.goal_scored else 'goal_conceded'
                terminated = True
            elif self.back_wall_drill and self._back_wall_contact():
                if (self.opening_near_miss_bonus and self.refire_count == 0
                        and self.returned and before['puck_vy'] > 0):
                    reward += self._wall_miss_reward(state['puck_x'], self.opening_near_miss_bonus)
                if self.refire and self.refire_armed:
                    if state['time'] < self.episode_seconds - 1e-10:
                        if not self.stop_at_first_refire:
                            self._refire_puck(state['puck_x'])
                            break
                        self.outcome = 'opening_rally_ended'
                        terminated = True
                    else:
                        self.outcome = 'timeout'
                        truncated = True
                else:
                    if self.near_miss_bonus is not None and self.contacted and before['puck_vy'] > 0:
                        self.near_miss_reward_total = self._wall_miss_reward(state['puck_x'], self.near_miss_bonus)
                        reward += self.near_miss_reward_total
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
        if self._scoring_curriculum is not None:
            self._scoring_steps += 1
        if self.render_mode == 'human':
            self.render()
        return self._observation(), reward, terminated, truncated, self._info(accepted)

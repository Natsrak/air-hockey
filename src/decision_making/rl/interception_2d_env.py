# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Single-mallet XY interception, optionally with repeated shots and recovery."""
import math

import numpy as np
from gymnasium import spaces

from decision_making.physics.gantry_motion import CubicGantry2D
from decision_making.hardware.observations import encode_observation
from decision_making.rl.interception_env import InterceptionEnv
from .rejection import account_step, validate_rate


FIRST_CONTACT_FIELDS = ('opponentward_hit', 'projected_goal_mouth_hit',
                        'projected_goal_x_m', 'first_contact_bonus')
FIRST_CONTACT_SPEED_FIELDS = ('outgoing_vx', 'outgoing_vy', 'forward_speed_bonus',
                              'first_contact_seconds')
FIRST_CONTACT_METRICS = ('opponentward_hit_rate', 'projected_goal_mouth_hit_rate',
                         'mean_first_contact_bonus')


def goal_alignment(projected_x, mouth):
    """Score aim from 1 at the mouth center, halving one half-width out."""
    left, right = mouth
    widths_from_center = abs(projected_x - (left + right) / 2.) / ((right - left) / 2.)
    return math.exp(-math.log(2.) * min(widths_from_center, 40.) ** 2)


def first_contact_metrics(records):
    """Average the first-contact rates and bonus over episodes."""
    return {metric: float(np.mean([row.get(field, 0.) for row in records]))
            for metric, field in zip(FIRST_CONTACT_METRICS,
                                     (*FIRST_CONTACT_FIELDS[:2], 'first_contact_bonus'))}


class Interception2DEnv(InterceptionEnv):
    """XY targets passed through a coordinated CoreXY cubic planner."""
    def __init__(self, *, workspace=None, scenario_mixture=None, action_mode="xy",
                 arrival_time_range_s=None, possession_stationary_probability=.5,
                 rejection_penalty_per_second=0., first_contact_shaping=None, slow_feed_seconds=None,
                 contact_reward=1., miss_reward=-1., honor_feed_timeout=False, **kwargs):
        """Validate rewards and scenarios, then build the XY planner and spaces."""
        # Contact reward must be finite and nonnegative.
        if type(contact_reward) not in (int, float) or not np.isfinite(contact_reward) or contact_reward < 0.:
            raise ValueError('contact_reward must be a finite nonnegative number')
        self.contact_reward = float(contact_reward)
        # Miss reward must be finite and nonpositive.
        if type(miss_reward) not in (int, float) or not np.isfinite(miss_reward) or miss_reward > 0.:
            raise ValueError('miss_reward must be a finite nonpositive number')
        # Feed timeouts only apply to slow feeds.
        if type(honor_feed_timeout) is not bool or (honor_feed_timeout and slow_feed_seconds is None):
            raise ValueError('honor_feed_timeout requires slow feeds')
        self.miss_reward = float(miss_reward)
        self.honor_feed_timeout = honor_feed_timeout
        self.rejection_penalty_per_second = validate_rate(rejection_penalty_per_second)
        self._reset_accounting()
        from dataclasses import replace
        from decision_making.physics.gantry_motion import MotionLimits
        from .hardware_scenarios import operating_bounds, validate_mixture
        fixed_bounds = operating_bounds(workspace) if workspace is not None else None
        # A fixed hardware workspace narrows the X limits.
        if fixed_bounds is not None:
            kwargs['limits'] = replace(kwargs.get('limits', MotionLimits()),
                                       x_min=float(fixed_bounds[0, 0]), x_max=float(fixed_bounds[0, 1]))
        # Probability must lie in [0, 1].
        if not np.isfinite(possession_stationary_probability) or not 0 <= possession_stationary_probability <= 1:
            raise ValueError('Invalid possession stationary probability')
        self.possession_stationary_probability = possession_stationary_probability
        self.supports_possession = True
        self.scenario_mixture = scenario_mixture
        self.slow_feed_seconds = slow_feed_seconds
        self.scenario_launch_y = kwargs.get('launch_y_range', (.75, 1.15))
        self.scenario_stats = None
        self._preparing = False
        # Scenario training runs single episodes with no recovery warmup.
        if scenario_mixture is not None:
            validate_mixture(scenario_mixture, slow_feeds=slow_feed_seconds is not None)
            # Reject continuous play and recovery warmup.
            if kwargs.get('continuous', False) or any(kwargs.get('initial_recovery_seconds', (0, 0))):
                raise ValueError('Scenarios require single episodes without recovery warmup')
        super().__init__(**kwargs)
        # Slow feeds need an XY sampler and a horizon past the episode length.
        if slow_feed_seconds is not None and (not self.shot_sampler or action_mode != 'xy'
                or not np.isfinite(slow_feed_seconds) or slow_feed_seconds <= self.episode_seconds):
            raise ValueError('Slow feeds require an XY shot sampler and an extended horizon')
        self.first_contact_shaping = first_contact_shaping
        # Hit shaping needs single-shot episodes and the opponent goal geometry.
        if first_contact_shaping is not None:
            # Reject continuous play.
            if self.continuous:
                raise ValueError('First-contact shaping requires single-shot episodes')
            model = self.physics.model
            table = model.geom('table')
            self.opponent_goal_y = float(table.pos[1] + table.size[1])
            self.opponent_goal_mouth = self.physics.goal_puck_center_bounds('rail_end_pos')
            self.wall_geoms = {i for i in range(model.ngeom)
                               if (model.geom(i).name or '').startswith(('rail_', 'corner_', 'nub_'))}
        # Scenario launches must lie ahead of defense and use supported shots.
        if scenario_mixture is not None:
            from .shot_sampler import interval
            lo, hi = interval(self.scenario_launch_y, 'launch_y_range', positive=True)
            radius = float(self.physics.model.geom('puck_geom').size[0])
            length = float(2*self.physics.model.geom('table').size[1])
            # Launch band must sit between the defense line and the far rail.
            if not self.defense_y+self.contact_radius < lo <= hi < length-radius:
                raise ValueError('Scenario launches must be inside table and ahead of defense')
            # Only direct and single-bank shots.
            if self.shot_sampler and set(self.shot_sampler.mixture)-{'direct', 'left_bank', 'right_bank'}:
                raise ValueError('Scenario shot_mixture supports direct/left_bank/right_bank')
        self.action_mode = action_mode
        from decision_making.hardware.actions import validate_arrival_time_range
        self.arrival_time_range_s = validate_arrival_time_range(
            [.02, 1.] if arrival_time_range_s is None else arrival_time_range_s)
        self.bounds = np.array([self.physics.model.actuator(f'mallet_{a}_target').ctrlrange
                                for a in ('x', 'y')])
        self.planned_motion = True
        self.bounds[0] = [self.limits.x_min, self.limits.x_max]
        # Clamp to the fixed hardware workspace.
        if fixed_bounds is not None:
            # It must fit inside the simulation and contain the defense line.
            if (np.any(fixed_bounds < self.bounds[:, :1]) or np.any(fixed_bounds > self.bounds[:, 1:])
                    or not fixed_bounds[1, 0] <= self.defense_y <= fixed_bounds[1, 1]):
                raise ValueError('Operating workspace must fit simulation and contain defense_y')
            self.bounds = fixed_bounds
        from decision_making.physics.gantry_motion import VelocityGantry2D
        motion_class = VelocityGantry2D if action_mode in ("xy_velocity", "xy_velocity_time") else CubicGantry2D
        # Timed actions use the explicit-duration planner.
        if action_mode == "xy_velocity_time":
            from decision_making.physics.gantry_motion import TimedVelocityGantry2D
            motion_class = TimedVelocityGantry2D
        self.xy_motion = motion_class(self.bounds, self.limits.max_speed,
                                       self.limits.max_acceleration, self.limits.max_acceleration_x,
                                       self.limits.max_acceleration_y)
        self.motion, self.y_motion = self.xy_motion.axis(0), self.xy_motion.axis(1)
        self.action_space = spaces.Box(-1., 1., (5 if action_mode == "xy_velocity_time" else 4 if action_mode == "xy_velocity" else 2,), dtype=np.float32)
        size = 8
        self.observation_space = spaces.Box(-np.inf, np.inf, (size,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        """Reset by scenario when a mixture is set, else the base shot reset."""
        self._reset_accounting()
        # Scenario mixtures use the hardware drill reset.
        if self.scenario_mixture is not None:
            from .hardware_scenarios import reset_scenario
            result = reset_scenario(self, seed, options)
        else:
            result = super().reset(seed=seed, options=options)
        self._reset_accounting()
        return result[0], self._info()

    def _reset_accounting(self):
        """Zero the per-episode movement and rejection tallies."""
        self.task_reward_total = self.rejection_penalty_total = 0.
        self.path_length_m = self.stationary_seconds = 0.
        self.policy_command_count = self.policy_rejected_commands = self.movement_contacts = 0
        self.rejection_reasons = {}
        self._movement_contact_active = False
        self._capture_policy_request = False
        self._policy_request = None

    def _movement_info(self):
        """Package movement and rejection tallies for info."""
        return dict(task_reward_total=self.task_reward_total,
                    rejection_penalty_total=self.rejection_penalty_total,
                    path_length_m=self.path_length_m, stationary_seconds=self.stationary_seconds,
                    contact_count=self.movement_contacts, command_count=self.policy_command_count,
                    rejected_commands=self.policy_rejected_commands,
                    rejection_reasons=dict(self.rejection_reasons))

    @account_step
    def step(self, action):
        """Step the base env, tallying planner rejections."""
        return super().step(action)

    def _observation(self):
        """Encode puck and mallet sensor values."""
        return encode_observation(*self._sensor_values())

    def _episode_limit(self):
        """Feed timeout overrides the episode length when honored."""
        # Honor the sampled feed's own time limit.
        if self.honor_feed_timeout:
            return self.shot_metadata.get('episode_seconds', self.episode_seconds)
        return super()._episode_limit()

    def _contact_bonus(self, shot_result):
        """Score the first contact's direction, speed and goal aim."""
        # No shaping configured.
        if self.first_contact_shaping is None:
            return 0.
        shot_result.update(opponentward_hit=False, projected_goal_mouth_hit=False,
                           projected_goal_x_m=None, first_contact_bonus=0.,
                           outgoing_vx=None, outgoing_vy=None, forward_speed_bonus=0.,
                           first_contact_seconds=float(self.physics.data.time))
        contacts = self.physics.puck_contacts
        # Unless measured, wall-pinned contacts earn no bonus.
        if not self.first_contact_shaping.get('measure_wall_contacts', False) and any(
                contact.dist <= 0 and self.puck_geom in (contact.geom1, contact.geom2)
                and (contact.geom1 in self.wall_geoms or contact.geom2 in self.wall_geoms)
                for contact in contacts):
            return 0.
        # Contact detection follows mj_forward. Integrate its impulse using
        # the current command, with no additional policy action.
        outgoing = self._advance()
        vy = outgoing['puck_vy']
        shot_result.update(outgoing_vx=outgoing['puck_vx'], outgoing_vy=vy)
        # Only opponentward hits earn a bonus.
        if vy <= 0.:
            return 0.
        shot_result['opponentward_hit'] = True
        direction = self.first_contact_shaping['direction_bonus']
        curve = self.first_contact_shaping.get('forward_speed_curve')
        speed_bonus = float(np.interp(vy, *zip(*curve))) if curve else 0.
        weight_speed = self.first_contact_shaping.get('weight_speed_by_goal_aim', False)
        projected = outgoing['puck_x'] + (self.opponent_goal_y - outgoing['puck_y']) * outgoing['puck_vx'] / vy
        # A sideways hit cannot be projected to the goal line.
        if not math.isfinite(projected):
            speed_bonus = 0. if weight_speed else speed_bonus
            bonus = direction + speed_bonus
            shot_result.update(forward_speed_bonus=speed_bonus, first_contact_bonus=bonus)
            return bonus
        left, right = self.opponent_goal_mouth
        aim_weight = goal_alignment(projected, self.opponent_goal_mouth)
        placement = self.first_contact_shaping['placement_bonus'] * aim_weight
        # Optionally scale the speed bonus by aim.
        if weight_speed:
            speed_bonus *= aim_weight
        bonus = direction + speed_bonus + placement
        shot_result.update(projected_goal_x_m=projected,
                           projected_goal_mouth_hit=left <= projected <= right,
                           forward_speed_bonus=speed_bonus,
                           first_contact_bonus=bonus)
        return bonus

    def _info(self, accepted=True):
        """Add movement, target and scenario stats to info."""
        info = super()._info(accepted)
        info['opponent_present'] = False
        # Report the planned Y target.
        if self.planned_motion:
            info['target_y'] = self.y_motion.target
        # Add scenario stats when running a scenario.
        if self.scenario_stats is not None:
            info.update(self.scenario_stats)
        info.update(self._movement_info())
        return info

    def _reset_motion(self, mallet_x):
        """Hold the mallet at rest on the defense line."""
        self.xy_motion.reset((mallet_x, self.defense_y))

    def _center(self):
        """Home position: center X on the defense line."""
        return np.array([super()._center()[0], self.defense_y])

    def _action_target(self, action):
        """Decode an action into a planner target for the action mode."""
        # Timed velocity, velocity, or plain XY position actions.
        if self.action_mode == "xy_velocity_time":
            from decision_making.hardware.actions import decode_timed_action
            return decode_timed_action(action, self.bounds, self.limits.max_speed, self.arrival_time_range_s)
        # Velocity actions add arrival velocity.
        if self.action_mode == "xy_velocity":
            from decision_making.hardware.actions import decode_action
            return decode_action(action, self.bounds, self.limits.max_speed)
        return self.bounds[:, 0]+(action+1)*.5*(self.bounds[:, 1]-self.bounds[:, 0])

    def _command(self, target):
        """Send the target to the planner and tally policy rejections."""
        accepted = self.xy_motion.command(target)
        # Count only the policy's own request, with its rejection reason.
        if self._capture_policy_request:
            from .motion_diagnostics import command_reason
            reason = command_reason(self.xy_motion, target, accepted)
            self._policy_request = accepted, reason
            self._capture_policy_request = False
            self.policy_command_count += 1
            self.policy_rejected_commands += int(not accepted)
            # Tally rejections by reason.
            if not accepted:
                self.rejection_reasons[reason] = self.rejection_reasons.get(reason, 0) + 1
        # Scenario stats count every command outside setup.
        if self.scenario_stats is not None and not self._preparing:
            self.scenario_stats['command_count'] += 1
            self.scenario_stats['rejected_commands'] += int(not accepted)
        return accepted

    def _advance(self):
        """Advance one tick, tracking path, stationary time and contacts."""
        before = self.physics.get_state()
        target, _ = self.xy_motion.advance(self.dt)
        state = self.physics.step(mallet_target=tuple(target))
        # Movement stats skip scenario setup.
        if not self._preparing:
            distance = float(np.hypot(state['mallet_x']-before['mallet_x'], state['mallet_y']-before['mallet_y']))
            self.path_length_m += distance
            self.stationary_seconds += self.dt * int(distance/self.dt < .005)
            contact = self._contact()
            self.movement_contacts += int(contact and not self._movement_contact_active)
            self._movement_contact_active = contact
        # Scenario stats track contacts and the incoming shot's speed.
        if self.scenario_stats is not None and not self._preparing:
            contact = self._contact()
            self.scenario_stats['contact_count'] += int(contact and not self._contact_active)
            self._contact_active = contact
            # Record the incoming speed once the puck enters the workspace.
            if (self.shot_metadata.get('scenario') in ('ordinary', 'fast')
                    and self.scenario_stats['incoming_speed'] is None
                    and state['puck_y'] <= self.bounds[1, 1] and state['puck_vy'] < 0):
                self.scenario_stats['incoming_speed'] = float(np.hypot(state['puck_vx'], state['puck_vy']))
        return state

    def _miss(self, s):
        """True once the puck passes the mallet's reach or scores on the robot."""
        return (s['puck_y'] < self.bounds[1, 0]-self.contact_radius
                or self.physics.check_goal() == 'robot')

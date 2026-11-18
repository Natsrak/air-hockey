"""Single-mallet XY interception, optionally with repeated shots and recovery."""
import numpy as np
from gymnasium import spaces

from decision_making.physics.gantry_motion import CubicGantry2D
from decision_making.hardware.observations import encode_observation
from decision_making.rl.interception_env import InterceptionEnv
from .rejection import account_step, validate_rate


class Interception2DEnv(InterceptionEnv):
    """XY targets passed through a coordinated CoreXY cubic planner."""
    def __init__(self, *, workspace=None, scenario_mixture=None, action_mode="xy", arrival_time_range_s=None, possession_stationary_probability=.5, rejection_penalty_per_second=0., **kwargs):
        self.rejection_penalty_per_second = validate_rate(rejection_penalty_per_second)
        self._reset_accounting()
        from dataclasses import replace
        from decision_making.physics.gantry_motion import MotionLimits
        from .hardware_scenarios import operating_bounds, validate_mixture
        fixed_bounds = operating_bounds(workspace) if workspace is not None else None
        if fixed_bounds is not None:
            kwargs['limits'] = replace(kwargs.get('limits', MotionLimits()),
                                       x_min=float(fixed_bounds[0, 0]), x_max=float(fixed_bounds[0, 1]))
        if not np.isfinite(possession_stationary_probability) or not 0 <= possession_stationary_probability <= 1:
            raise ValueError('Invalid possession stationary probability')
        self.possession_stationary_probability = possession_stationary_probability
        self.supports_possession = True
        self.scenario_mixture = scenario_mixture
        self.scenario_launch_y = kwargs.get('launch_y_range', (.75, 1.15))
        self.scenario_stats = None
        self._preparing = False
        if scenario_mixture is not None:
            validate_mixture(scenario_mixture)
            if kwargs.get('continuous', False) or any(kwargs.get('initial_recovery_seconds', (0, 0))):
                raise ValueError('Scenarios require single episodes without recovery warmup')
        super().__init__(**kwargs)
        if scenario_mixture is not None:
            from .shot_sampler import interval
            lo, hi = interval(self.scenario_launch_y, 'launch_y_range', positive=True)
            radius = float(self.physics.model.geom('puck_geom').size[0])
            length = float(2*self.physics.model.geom('table').size[1])
            if not self.defense_y+self.contact_radius < lo <= hi < length-radius:
                raise ValueError('Scenario launches must be inside table and ahead of defense')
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
        if fixed_bounds is not None:
            if (np.any(fixed_bounds < self.bounds[:, :1]) or np.any(fixed_bounds > self.bounds[:, 1:])
                    or not fixed_bounds[1, 0] <= self.defense_y <= fixed_bounds[1, 1]):
                raise ValueError('Operating workspace must fit simulation and contain defense_y')
            self.bounds = fixed_bounds
        from decision_making.physics.gantry_motion import VelocityGantry2D
        motion_class = VelocityGantry2D if action_mode in ("xy_velocity", "xy_velocity_time") else CubicGantry2D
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
        self._reset_accounting()
        if self.scenario_mixture is not None:
            from .hardware_scenarios import reset_scenario
            result = reset_scenario(self, seed, options)
        else:
            result = super().reset(seed=seed, options=options)
        self._reset_accounting()
        return result[0], self._info()

    def _reset_accounting(self):
        self.task_reward_total = self.rejection_penalty_total = 0.
        self.path_length_m = self.stationary_seconds = 0.
        self.policy_command_count = self.policy_rejected_commands = self.movement_contacts = 0
        self.rejection_reasons = {}
        self._movement_contact_active = False
        self._capture_policy_request = False
        self._policy_request = None

    def _movement_info(self):
        return dict(task_reward_total=self.task_reward_total,
                    rejection_penalty_total=self.rejection_penalty_total,
                    path_length_m=self.path_length_m, stationary_seconds=self.stationary_seconds,
                    contact_count=self.movement_contacts, command_count=self.policy_command_count,
                    rejected_commands=self.policy_rejected_commands,
                    rejection_reasons=dict(self.rejection_reasons))

    @account_step
    def step(self, action):
        return super().step(action)

    def _observation(self):
        return encode_observation(*self._sensor_values())

    def _info(self, accepted=True):
        info = super()._info(accepted)
        info['opponent_present'] = False
        if self.planned_motion:
            info['target_y'] = self.y_motion.target
        if self.scenario_stats is not None:
            info.update(self.scenario_stats)
        info.update(self._movement_info())
        return info

    def _reset_motion(self, mallet_x):
        self.xy_motion.reset((mallet_x, self.defense_y))

    def _center(self):
        return np.array([super()._center()[0], self.defense_y])

    def _action_target(self, action):
        if self.action_mode == "xy_velocity_time":
            from decision_making.hardware.actions import decode_timed_action
            return decode_timed_action(action, self.bounds, self.limits.max_speed, self.arrival_time_range_s)
        if self.action_mode == "xy_velocity":
            from decision_making.hardware.actions import decode_action
            return decode_action(action, self.bounds, self.limits.max_speed)
        return self.bounds[:, 0]+(action+1)*.5*(self.bounds[:, 1]-self.bounds[:, 0])

    def _command(self, target):
        accepted = self.xy_motion.command(target)
        if self._capture_policy_request:
            from .motion_diagnostics import command_reason
            reason = command_reason(self.xy_motion, target, accepted)
            self._policy_request = accepted, reason
            self._capture_policy_request = False
            self.policy_command_count += 1
            self.policy_rejected_commands += int(not accepted)
            if not accepted:
                self.rejection_reasons[reason] = self.rejection_reasons.get(reason, 0) + 1
        if self.scenario_stats is not None and not self._preparing:
            self.scenario_stats['command_count'] += 1
            self.scenario_stats['rejected_commands'] += int(not accepted)
        return accepted

    def _advance(self):
        before = self.physics.get_state()
        target, _ = self.xy_motion.advance(self.dt)
        state = self.physics.step(mallet_target=tuple(target))
        if not self._preparing:
            distance = float(np.hypot(state['mallet_x']-before['mallet_x'], state['mallet_y']-before['mallet_y']))
            self.path_length_m += distance
            self.stationary_seconds += self.dt * int(distance/self.dt < .005)
            contact = self._contact()
            self.movement_contacts += int(contact and not self._movement_contact_active)
            self._movement_contact_active = contact
        if self.scenario_stats is not None and not self._preparing:
            contact = self._contact()
            self.scenario_stats['contact_count'] += int(contact and not self._contact_active)
            self._contact_active = contact
            if (self.shot_metadata.get('scenario') in ('ordinary', 'fast')
                    and self.scenario_stats['incoming_speed'] is None
                    and state['puck_y'] <= self.bounds[1, 1] and state['puck_vy'] < 0):
                self.scenario_stats['incoming_speed'] = float(np.hypot(state['puck_vx'], state['puck_vy']))
        return state

    def _miss(self, s):
        return (s['puck_y'] < self.bounds[1, 0]-self.contact_radius
                or self.physics.check_goal() == 'robot')

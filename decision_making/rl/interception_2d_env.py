"""Single-mallet XY interception, optionally with repeated shots and recovery."""
import numpy as np
from gymnasium import spaces

from decision_making.physics.gantry_motion import CubicGantry1D, MotionLimits
from decision_making.rl.interception_env import InterceptionEnv


class Interception2DEnv(InterceptionEnv):
    """XY targets; optional recovery uses independent acceleration-limited axes.

    This is an axis-wise approximation, not a calibrated CoreXY motor model.
    Legacy single-shot mode continues to command position servos directly.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.bounds = np.array([self.physics.model.actuator(f'mallet_{a}_target').ctrlrange
                                for a in ('x', 'y')])
        self.planned_motion = self.continuous or self.initial_recovery_seconds[1] > 0
        if self.planned_motion:
            self.bounds[0] = [self.limits.x_min, self.limits.x_max]
        self.y_motion = CubicGantry1D(MotionLimits(
            x_min=float(self.bounds[1, 0]), x_max=float(self.bounds[1, 1]),
            max_speed=self.limits.max_speed, max_acceleration=self.limits.max_acceleration))
        self._target = np.array([self._center()[0], self.defense_y])
        self.action_space = spaces.Box(-1., 1., (2,), dtype=np.float32)
        size = 9 + (8 if self.planned_motion else 0) + (3 if self.continuous else 0)
        self.observation_space = spaces.Box(-np.inf, np.inf, (size,), dtype=np.float32)

    def _observation(self):
        s = self.physics.get_state()
        planner = []
        if self.planned_motion:
            for motion in (self.motion, self.y_motion):
                planner.extend([*motion.state(), motion.target, motion.remaining])
        return np.array([s[f'{body}_{axis}'] for body in ('puck', 'mallet')
                         for axis in ('x', 'y', 'vx', 'vy')]
                        + [s['time']/self.episode_seconds] + planner
                        + self._controller_observation(), dtype=np.float32)

    def _info(self, accepted=True):
        info = super()._info(accepted)
        info['opponent_present'] = False
        if self.planned_motion:
            info['target_y'] = self.y_motion.target
        return info

    def _reset_motion(self, mallet_x):
        super()._reset_motion(mallet_x)
        self.y_motion.reset(self.defense_y)
        self._target = np.array([mallet_x, self.defense_y])

    def _center(self):
        return np.array([super()._center()[0], self.defense_y])

    def _action_target(self, action):
        return self.bounds[:, 0]+(action+1)*.5*(self.bounds[:, 1]-self.bounds[:, 0])

    def _command(self, target):
        self._target = np.asarray(target)
        if self.planned_motion:
            x_ok = self.motion.command(float(target[0]))
            y_ok = self.y_motion.command(float(target[1]))
            return x_ok and y_ok
        return True

    def _advance(self):
        target = self._target
        if self.planned_motion:
            target = (self.motion.advance(self.dt)[0], self.y_motion.advance(self.dt)[0])
        return self.physics.step(mallet_target=tuple(target))

    def _miss(self, s):
        return (s['puck_y'] < self.bounds[1, 0]-self.contact_radius
                or self.physics.check_goal() == 'robot')

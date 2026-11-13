"""Single-mallet XY interception, optionally with repeated shots and recovery."""
import numpy as np
from gymnasium import spaces

from decision_making.physics.gantry_motion import CubicGantry2D
from decision_making.rl.interception_env import InterceptionEnv


class Interception2DEnv(InterceptionEnv):
    """XY targets passed through a coordinated CoreXY cubic planner."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.bounds = np.array([self.physics.model.actuator(f'mallet_{a}_target').ctrlrange
                                for a in ('x', 'y')])
        self.planned_motion = True
        self.bounds[0] = [self.limits.x_min, self.limits.x_max]
        self.xy_motion = CubicGantry2D(self.bounds, self.limits.max_speed,
                                       self.limits.max_acceleration)
        self.motion, self.y_motion = self.xy_motion.axis(0), self.xy_motion.axis(1)
        self.action_space = spaces.Box(-1., 1., (2,), dtype=np.float32)
        size = 17 + (3 if self.continuous else 0)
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
        self.xy_motion.reset((mallet_x, self.defense_y))

    def _center(self):
        return np.array([super()._center()[0], self.defense_y])

    def _action_target(self, action):
        return self.bounds[:, 0]+(action+1)*.5*(self.bounds[:, 1]-self.bounds[:, 0])

    def _command(self, target):
        return self.xy_motion.command(target)

    def _advance(self):
        target, _ = self.xy_motion.advance(self.dt)
        return self.physics.step(mallet_target=tuple(target))

    def _miss(self, s):
        return (s['puck_y'] < self.bounds[1, 0]-self.contact_radius
                or self.physics.check_goal() == 'robot')

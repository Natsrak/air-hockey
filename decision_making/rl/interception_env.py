"""Fixed defensive-line interception; no policy or training implementation."""
from __future__ import annotations

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from decision_making.physics.air_hockey_physics import AirHockeyPhysics
from decision_making.physics.gantry_motion import CubicGantry1D, MotionLimits


class InterceptionEnv(gym.Env):
    """One incoming shot per episode, one normalized horizontal target per step.

    Success means any puck–mallet contact, not necessarily a successful return.
    Y is servo-held, not mechanically locked. All eight physical state components
    are observed, together with the controller's reference state and time.
    """
    metadata = {'render_modes': ['human']}

    def __init__(self, *, limits=MotionLimits(), defense_y=.207645,
                 frame_skip=10, episode_seconds=3., render_mode=None):
        super().__init__()
        if render_mode not in (None, 'human'):
            raise ValueError('render_mode must be None or human')
        if not isinstance(frame_skip, int) or frame_skip < 1:
            raise ValueError('frame_skip must be a positive integer')
        if not np.isfinite(episode_seconds) or episode_seconds <= 0:
            raise ValueError('episode_seconds must be positive')
        self.physics = AirHockeyPhysics()
        self.motion = CubicGantry1D(limits)
        self.limits = limits
        self.defense_y = float(defense_y)
        self.frame_skip = frame_skip
        self.episode_seconds = float(episode_seconds)
        self.render_mode = render_mode
        self._viewer = None
        self._finished = True
        model = self.physics.model
        xb = model.actuator('mallet_x_target').ctrlrange
        yb = model.actuator('mallet_y_target').ctrlrange
        if not (xb[0] <= limits.x_min < limits.x_max <= xb[1]
                and yb[0] <= defense_y <= yb[1]):
            raise ValueError('Requested workspace is outside the XML workspace')
        self.dt = float(model.opt.timestep)
        self.puck_geom = model.geom('puck_geom').id
        self.mallet_geom = model.geom('mallet_geom').id
        self.contact_radius = float(model.geom_size[self.puck_geom, 0] +
                                    model.geom_size[self.mallet_geom, 0])
        # Critical-damping estimate for the existing position servo. This is a
        # nominal simulation setting, NOT an identified physical gantry model.
        for axis in ('x', 'y'):
            dof = self.physics._dof[f'mallet_{axis}']
            mass = float(model.body('mallet').mass[0]) + model.dof_armature[dof]
            model.dof_damping[dof] = 2*np.sqrt(500.*mass)
        self.action_space = spaces.Box(-1., 1., (1,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (13,), dtype=np.float32)
        self.outcome = None

    def _observation(self):
        s = self.physics.get_state()
        mid = (self.limits.x_min+self.limits.x_max)/2
        half = (self.limits.x_max-self.limits.x_min)/2
        x_ref, v_ref = self.motion.state()
        # Fixed scaling; no learned normalization state needed for deployment.
        return np.array([
            (s['puck_x']-mid)/half, (s['puck_y']-self.defense_y)/1.358,
            s['puck_vx']/self.limits.max_speed, s['puck_vy']/self.limits.max_speed,
            (s['mallet_x']-mid)/half, (s['mallet_y']-self.defense_y)/1.358,
            s['mallet_vx']/self.limits.max_speed, s['mallet_vy']/self.limits.max_speed,
            (x_ref-mid)/half, v_ref/self.limits.max_speed,
            (self.motion.target-mid)/half, self.motion.remaining/5.,
            s['time']/self.episode_seconds,
        ], dtype=np.float32)

    def _contact(self):
        return any({c.geom1, c.geom2} == {self.puck_geom, self.mallet_geom}
                   and c.dist <= 0 for c in self.physics.data.contact)

    def _info(self, accepted=True):
        s = self.physics.get_state()
        return {'outcome': self.outcome, 'is_success': self.outcome == 'contact',
                'command_accepted': accepted, 'state': s,
                'target_x': self.motion.target,
                'tracking_error': s['mallet_x']-self.motion.state()[0]}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = {} if options is None else options
        unknown = set(options)-{'puck_position', 'puck_velocity', 'mallet_x'}
        if unknown:
            raise ValueError(f'Unknown reset options: {unknown}')
        # Easy no-bounce curriculum: vertical, slow shots across the workspace.
        x = self.np_random.uniform(self.limits.x_min, self.limits.x_max)
        position = np.asarray(options.get('puck_position', (x, .65)), dtype=float)
        velocity = np.asarray(options.get('puck_velocity', (0., -self.np_random.uniform(.35, .65))), dtype=float)
        mallet_x = float(options.get('mallet_x', (self.limits.x_min+self.limits.x_max)/2))
        if (position.shape != (2,) or velocity.shape != (2,)
                or not np.isfinite(position).all() or not np.isfinite(velocity).all()
                or velocity[1] >= 0):
            raise ValueError('Shot must have finite 2D position/velocity and negative vy')
        radius = self.physics.model.geom_size[self.puck_geom, 0]
        if not (radius < position[0] < .6564-radius and
                self.defense_y+self.contact_radius < position[1] < 1.358-radius):
            raise ValueError('Shot must start inside the table and ahead of the mallet')
        self.motion.reset(mallet_x)
        self.physics.reset(puck_position=tuple(position), puck_velocity=tuple(velocity),
                           mallet_position=(mallet_x, self.defense_y))
        self.outcome, self._finished = None, False
        return self._observation(), self._info()

    def step(self, action):
        if self._finished:
            raise RuntimeError('Call reset() before stepping a new episode')
        action = np.asarray(action, dtype=float)
        if action.shape != (1,) or not np.isfinite(action).all():
            raise ValueError('Expected one finite action with shape (1,)')
        a = float(np.clip(action[0], -1., 1.))
        target = self.limits.x_min+(a+1)*.5*(self.limits.x_max-self.limits.x_min)
        accepted = self.motion.command(target)
        terminated = truncated = False
        reward = 0.
        for _ in range(self.frame_skip):
            x_ref, _ = self.motion.advance(self.dt)
            s = self.physics.step(mallet_target=(x_ref, self.defense_y))
            if self._contact():
                self.outcome, reward, terminated = 'contact', 1., True
            elif s['puck_y'] < s['mallet_y']-self.contact_radius:
                self.outcome, reward, terminated = 'miss', -1., True
            elif s['time'] >= self.episode_seconds-1e-10:
                self.outcome, truncated = 'timeout', True
            if terminated or truncated:
                break
        self._finished = terminated or truncated
        if self.render_mode == 'human':
            self.render()
        return self._observation(), reward, terminated, truncated, self._info(accepted)

    def render(self):
        if self.render_mode == 'human':
            import mujoco.viewer
            if self._viewer is None:
                self._viewer = mujoco.viewer.launch_passive(self.physics.model, self.physics.data)
            self._viewer.sync()

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        self.physics.close()


def analytical_action(observation, env):
    """No-bounce baseline using the same observation available to the policy."""
    o = observation
    half = (env.limits.x_max-env.limits.x_min)/2
    if o[3] >= -1e-8:
        return np.array([o[4]], dtype=np.float32).clip(-1, 1)
    time_to_line = -o[1]*1.358/(o[3]*env.limits.max_speed)
    crossing_normalized = o[0]+o[2]*env.limits.max_speed*time_to_line/half
    return np.array([np.clip(crossing_normalized, -1., 1.)], dtype=np.float32)


# Explicit name for the first stage; preserve existing imports.
Interception1DEnv = InterceptionEnv

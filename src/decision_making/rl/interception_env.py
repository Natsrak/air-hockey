# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Fixed defensive-line interception; no policy or training implementation."""
from __future__ import annotations

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from decision_making.physics.air_hockey_physics import AirHockeyPhysics
from decision_making.physics.gantry_motion import CubicGantry1D, MotionLimits
from .shot_sampler import ShotSampler, interval
from decision_making.hardware.observations import encode_observation, PositionHistory


class InterceptionEnv(gym.Env):
    """Single or repeated incoming shots, one horizontal target per decision.

    Success means any puck–mallet contact, not necessarily a successful return.
    Y is servo-held, not mechanically locked. Observations contain camera-derived
    puck kinematics and controller telemetry, never physical mallet ground truth.
    """
    metadata = {'render_modes': ['human']}
    contact_reward = 1.
    miss_reward = -1.

    def __init__(self, *, limits=MotionLimits(), defense_y=.207645,
                 frame_skip=10, episode_seconds=3., render_mode=None,
                 shot_mixture=None, shot_speed_range=(.35, .65),
                 launch_y_range=(.65, 1.15), shot_seconds=3.,
                 continuous=False, recovery_delay=(.1, .8),
                 randomize_mallet=False, initial_recovery_seconds=(0., 0.)):
        """Validate settings, build the table and 1D gantry, and define the spaces."""
        self.continuous = continuous
        self.randomize_mallet = randomize_mallet
        # Validate the shot and recovery settings.
        if type(continuous) is not bool or type(randomize_mallet) is not bool:
            raise ValueError('continuous and randomize_mallet must be booleans')
        self.recovery_delay = interval(recovery_delay, 'recovery_delay', positive=True)
        self.initial_recovery_seconds = interval(initial_recovery_seconds, 'initial_recovery_seconds')
        if self.initial_recovery_seconds[0] < 0:
            raise ValueError('initial_recovery_seconds cannot be negative')
        if not np.isfinite(shot_seconds) or shot_seconds <= 0:
            raise ValueError('shot_seconds must be positive')
        self.shot_seconds = float(shot_seconds)
        self.shot_sampler = (ShotSampler(mixture=shot_mixture, speed_range=shot_speed_range,
                                         launch_y_range=launch_y_range)
                             if shot_mixture is not None else None)
        self.mode = 'intercept'
        self.next_shot_at = self.shot_started = 0.
        self.shot_metadata = {}
        self.shot_counts = {'contact': 0, 'miss': 0, 'timeout': 0}
        self.shot_results = []
        super().__init__()
        # Validate render mode and timing.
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
        # The gantry limits and defense line must fit the simulated actuator range.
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
        self.observation_space = spaces.Box(-np.inf, np.inf, (8,), dtype=np.float32)
        self.puck_history = PositionHistory()
        self.outcome = None

    def _sensor_values(self):
        """Return camera-style puck kinematics and commanded mallet state."""
        s = self.physics.get_state()
        puck = self.puck_history.observe(s['time'], (s['puck_x'], s['puck_y']))
        x, vx = self.motion.state()
        y, vy = self.y_motion.state() if hasattr(self, 'y_motion') else (self.defense_y, 0.)
        # Ideal step-count position and planned velocity, not MuJoCo servo state.
        return puck, (x, y, vx, vy)

    def _observation(self):
        """Encode the normalized 8-value policy observation."""
        return encode_observation(*self._sensor_values(), limits=vars(self.limits),
                                  defense_y=self.defense_y)

    def _contact(self):
        """Whether the puck and mallet are touching this physics step."""
        return any({c.geom1, c.geom2} == {self.puck_geom, self.mallet_geom}
                   and c.dist <= 0 for c in self.physics.puck_contacts)

    def _contact_bonus(self, shot_result):
        """Extra reward on contact; none here, subclasses add shaping."""
        return 0.

    def _info(self, accepted=True):
        """Build the step info dict with outcome, state and shot tallies."""
        s = self.physics.get_state()
        return {'outcome': self.outcome, 'is_success': self.outcome == 'contact',
                'command_accepted': accepted, 'state': s,
                'target_x': self.motion.target,
                'tracking_error': s['mallet_x']-self.motion.state()[0],
                'controller_mode': self.mode, 'shot': dict(self.shot_metadata),
                'shot_counts': dict(self.shot_counts),
                'shot_results': [dict(r) for r in self.shot_results]}

    def _sample_shot(self, options):
        """Pick the incoming shot: from the mixture sampler, overrides, or a straight default."""
        custom = 'puck_position' in options or 'puck_velocity' in options
        # Use the shot mixture unless the caller pinned the puck state.
        if self.shot_sampler is not None and not custom:
            position, velocity, self.shot_metadata = self.shot_sampler.sample(
                self.np_random, defense_y=self.defense_y,
                x_limits=(self.limits.x_min, self.limits.x_max),
                seconds=self.shot_seconds if self.continuous else self._opening_shot_seconds(),
                shot_type=options.get('shot_type'))
        else:
            if 'shot_type' in options:  # Shot types need the sampler.
                raise ValueError('shot_type requires shot_mixture and no explicit puck overrides')
            x = self.np_random.uniform(self.limits.x_min, self.limits.x_max)
            position = options.get('puck_position', (x, .65))
            velocity = options.get('puck_velocity', (0., -self.np_random.uniform(.35, .65)))
            self.shot_metadata = {'shot_type': 'custom' if custom else 'direct'}
        return np.asarray(position, dtype=float), np.asarray(velocity, dtype=float)

    def _opening_shot_seconds(self):
        """Time budget for the first shot of an episode."""
        return self.episode_seconds

    def _command(self, target):
        """Send an x target to the gantry planner; return whether it was accepted."""
        return self.motion.command(float(target[0]))

    def _advance(self):
        """Step the planner and physics by one timestep along the defense line."""
        x, _ = self.motion.advance(self.dt)
        return self.physics.step(mallet_target=(x, self.defense_y))

    def _center(self):
        """Return the table-center x target, clipped to the workspace."""
        return np.array([np.clip(self.physics.model.geom('table').pos[0],
                                 self.limits.x_min, self.limits.x_max)])

    def _action_target(self, action):
        """Scale an action in [-1, 1] to an x target in the workspace."""
        return self.limits.x_min+(action+1)*.5*(self.limits.x_max-self.limits.x_min)

    def _miss(self, s):
        """Whether the puck has passed behind the mallet."""
        return s['puck_y'] < s['mallet_y']-self.contact_radius

    def _reset_motion(self, mallet_x):
        """Place the gantry at rest at mallet_x."""
        self.motion.reset(mallet_x)

    def _spawn_puck(self, position, velocity):
        """Teleport the puck to a new position and velocity."""
        # Change only puck state. Never reset time, gantry velocity, or planner.
        for axis, pos, vel in zip(('x', 'y'), position, velocity):
            self.physics._set_joint(f'puck_{axis}', pos)
            self.physics._set_velocity(f'puck_{axis}', vel)
        mujoco.mj_forward(self.physics.model, self.physics.data)

    def reset(self, *, seed=None, options=None):
        """Start an episode with a new incoming shot and the mallet on the defense line."""
        super().reset(seed=seed)
        options = {} if options is None else options
        unknown = set(options)-{'puck_position', 'puck_velocity', 'mallet_x', 'shot_type'}
        if unknown:  # Catch misspelled options.
            raise ValueError(f'Unknown reset options: {unknown}')
        self._shot_type_override = options.get('shot_type')
        position, velocity = self._sample_shot(options)
        default_x = (self.np_random.uniform(self.limits.x_min, self.limits.x_max)
                     if self.randomize_mallet else (self.limits.x_min+self.limits.x_max)/2)
        mallet_x = float(options.get('mallet_x', default_x))
        # The shot must be finite and moving toward the robot.
        if (position.shape != (2,) or velocity.shape != (2,)
                or not np.isfinite(position).all() or not np.isfinite(velocity).all()
                or velocity[1] >= 0):
            raise ValueError('Shot must have finite 2D position/velocity and negative vy')
        radius = self.physics.model.geom_size[self.puck_geom, 0]
        # The puck must start on the table, ahead of the mallet.
        if not (radius < position[0] < .6564-radius and
                self.defense_y+self.contact_radius < position[1] < 1.358-radius):
            raise ValueError('Shot must start inside the table and ahead of the mallet')
        self._reset_motion(mallet_x)
        self.physics.reset(puck_position=tuple(position), puck_velocity=tuple(velocity),
                           mallet_position=(mallet_x, self.defense_y))
        self.mode = 'intercept'
        self.shot_counts = {'contact': 0, 'miss': 0, 'timeout': 0}
        self.shot_results = []
        warmup = self.np_random.uniform(*self.initial_recovery_seconds)
        # Start mid-recovery: park the puck and let the mallet head to center.
        if warmup > 0:
            self._spawn_puck((.3282, 1.), (0., 0.))
            self._command(self._center())
            for _ in range(int(warmup/self.dt)):  # Run the warmup motion.
                self._advance()
            self.physics.data.time = 0.
            self._spawn_puck(position, velocity)
        self.puck_history = PositionHistory()
        self.next_shot_at = self.shot_started = 0.
        self.outcome, self._finished = None, False
        return self._observation(), self._info()

    def step(self, action):
        """Command the mallet target, run frame_skip physics steps, and score the shot."""
        # Must reset after an episode ends; actions must be finite.
        if self._finished:
            raise RuntimeError('Call reset() before stepping a new episode')
        action = np.asarray(action, dtype=float)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError(f'Expected finite action with shape {self.action_space.shape}')
        target = self._action_target(np.clip(action, -1., 1.))
        accepted = self._command(self._center() if self.mode == 'recover' else target)
        terminated = truncated = False
        reward = 0.
        episode_limit = self._episode_limit()
        # Hold this target for frame_skip physics steps.
        for _ in range(self.frame_skip):
            # Launch at a decision boundary so the policy observes the new shot
            # before its action is used. Recovery can be interrupted mid-motion.
            s = self._advance()
            # While a shot is live, check for contact, miss or timeout.
            if self.mode == 'intercept':
                outcome = ('contact' if self._contact() else
                           'miss' if self._miss(s) else
                           'timeout' if s['time']-self.shot_started >= (
                               self.shot_seconds if self.continuous else
                               self.shot_metadata.get('episode_seconds', self.episode_seconds))-1e-10
                           else None)
                # Shot resolved: record it and pay the reward.
                if outcome is not None:
                    self.outcome = outcome
                    self.shot_counts[outcome] += 1
                    shot_result = {'shot_type': self.shot_metadata['shot_type'],
                                   'outcome': outcome}
                    self.shot_results.append(shot_result)
                    reward += {'contact': self.contact_reward, 'miss': self.miss_reward, 'timeout': 0.}[outcome]
                    if outcome == 'contact':  # Optional shaping bonus.
                        reward += self._contact_bonus(shot_result)
                    # Continuous play recovers to center for the next shot; otherwise end.
                    if self.continuous:
                        self.mode = 'recover'
                        self.next_shot_at = s['time']+self.np_random.uniform(*self.recovery_delay)
                        accepted = self._command(self._center()) and accepted
                    else:
                        terminated, truncated = outcome != 'timeout', outcome == 'timeout'
            # Episode time limit truncates.
            if s['time'] >= episode_limit-1e-10:
                truncated = not terminated
            if terminated or truncated:  # Stop mid-decision when the episode ends.
                break
        # After the recovery delay, launch the next shot.
        if (self.continuous and not truncated and self.mode == 'recover'
                and self.physics.data.time >= self.next_shot_at):
            options = {'shot_type': self._shot_type_override} if self._shot_type_override else {}
            position, velocity = self._sample_shot(options)
            self._spawn_puck(position, velocity)
            self.puck_history = PositionHistory()
            self.mode, self.outcome = 'intercept', None
            self.shot_started = float(self.physics.data.time)
        self._finished = terminated or truncated
        if self.render_mode == 'human':  # Update the live viewer.
            self.render()
        return self._observation(), reward, terminated, truncated, self._info(accepted)

    def _episode_limit(self):
        """Episode length in simulated seconds."""
        return self.episode_seconds

    def render(self):
        """Open or refresh the MuJoCo passive viewer in human mode."""
        if self.render_mode == 'human':  # Only human mode draws.
            import mujoco.viewer
            if self._viewer is None:  # Open the viewer on first use.
                from decision_making.visualization.theme import style_passive_viewer
                self._viewer = mujoco.viewer.launch_passive(self.physics.model, self.physics.data)
                style_passive_viewer(self._viewer, self.physics.model)
            self._viewer.sync()

    def close(self):
        """Close the viewer, physics and shot sampler."""
        if self._viewer is not None:  # Viewer was opened.
            self._viewer.close()
            self._viewer = None
        self.physics.close()
        if self.shot_sampler is not None:  # Sampler exists only with a shot mixture.
            self.shot_sampler.close()


def analytical_action(observation, env, *, wall_restitution=None):
    """Optional straight-wall rebound baseline; ignores corners and drag.

    None preserves the original no-bounce predictor. A value in [0, 1] is
    an assumed normal velocity ratio, not a fitted MuJoCo contact parameter.
    """
    o = observation
    half = (env.limits.x_max-env.limits.x_min)/2
    # Puck not approaching: hold the current mallet x.
    if o[3] >= -1e-8:
        return np.array([o[4]], dtype=np.float32).clip(-1, 1)
    time_to_line = -o[1]*1.358/(o[3]*env.limits.max_speed)
    crossing_normalized = o[0]+o[2]*env.limits.max_speed*time_to_line/half
    # Optionally fold the path off the side walls.
    if wall_restitution is not None:
        if not np.isfinite(wall_restitution) or not 0 <= wall_restitution <= 1:  # Validate ratio.
            raise ValueError('wall_restitution must be in [0, 1]')
        mid = (env.limits.x_min+env.limits.x_max)/2
        x, vx = o[0]*half+mid, o[2]*env.limits.max_speed
        radius = float(env.physics.model.geom('puck_geom').size[0])
        width = float(2*env.physics.model.geom('table').size[0])
        remaining = max(0., time_to_line)
        # Bounce wall to wall until the time to the line runs out (max 100 bounces).
        for _ in range(100):
            if abs(vx) < 1e-10:  # No sideways motion left.
                break
            wall = width-radius if vx > 0 else radius
            travel = max(0., (wall-x)/vx)
            if travel >= remaining:  # Reaches the line before the next wall.
                x += vx*remaining
                break
            x, remaining, vx = wall, remaining-travel, -vx*wall_restitution
        crossing_normalized = (x-mid)/half
    return np.array([np.clip(crossing_normalized, -1., 1.)], dtype=np.float32)


# Explicit name for the first stage; preserve existing imports.
Interception1DEnv = InterceptionEnv

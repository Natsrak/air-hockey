# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Two-mallet match with simultaneous world-frame position-target actions.

Joint action order: robot x,y, opponent x,y. Scalar reward is robot-perspective;
info['rewards'] supplies both zero-sum rewards for an external self-play loop.
This is a Gymnasium joint-control interface, not a PettingZoo environment.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from decision_making.physics.air_hockey_physics import AirHockeyPhysics
from decision_making.physics.gantry_motion import CubicGantry2D, MotionLimits
from decision_making.hardware.observations import encode_observation, PositionHistory, encode_goal_features


class AirHockeyEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, max_episode_steps=2000, *, serve_offset=.207645,
                 serve_x=None, mallet_clearance=.01, frame_skip=10,
                 limits=MotionLimits(), workspace=None, opponent_mode='scripted'):
        super().__init__()
        if not isinstance(max_episode_steps, int) or max_episode_steps < 1:
            raise ValueError('max_episode_steps must be a positive integer')
        if not isinstance(frame_skip, int) or frame_skip < 1:
            raise ValueError('frame_skip must be a positive integer')
        from dataclasses import replace
        from .hardware_scenarios import operating_bounds
        fixed_bounds = operating_bounds(workspace) if workspace is not None else None
        if fixed_bounds is not None:
            limits = replace(limits, x_min=float(fixed_bounds[0, 0]), x_max=float(fixed_bounds[0, 1]))
        self.limits = limits
        self.physics = AirHockeyPhysics(two_mallets=True, opponent_mode=opponent_mode)
        model = self.physics.model
        table = model.geom('table')
        self.width, self.length = map(float, 2*table.size[:2])
        self.center_x = float(table.pos[0])
        self.serve_x = self.center_x if serve_x is None else float(serve_x)
        self.serve_offset = float(serve_offset)
        self.bounds = np.array([model.actuator(f'mallet_{a}_target').ctrlrange
                                for a in ('x', 'y')])
        if not self.bounds[0, 0] <= limits.x_min < limits.x_max <= self.bounds[0, 1]:
            raise ValueError('Requested workspace is outside the XML workspace')
        self.bounds[0] = [limits.x_min, limits.x_max]
        if fixed_bounds is not None:
            if np.any(fixed_bounds < self.bounds[:, :1]) or np.any(fixed_bounds > self.bounds[:, 1:]):
                raise ValueError('Operating workspace must fit simulation')
            self.bounds = fixed_bounds
            self.serve_x = float(np.clip(self.serve_x, *self.bounds[0]))
        self.motion = CubicGantry2D(self.bounds, limits.max_speed, limits.max_acceleration,
                                    limits.max_acceleration_x, limits.max_acceleration_y)
        self.dt = float(model.opt.timestep)
        self.opponent_bounds = self.physics.opponent_bounds
        puck_radius = float(model.geom('puck_geom').size[0])
        separation = puck_radius + float(model.geom('mallet_geom').size[0]) + mallet_clearance
        if fixed_bounds is not None:
            self.serve_offset = float(np.clip(self.serve_offset-separation, *self.bounds[1])) + separation
        self.park = (self.serve_x, self.serve_offset-separation)
        if (not np.isfinite([self.serve_x, serve_offset, mallet_clearance]).all()
                or mallet_clearance <= 0
                or not puck_radius < self.serve_offset < self.length/2
                or not np.all(np.array(self.park) >= self.bounds[:, 0])
                or not np.all(np.array(self.park) <= self.bounds[:, 1])):
            raise ValueError('Serve and non-overlapping mallet park must fit the robot workspace')
        self.opponent_park = (self.serve_x, self.length-self.park[1])
        if (not np.all(np.array(self.opponent_park) >= self.opponent_bounds[:, 0])
                or not np.all(np.array(self.opponent_park) <= self.opponent_bounds[:, 1])):
            raise ValueError('Mirrored park must fit opponent workspace')
        self.serve_positions = {
            'robot': (self.serve_x, self.serve_offset),
            'opponent': (self.serve_x, self.length-self.serve_offset),
        }
        self.max_episode_steps = max_episode_steps
        self.frame_skip = frame_skip
        self.action_space = spaces.Box(-1., 1., (4,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (12,), dtype=np.float32)
        self.puck_history = PositionHistory()
        self.score = {'robot': 0, 'opponent': 0}
        self.goal_scored = self.goal_conceded = False
        self.server = 'robot'
        self.steps = 0
        self._finished = True

    def _observation(self):
        s = self.physics.get_state()
        puck = self.puck_history.observe(s['time'], (s['puck_x'], s['puck_y']))
        x, vx = self.motion.axis(0).state()
        y, vy = self.motion.axis(1).state()
        return np.concatenate((encode_observation(puck, (x, y, vx, vy)),
                               encode_goal_features(self.goal_scored, self.goal_conceded,
                                                    self.score['robot'], self.score['opponent'])))

    def _serve(self, player):
        self.puck_history = PositionHistory()
        self.motion.reset(self.park)
        self.server = player
        self.physics.reset(puck_position=self.serve_positions[player],
                           puck_velocity=(0., 0.), mallet_position=self.park,
                           opponent_position=self.opponent_park)

    def reset(self, *, seed=None, options=None):
        """Start a new match. options: server, puck_position, puck_velocity.

        Explicit puck overrides support controlled drills/debugging. An ordinary
        reset clears scores; goals automatically serve without clearing scores.
        """
        super().reset(seed=seed)
        options = {} if options is None else options
        if set(options)-{'server', 'puck_position', 'puck_velocity'}:
            raise ValueError('Unknown reset option')
        server = options.get('server', 'robot')
        if server not in self.serve_positions:
            raise ValueError('server must be robot or opponent')
        position = np.asarray(options.get('puck_position', self.serve_positions[server]), dtype=float)
        velocity = np.asarray(options.get('puck_velocity', (0., 0.)), dtype=float)
        if (position.shape != (2,) or velocity.shape != (2,)
                or not np.isfinite(position).all() or not np.isfinite(velocity).all()):
            raise ValueError('Puck position and velocity must be finite pairs')
        self.physics.reset(puck_position=tuple(position), puck_velocity=tuple(velocity),
                           mallet_position=self.park,
                           opponent_position=self.opponent_park)
        self.motion.reset(self.park)
        self.puck_history = PositionHistory()
        self.score = {'robot': 0, 'opponent': 0}
        self.goal_scored = self.goal_conceded = False
        self.server, self.steps, self._finished = server, 0, False
        return self._observation(), self._info()

    def _info(self, goal=None, scorer=None, goal_state=None):
        return {'goal': goal, 'scorer': scorer, 'server': self.server,
                'score': dict(self.score), 'goal_state': goal_state,
                'opponent_present': True}

    def step(self, action):
        if self._finished:
            raise RuntimeError('Call reset before stepping a new match')
        action = np.asarray(action, dtype=float)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise ValueError('Expected [robot_x, robot_y, opponent_x, opponent_y]')
        self.goal_scored = self.goal_conceded = False
        bounds = np.concatenate((self.bounds, self.opponent_bounds))
        target = bounds[:, 0]+(np.clip(action, -1, 1)+1)*.5*np.diff(bounds, axis=1)[:, 0]
        accepted = self.motion.command(target[:2])
        before_y = self.physics.get_state()['puck_y']
        goal = scorer = goal_state = None
        for _ in range(self.frame_skip):
            reference, _ = self.motion.advance(self.dt)
            state = self.physics.step(mallet_target=tuple(reference),
                                      opponent_target=tuple(target[2:]))
            goal = self.physics.check_goal()
            if goal is not None:
                goal_state = dict(state)
                break
        # Shape reward only with physical puck travel, never the serve teleport.
        reward = 2.*(state['puck_y']-before_y)
        if goal is not None:
            scorer = 'opponent' if goal == 'robot' else 'robot'
            self.goal_scored = scorer == 'robot'
            self.goal_conceded = scorer == 'opponent'
            self.score[scorer] += 1
            reward += 10. if scorer == 'robot' else -10.
            self._serve(goal)  # The player whose goal was crossed receives puck.
        self.steps += 1
        truncated = self.steps >= self.max_episode_steps
        self._finished = truncated
        info = self._info(goal, scorer, goal_state)
        info['command_accepted'] = accepted
        info['rewards'] = {'robot': float(reward), 'opponent': -float(reward)}
        return self._observation(), float(reward), False, truncated, info

    def close(self):
        self.physics.close()


TwoMalletAirHockeyEnv = AirHockeyEnv

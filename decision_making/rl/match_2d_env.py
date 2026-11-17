"""Single-agent timed matches against a deterministic scripted opponent."""
import math
import numpy as np
from gymnasium import spaces
from .air_hockey_env import AirHockeyEnv
from decision_making.physics.gantry_motion import CubicGantry2D, MotionLimits


class Match2DEnv(AirHockeyEnv):
    def __init__(self, *, episode_seconds=30., frame_skip=10,
                 limits=MotionLimits(), opponent_speed=1.5,
                 opponent_acceleration=7., render_mode=None, workspace=None, vary_serves=False, action_mode="xy", arrival_time_range_s=None,
                 observation_schema="goal_v1", opponent_sensor=None,
                 rejection_penalty_per_second=0.):
        if (type(rejection_penalty_per_second) not in (int, float)
                or not np.isfinite(rejection_penalty_per_second) or rejection_penalty_per_second < 0):
            raise ValueError('rejection_penalty_per_second must be finite and nonnegative')
        self.rejection_penalty_per_second = float(rejection_penalty_per_second)
        if not all(np.isfinite(v) and v > 0 for v in
                   (episode_seconds, opponent_speed, opponent_acceleration)):
            raise ValueError('Duration and opponent motion limits must be positive and finite')
        if render_mode is not None:
            raise ValueError('Use the policy viewer for rendering')
        if type(vary_serves) is not bool:
            raise ValueError('vary_serves must be a boolean')
        from .opponent_observations import validate_schema, sensor_config
        validate_schema(dict(environment="match_2d", observation_schema=observation_schema,
                             environment_kwargs={} if opponent_sensor is None else dict(opponent_sensor=opponent_sensor)))
        self.observation_schema = observation_schema
        self.sensor_settings = sensor_config(opponent_sensor)
        self.opponent_sensor = None
        self.sensor_rng = None
        self.full_opponent_speed = float(opponent_speed)
        self.full_opponent_acceleration = float(opponent_acceleration)
        self.pending_difficulty = (0, 1., 1.)
        self.curriculum_phase = 0
        self.active_opponent_speed = float(opponent_speed)
        self.active_opponent_acceleration = float(opponent_acceleration)
        self.vary_serves = vary_serves
        self.initial_server = None
        self.initial_serve_position = None
        super().__init__(frame_skip=frame_skip, limits=limits, workspace=workspace)
        if observation_schema == "opponent_position_v1":
            self.observation_space = spaces.Box(-np.inf, np.inf, (16,), dtype=np.float32)
        radius = float(self.physics.model.geom('puck_geom').size[0])
        self.serve_x_bounds = (max(self.bounds[0, 0], self.opponent_bounds[0, 0], radius),
                               min(self.bounds[0, 1], self.opponent_bounds[0, 1], self.width-radius))
        if self.serve_x_bounds[0] >= self.serve_x_bounds[1]:
            raise ValueError('No shared legal serve interval')
        self.episode_seconds = float(episode_seconds)
        self.max_episode_steps = math.ceil(episode_seconds / (self.dt * frame_skip))
        self.opponent_motion = CubicGantry2D(self.opponent_bounds, opponent_speed,
                                            opponent_acceleration, opponent_acceleration,
                                            opponent_acceleration)
        self.action_mode = action_mode
        from decision_making.hardware.actions import validate_arrival_time_range
        self.arrival_time_range_s = validate_arrival_time_range(
            [.02, 1.] if arrival_time_range_s is None else arrival_time_range_s)
        if action_mode in ("xy_velocity", "xy_velocity_time"):
            from decision_making.physics.gantry_motion import VelocityGantry2D, TimedVelocityGantry2D
            motion_class = TimedVelocityGantry2D if action_mode == "xy_velocity_time" else VelocityGantry2D
            self.motion = motion_class(self.bounds, limits.max_speed, limits.max_acceleration, limits.max_acceleration_x, limits.max_acceleration_y)
        self.action_space = spaces.Box(-1., 1., (5 if action_mode == "xy_velocity_time" else 4 if action_mode == "xy_velocity" else 2,), dtype=np.float32)
        self.command_count = self.rejected_commands = 0
        self.elapsed = 0.
        self.controller_mode = 'defend'
        self.command_count = self.rejected_commands = 0

    def set_opponent_difficulty(self, phase, speed_multiplier, acceleration_multiplier):
        self.pending_difficulty = (phase, speed_multiplier, acceleration_multiplier)

    def _observation(self):
        obs = super()._observation()
        if self.observation_schema == "opponent_position_v1":
            state = self.physics.get_state()
            obs = np.concatenate((obs, self.opponent_sensor.observe(
                self.elapsed, (state["opponent_x"], state["opponent_y"]))))
        return obs

    def _set_serve_x(self, x):
        self.park = (float(x), self.park[1])
        self.opponent_park = (float(x), self.opponent_park[1])
        self.serve_positions = {player: (float(x), position[1])
                               for player, position in self.serve_positions.items()}

    def _serve(self, player):
        if self.vary_serves:
            self._set_serve_x(self.np_random.uniform(*self.serve_x_bounds))
        super()._serve(player)
        if self.opponent_sensor is not None:
            self.opponent_sensor.reset_history()
        self.opponent_motion.reset(self.opponent_park)
        self.controller_mode = 'defend'

    def reset(self, *, seed=None, options=None):
        # Seed once before choosing the server; the base reset initializes physics.
        import gymnasium as gym
        gym.Env.reset(self, seed=seed)
        phase, speed, acceleration = self.pending_difficulty
        self.curriculum_phase = phase
        self.active_opponent_speed = self.full_opponent_speed * speed
        self.active_opponent_acceleration = self.full_opponent_acceleration * acceleration
        self.opponent_motion = CubicGantry2D(self.opponent_bounds, self.active_opponent_speed,
            self.active_opponent_acceleration, self.active_opponent_acceleration, self.active_opponent_acceleration)
        if self.observation_schema == "opponent_position_v1":
            from .opponent_observations import OpponentSensor
            if seed is not None or self.sensor_rng is None:
                self.sensor_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(9321,)))
            self.opponent_sensor = OpponentSensor(self.sensor_settings, self.sensor_rng)
        options = dict(options or {})
        options.setdefault('server', self.np_random.choice(['robot', 'opponent']))
        if self.vary_serves:
            self._set_serve_x(self.np_random.uniform(*self.serve_x_bounds))
        self.initial_server = options['server']
        self.initial_serve_position = list(options.get('puck_position', self.serve_positions[self.initial_server]))
        self.command_count = self.rejected_commands = 0
        self.rejection_reasons = {}
        self.path_length_m = self.stationary_seconds = 0.
        self.contact_count = 0
        self._robot_contact = False
        self.goal_reward_total = self.rejection_penalty_total = 0.
        self.elapsed = 0.
        self.controller_mode = 'defend'
        obs, _ = super().reset(seed=seed, options=options)
        self.opponent_motion.reset(self.opponent_park)
        return obs, self._info()

    def _opponent_target(self, s):
        puck = np.array([s['puck_x'], s['puck_y']])
        mallet = np.array([s['opponent_x'], s['opponent_y']])
        radius = float(self.physics.model.geom('puck_geom').size[0])
        gap = radius + float(self.physics.model.geom('mallet_geom').size[0]) + .01
        target = np.array(self.opponent_park)
        if puck[1] < self.length / 2:
            self.controller_mode = 'recover'
        elif s['puck_vy'] > .1:
            self.controller_mode = 'defend'
            t = max(0., (target[1] - puck[1]) / s['puck_vy'])
            low, high = radius, self.width - radius
            span = high - low
            z = (puck[0] + s['puck_vx'] * t - low) % (2 * span)
            target[0] = low + (z if z <= span else 2 * span - z)
        else:
            direction = np.array([self.center_x, 0.]) - puck
            direction /= max(np.linalg.norm(direction), 1e-9)
            behind = puck - direction * gap
            if self.controller_mode == 'strike' or np.linalg.norm(mallet - behind) < .025:
                self.controller_mode = 'strike'
                target = puck + direction * .12
            else:
                self.controller_mode = 'approach'
                target = behind
        return np.clip(target, self.opponent_bounds[:, 0], self.opponent_bounds[:, 1])

    def _info(self, goal=None, scorer=None, goal_state=None):
        info = super()._info(goal, scorer, goal_state)
        difference = self.score['robot'] - self.score['opponent']
        info.update(curriculum_phase=self.curriculum_phase,
                    opponent_speed=self.active_opponent_speed, opponent_acceleration=self.active_opponent_acceleration,
                    state=self.physics.get_state(), elapsed_seconds=self.elapsed,
                    initial_server=self.initial_server, initial_serve_position=self.initial_serve_position,
                    controller_mode=self.controller_mode, goals_scored=self.score['robot'],
                    goals_conceded=self.score['opponent'], is_success=difference > 0,
                    outcome=('win' if difference > 0 else 'loss' if difference < 0 else 'draw')
                    if self._finished else None)
        if self.action_mode in ('xy_velocity', 'xy_velocity_time'):
            info.update(command_count=self.command_count, rejected_commands=self.rejected_commands)
        info.update(rejection_reasons=dict(self.rejection_reasons), path_length_m=self.path_length_m,
                    stationary_seconds=self.stationary_seconds, contact_count=self.contact_count,
                    contacted=self.contact_count > 0, goal_reward_total=self.goal_reward_total,
                    rejection_penalty_total=self.rejection_penalty_total)
        return info

    def step(self, action):
        if self._finished:
            raise RuntimeError('Call reset before stepping a new match')
        action = np.asarray(action, dtype=float)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError('Expected finite robot XY action')
        if self.action_mode in ("xy_velocity", "xy_velocity_time"):
            from decision_making.hardware.actions import decode_action
            if self.action_mode == "xy_velocity_time":
                from decision_making.hardware.actions import decode_timed_action
                target = decode_timed_action(action, self.bounds, self.limits.max_speed, self.arrival_time_range_s)
            else:
                target = decode_action(action, self.bounds, self.limits.max_speed)
        else:
            target = self.bounds[:, 0] + (np.clip(action, -1, 1) + 1) * .5 * np.diff(self.bounds)[:, 0]
        accepted = self.motion.command(target)
        from .motion_diagnostics import command_reason
        reason = command_reason(self.motion, target, accepted)
        if not accepted:
            self.rejection_reasons[reason] = self.rejection_reasons.get(reason, 0) + 1
        started = self.elapsed
        self.command_count += 1
        self.rejected_commands += int(not accepted)
        self.opponent_motion.command(self._opponent_target(self.physics.get_state()))
        self.goal_scored = self.goal_conceded = False
        goal = scorer = goal_state = None
        reward = 0.
        for _ in range(self.frame_skip):
            before = self.physics.get_state()
            robot, _ = self.motion.advance(self.dt)
            opponent, _ = self.opponent_motion.advance(self.dt)
            state = self.physics.step(mallet_target=tuple(robot), opponent_target=tuple(opponent))
            distance = float(np.hypot(state['mallet_x']-before['mallet_x'], state['mallet_y']-before['mallet_y']))
            self.path_length_m += distance
            self.stationary_seconds += self.dt * int(distance / self.dt < .005)
            pair = {self.physics.model.geom('puck_geom').id, self.physics.model.geom('mallet_geom').id}
            contact = any({c.geom1, c.geom2} == pair and c.dist <= 0 for c in self.physics.data.contact)
            self.contact_count += int(contact and not self._robot_contact)
            self._robot_contact = contact
            self.elapsed += self.dt
            goal = self.physics.check_goal()
            if goal is not None:
                goal_state = dict(state)
                scorer = 'opponent' if goal == 'robot' else 'robot'
                self.score[scorer] += 1
                self.goal_scored = scorer == 'robot'
                self.goal_conceded = not self.goal_scored
                reward = 1. if self.goal_scored else -1.
                self._serve(goal)
                self._robot_contact = False
                break
            if self.elapsed >= self.episode_seconds - 1e-10:
                break
        self.steps += 1
        goal_reward = reward
        penalty = -self.rejection_penalty_per_second * (self.elapsed-started) if not accepted else 0.
        reward += penalty
        self.goal_reward_total += goal_reward
        self.rejection_penalty_total += penalty
        self._finished = self.elapsed >= self.episode_seconds - 1e-10
        info = self._info(goal, scorer, goal_state)
        info['command_accepted'] = accepted
        info.update(command_reason=reason, goal_reward=goal_reward, rejection_penalty=penalty)
        return self._observation(), reward, False, self._finished, info

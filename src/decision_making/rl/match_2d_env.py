# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Single-agent timed matches against a deterministic scripted opponent."""
import math
import numpy as np
from gymnasium import spaces
from .air_hockey_env import AirHockeyEnv
from decision_making.physics.gantry_motion import CubicGantry2D, MotionLimits

INCOMING_REWARD_COMPONENTS = ('approach_reward', 'slow_approach_penalty',
                              'behind_penalty', 'collision_reward', 'puck_still_penalty')
INCOMING_SHOT_TYPES = ('direct', 'left_bank', 'right_bank', 'multi_bank', 'corner')
INCOMING_SHOT_GROUPS = (*INCOMING_SHOT_TYPES, 'under_1_mps', '1_to_3_mps', '3_mps_and_up')
INCOMING_SHOT_METRICS = ('shots', 'contact_rate', 'scored_rate', 'conceded_rate', 'mean_launch_speed')
INCOMING_REWARD_TOTALS = tuple(f'{key}_total' for key in INCOMING_REWARD_COMPONENTS) + ('parking_penalty_total',)
PARKING_REWARD_PROFILE = 'incoming_parking_v1'
INCOMING_REWARD_PROFILES = ('incoming_v1', 'incoming_no_approach_v1', PARKING_REWARD_PROFILE)


def incoming_shot_metrics(shots):
    """Contact, goal and speed stats per incoming shot type and speed band."""
    groups = {}
    # File each shot under its type and its launch-speed band.
    for shot in shots:
        speed = shot['launch_speed']
        band = 'under_1_mps' if speed < 1 else '1_to_3_mps' if speed < 3 else '3_mps_and_up'
        for group in (shot['shot_type'], band):  # Both groupings.
            groups.setdefault(group, []).append(shot)
    metrics = {}
    # Rates per group.
    for group, rows in groups.items():
        count = len(rows)
        metrics.update({
            f'incoming_{group}_shots': count,
            f'incoming_{group}_contact_rate': sum(r['contacted'] for r in rows) / count,
            f'incoming_{group}_scored_rate': sum(r['outcome'] == 'goal_scored' for r in rows) / count,
            f'incoming_{group}_conceded_rate': sum(r['outcome'] == 'goal_conceded' for r in rows) / count,
            f'incoming_{group}_mean_launch_speed': sum(r['launch_speed'] for r in rows) / count,
        })
    return metrics


def incoming_reward(before, after, contacts, midfield, diagonal, max_speed, *, approach_bonus=True):
    """Per-tick shaping terms for defending an incoming shot."""
    # Vector from the mallet to the puck.
    def separation(state):
        return np.array([state['puck_x'] - state['mallet_x'],
                         state['puck_y'] - state['mallet_y']])

    relative = separation(after)
    distance = np.linalg.norm(relative)
    approach = after['puck_y'] < midfield and distance < np.linalg.norm(separation(before))
    proximity = slow = 0.
    # Closing on a puck in our half: reward nearness, penalize a slow approach.
    if approach:
        if approach_bonus:  # Some profiles drop the proximity bonus.
            proximity = .05 * (1 - np.clip(distance / diagonal, 0, 1))
        velocity = np.array([after['mallet_vx'], after['mallet_vy']])
        toward = np.dot(velocity, relative) / distance if distance else 0.
        slow = -.1 * (1 - np.clip(toward / max_speed, 0, 1))
    puck_speed = math.hypot(after['puck_vx'], after['puck_vy'])
    return dict(approach_reward=float(proximity), slow_approach_penalty=float(slow),
                behind_penalty=-.1 if relative[1] < 0 else 0.,
                collision_reward=.1 * contacts,
                puck_still_penalty=-.025 if puck_speed < .005 else 0.)


class Match2DEnv(AirHockeyEnv):
    def __init__(self, *, episode_seconds=30., frame_skip=10,
                 limits=MotionLimits(), opponent_speed=1.5,
                 opponent_acceleration=7., render_mode=None, workspace=None, vary_serves=False, action_mode="xy", arrival_time_range_s=None,
                 observation_schema="goal_v1", opponent_sensor=None,
                 rejection_penalty_per_second=0., shaping=None, command_interval_ms=0, serve_curriculum=False, late_practice_probability=0.,
                 drill_schedule=None, practice_placement=None, defense_y=None,
                 opponent_mode='scripted', opponent_position=None, incoming_shots=None,
                 reward_profile=None, recorded_episodes=None):
        """Validate match options and set up the opponent, serves, drills and action mode."""
        from .rejection import validate_rate
        self.rejection_penalty_per_second = validate_rate(rejection_penalty_per_second)
        # Validate timing, rendering and serve options.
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
        # Validate opponent mode, placement and reward profile.
        if opponent_mode not in ('scripted', 'stationary', 'none'):
            raise ValueError('Unknown opponent mode')
        if opponent_mode != 'stationary' and opponent_position is not None:
            raise ValueError('Opponent placement requires stationary mode')
        if reward_profile is not None and reward_profile not in INCOMING_REWARD_PROFILES:
            raise ValueError('Unknown match reward profile')
        self.opponent_mode = opponent_mode
        self.reward_profile = reward_profile
        self.fixed_opponent_position = opponent_position
        self.shot_sampler = None
        self.recorded_shots = {}
        self.recorded_shot_id = None
        # Recorded-shot replay is a bare 3 s defense drill.
        if recorded_episodes is not None:
            if (opponent_mode != 'none' or incoming_shots is not None or shaping or serve_curriculum
                    or vary_serves or reward_profile is not None or episode_seconds != 3.):
                raise ValueError('Recorded shots require a 3-second match with no opponent or other drills')
            from .recorded_shots import read_episodes
            self.recorded_shots = read_episodes(recorded_episodes)
        super().__init__(frame_skip=frame_skip, limits=limits, workspace=workspace,
                         opponent_mode=opponent_mode)
        # Optionally move the park point to a custom defense line.
        if defense_y is not None:
            if not self.bounds[1, 0] <= defense_y <= self.bounds[1, 1]:  # Must be reachable.
                raise ValueError('Defense line must fit the robot workspace')
            self.park = (self.park[0], float(defense_y))
        self.defense_y = self.park[1]
        # Parking profile normalizes by the farthest reachable distance.
        if self.reward_profile == PARKING_REWARD_PROFILE:
            self.parking_point = (self.center_x, self.defense_y)
            self.parking_max_distance = math.hypot(
                *np.max(np.abs(self.bounds - np.asarray(self.parking_point)[:, None]), axis=1))
        self.table_diagonal = math.hypot(self.width, self.length)
        if observation_schema == "opponent_position_v1":  # Extra opponent features.
            self.observation_space = spaces.Box(-np.inf, np.inf, (16,), dtype=np.float32)
        radius = float(self.physics.model.geom('puck_geom').size[0])
        self.opponent_clearance = radius + float(self.physics.model.geom('opponent_geom').size[0])
        if opponent_position is not None:  # Validate the fixed opponent spot.
            self.fixed_opponent_position = self._stationary_position(opponent_position)
        # Incoming-shot drill: sampled shots replace serves.
        if incoming_shots is not None:
            from .shot_sampler import ShotSampler
            self.shot_sampler = ShotSampler(mixture=incoming_shots['mixture'],
                speed_range=incoming_shots['speed_range'], launch_y_range=incoming_shots['launch_y_range'])
            self.shot_horizon = incoming_shots['trace_seconds']
            lo, hi = self.shot_sampler.launch_y_range
            if not self.defense_y + .07 < lo <= hi < self.length - radius:  # Launch ahead of the defense line.
                raise ValueError('Incoming launch range must fit ahead of the defensive line')
        self.serve_x_bounds = (max(self.bounds[0, 0], self.opponent_bounds[0, 0], radius),
                               min(self.bounds[0, 1], self.opponent_bounds[0, 1], self.width-radius))
        # Both mallets must be able to reach some serve x.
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
        # Velocity action modes need a planner that accepts goal velocities.
        if action_mode in ("xy_velocity", "xy_velocity_time"):
            from decision_making.physics.gantry_motion import VelocityGantry2D, TimedVelocityGantry2D
            motion_class = TimedVelocityGantry2D if action_mode == "xy_velocity_time" else VelocityGantry2D
            self.motion = motion_class(self.bounds, limits.max_speed, limits.max_acceleration, limits.max_acceleration_x, limits.max_acceleration_y)
        radius = float(self.physics.model.geom('puck_geom').size[0])
        # Check every recorded puck is on the table and mallet state is plannable.
        for key, state in self.recorded_shots.items():
            x, y = state['puck_position']
            if not (radius <= x <= self.width-radius and radius <= y <= self.length-radius):
                raise ValueError(f'Recorded puck is outside the playing surface in {key}')
            try:
                self.motion.reset_moving(state['mallet_position'], state['mallet_velocity'])
            except ValueError as error:
                raise ValueError(f'Invalid recorded mallet state in {key}: {error}') from error
        if self.recorded_shots:  # Undo the trial resets above.
            self.motion.reset(self.park)
        self.action_space = spaces.Box(-1., 1., (5 if action_mode == "xy_velocity_time" else 4 if action_mode == "xy_velocity" else 2,), dtype=np.float32)
        self.command_count = self.rejected_commands = 0
        # Command throttling only applies to timed velocity actions.
        if command_interval_ms not in (0, 20, 40, 80) or (command_interval_ms != 0 and action_mode != 'xy_velocity_time'):
            raise ValueError('Unsupported command interval for action mode')
        self.command_interval_ms = command_interval_ms
        self.release_time = 0.
        self.live_seconds = self.episode_seconds
        self.late_practice_probability = late_practice_probability
        self.serve_curriculum = serve_curriculum
        self.drill_schedule = drill_schedule
        self.practice_placement = practice_placement
        self.practice_rngs = None
        self.practice_geometry = None
        # Practice placements need room for the widest gap and bearing.
        if practice_placement is not None:
            puck_radius = float(self.physics.model.geom('puck_geom').size[0])
            self.practice_radii = puck_radius + float(self.physics.model.geom('mallet_geom').size[0])
            reach = self.practice_radii + max(practice_placement['max_gaps_m'])
            margin = reach * math.sin(math.radians(practice_placement['bearing_deg']))
            low, high = self.serve_x_bounds
            self.practice_x_bounds = (low + margin, high - margin)
            if (low + margin >= high - margin or self.park[1] + reach > self.bounds[1, 1]
                    or self.park[1] > self.bounds[1, 1]):
                raise ValueError('Practice placement envelope does not fit the workspace')
        self.training_step = None
        self.mode_counts = {mode: dict(attempts=0, transitions=0) for mode in ('practice','live')}
        self.practice = False
        self.events = None
        self.shaping = shaping
        self.shaping_step = None
        if shaping:  # Shaping needs per-tick rally events.
            from .match_events import MatchEvents
            self.events = MatchEvents(self)
        self.elapsed = 0.
        self.controller_mode = 'defend'
        self.command_count = self.rejected_commands = 0

    def _stationary_position(self, position):
        """Validate a fixed opponent position against the opponent workspace."""
        xy = np.asarray(position, dtype=float)
        # Must be finite and inside the opponent's workspace.
        if (xy.shape != (2,) or not np.isfinite(xy).all()
                or np.any(xy < self.opponent_bounds[:, 0])
                or np.any(xy > self.opponent_bounds[:, 1])):
            raise ValueError('Stationary opponent position must fit the opponent workspace')
        return tuple(map(float, xy))

    def _incoming_shot(self, shot_type=None):
        """Sample an incoming shot and start its result record."""
        sampler = self.shot_sampler
        speed = self.np_random.uniform(*sampler.speed_range)
        accept_position = None
        # Keep launches clear of a parked opponent.
        if self.opponent_mode == 'stationary':
            accept_position = lambda xy: math.dist(xy, self.opponent_park) > self.opponent_clearance
        position, velocity, shot = sampler.sample(
            self.np_random, defense_y=self.defense_y, x_limits=self.bounds[0],
            seconds=self.shot_horizon, shot_type=shot_type, speed=speed,
            accept_position=accept_position)
        self.current_shot = dict(shot, launch_speed=float(speed), contacted=False)
        return dict(puck_position=position, puck_velocity=velocity)

    def _finish_shot(self, outcome):
        """Record the current incoming shot's outcome."""
        self.shot_results.append(dict(self.current_shot, outcome=outcome,
                                      is_success=self.current_shot['contacted']))

    def close(self):
        """Close the shot sampler and the base env."""
        if self.shot_sampler is not None:  # Only the incoming drill has one.
            self.shot_sampler.close()
        super().close()

    def set_opponent_difficulty(self, phase, speed_multiplier, acceleration_multiplier):
        """Queue opponent speed and acceleration multipliers for the next reset."""
        self.pending_difficulty = (phase, speed_multiplier, acceleration_multiplier)

    def _observation(self):
        """Base observation, plus noisy opponent features when the schema asks."""
        obs = super()._observation()
        if self.observation_schema == "opponent_position_v1":  # Append opponent features.
            state = self.physics.get_state()
            obs = np.concatenate((obs, self.opponent_sensor.observe(
                self.elapsed, (state["opponent_x"], state["opponent_y"]))))
        return obs

    def _set_serve_x(self, x):
        """Move park and serve positions to a new x."""
        self.park = (float(x), self.park[1])
        if self.opponent_mode != 'stationary':  # A stationary opponent keeps its spot.
            self.opponent_park = (float(x), self.opponent_park[1])
        self.serve_positions = {player: (float(x), position[1])
                               for player, position in self.serve_positions.items()}

    def _serve(self, player):
        """Serve a new point (or launch an incoming shot) and reset both mallets."""
        self.release_time = 0.
        if self.vary_serves:  # Random shared serve x.
            self._set_serve_x(self.np_random.uniform(*self.serve_x_bounds))
        # Normal serve, or an incoming shot in the shot drill.
        if self.shot_sampler is None:
            super()._serve(player)
        else:
            from decision_making.hardware.observations import PositionHistory
            self.server = 'opponent'
            self.puck_history = PositionHistory()
            self.motion.reset(self.park)
            self.physics.reset(**self._incoming_shot(), mallet_position=self.park,
                               opponent_position=self.opponent_park)
        if self.events is not None:  # New rally for event tracking.
            self.events.serve(player)
        if self.opponent_sensor is not None:  # Forget the last sighting.
            self.opponent_sensor.reset_history()
        self.opponent_motion.reset(self.opponent_park)
        self.controller_mode = 'defend'

    def reset(self, *, seed=None, options=None):
        """Start a match: apply difficulty, choose the server or drill, and reset counters."""
        # Seed once before choosing the server; the base reset initializes physics.
        import gymnasium as gym
        gym.Env.reset(self, seed=seed)
        phase, speed, acceleration = self.pending_difficulty
        self.curriculum_phase = phase
        self._reset_opponent_sensor(seed)
        self.practice_geometry = None
        # Separate practice RNG streams, reseeded with the episode seed.
        if self.practice_placement is not None and (seed is not None or self.practice_rngs is None):
            root = np.random.SeedSequence(seed, spawn_key=(9322,))
            self.practice_rngs = tuple(np.random.default_rng(child) for child in root.spawn(3))
        options = dict(options or {})
        recorded = None
        # Server: recorded shot, random, or opponent for incoming drills.
        if self.recorded_shots:
            key = options.pop('recorded_shot_id', None)
            if options:  # No other overrides allowed.
                raise ValueError('Recorded shots only accept a recorded_shot_id override')
            if key is None:  # Pick a random recorded shot.
                key = tuple(self.recorded_shots)[self.np_random.integers(len(self.recorded_shots))]
            if key not in self.recorded_shots:  # Unknown ID.
                raise ValueError(f'Unknown recorded shot {key}')
            self.recorded_shot_id = key
            recorded = self.recorded_shots[key]
            options['server'] = 'opponent'
            options['puck_position'] = recorded['puck_position']
            options['puck_velocity'] = recorded['puck_velocity']
        elif self.shot_sampler is None:
            options.setdefault('server', self.np_random.choice(['robot', 'opponent']))
        else:
            options['server'] = 'opponent'
        # Random or default serve x.
        if self.vary_serves:
            self._set_serve_x(self.np_random.uniform(*self.serve_x_bounds))
        else:
            self._set_serve_x(self.serve_x)
        self.release_time = 0.
        self.held_commands = 0
        self.practice = options.pop('serve_practice', False)
        if type(self.practice) is not bool:  # Validate the practice flag.
            raise ValueError('serve_practice must be a boolean')
        park_x = options.pop('practice_paddle_x', None)
        defender_x = options.pop('practice_defender_x', None)
        # Explicit placements are only for evaluation practice, inside bounds.
        for x, bounds in ((park_x, self.serve_x_bounds), (defender_x, self.opponent_bounds[0])):
            if x is not None and (not self.practice or self.training_step is not None
                                  or not bounds[0] <= x <= bounds[1]):
                raise ValueError('Explicit park requires a legal frozen practice placement')
        if park_x is not None:  # Place the paddle at the requested x.
            self._set_serve_x(park_x)
        side = options.pop('defender_side', None)
        # A defender side excludes an explicit x and needs practice.
        if side is not None and defender_x is not None:
            raise ValueError('Choose a defender side or an explicit center')
        if side is not None and (side not in ('left', 'right') or not self.practice):
            raise ValueError('defender_side requires a left or right practice placement')
        self.opponent_park = (self.serve_positions['opponent'][0], self.opponent_park[1])
        drill_speed = options.pop('drill_speed', 0.)
        if not np.isfinite(drill_speed) or not 0 <= drill_speed <= 1:  # Fraction of full speed.
            raise ValueError('Expected drill speed between zero and one')
        # In training, the serve curriculum decides practice vs live serves.
        if self.serve_curriculum and self.training_step is not None:
            chance = .75 if self.training_step < 250000 else .25 if self.training_step < 500000 else self.late_practice_probability
            # A drill schedule overrides the chance and ramps defender speed by phase.
            if self.drill_schedule:
                schedule = self.drill_schedule
                age = max(0, self.training_step - schedule['branch_step'])
                index = min(age // schedule['phase_steps'], len(schedule['speeds']) - 1)
                chance = schedule['start_probability']
                drill_speed = schedule['speeds'][index]
            self.practice = self.np_random.random() < chance
        self.drill_speed = drill_speed if self.practice else 0.
        if self.drill_speed:  # Drill speed replaces the curriculum difficulty.
            speed = acceleration = self.drill_speed
        self._reset_opponent_motion(speed, acceleration)
        self.episode_seconds = 5. if self.practice else self.live_seconds
        # Practice: robot serves a 5 s point against a placed defender.
        if self.practice:
            options['server'] = 'robot'
            low, high = self.opponent_bounds[0]
            # Limit the defender to one half if a side was requested.
            if side == 'left':
                high = self.center_x
            elif side == 'right':
                low = self.center_x
            defender_rng = self.np_random
            # Training placements put the puck at a random bearing and gap ahead of the paddle.
            if self.practice_placement is not None and self.training_step is not None:
                paddle_rng, defender_rng, placement_rng = self.practice_rngs
                spec = self.practice_placement
                self._set_serve_x(paddle_rng.uniform(*self.practice_x_bounds))
                bearing = float(placement_rng.uniform(-spec['bearing_deg'], spec['bearing_deg']))
                gap = float(placement_rng.uniform(.01, spec['max_gaps_m'][index]))
                if not spec['varied']:  # Fixed straight-ahead placement.
                    bearing, gap = 0., .01
                distance = self.practice_radii + gap
                angle = math.radians(bearing)
                options['puck_position'] = (self.park[0] + distance * math.sin(angle),
                                            self.park[1] + distance * math.cos(angle))
                self.practice_geometry = dict(phase=index, bearing_deg=bearing, gap_m=gap,
                                              paddle_x=self.park[0])
            self.opponent_park = (defender_rng.uniform(low, high) if defender_x is None
                                  else float(defender_x), self.opponent_park[1])
            if self.practice_geometry is not None:  # Log the defender's x too.
                self.practice_geometry['defender_x'] = self.opponent_park[0]
        placement = options.pop('opponent_position', self.fixed_opponent_position)
        # Only a stationary opponent can be placed.
        if self.opponent_mode == 'stationary':
            self.opponent_park = self._stationary_position(placement)
        elif placement is not None:
            raise ValueError('Opponent placement requires stationary mode')
        self.shot_results = []
        # Incoming drill: sample the first shot now.
        if self.shot_sampler is not None:
            options.update(self._incoming_shot(options.pop('shot_type', None)))
            self.initial_shot = dict(self.current_shot)
        self.initial_server = options['server']
        if self.events is not None:  # Reset event counters.
            self.events.reset(self.initial_server)
        self.initial_serve_position = list(options.get('puck_position', self.serve_positions[self.initial_server]))
        self.command_count = self.rejected_commands = 0
        self.rejection_reasons = {}
        self.path_length_m = self.stationary_seconds = 0.
        self.contact_count = 0
        self._robot_contact = False
        self.goal_reward_total = self.rejection_penalty_total = 0.
        self.reward_totals = dict.fromkeys(INCOMING_REWARD_COMPONENTS, 0.)
        if self.reward_profile == PARKING_REWARD_PROFILE:  # Track the parking term too.
            self.reward_totals['parking_penalty'] = 0.
        self.elapsed = 0.
        self.controller_mode = 'defend'
        # Incoming shots consume the match RNG before physics reset. Continue
        # that sequence after goals instead of re-seeding at the base reset.
        obs, _ = super().reset(seed=seed if self.shot_sampler is None else None, options=options)
        self.opponent_motion.reset(self.opponent_park)
        # Recorded shot: restore the moving mallet and seed the puck velocity history.
        if recorded is not None:
            from decision_making.hardware.observations import PositionHistory
            self.physics.reset(**recorded, opponent_position=self.opponent_park)
            self.motion.reset_moving(recorded['mallet_position'], recorded['mallet_velocity'])
            self.puck_history = PositionHistory()
            self.puck_history.observe(-self.dt, recorded['puck_position'] - recorded['puck_velocity'] * self.dt)
            obs = self._observation()
        return obs, self._info()

    def _reset_opponent_sensor(self, seed):
        """Create a fresh opponent sensor with its own RNG stream."""
        if self.observation_schema == "opponent_position_v1":  # Only this schema observes the opponent.
            from .opponent_observations import OpponentSensor
            if seed is not None or self.sensor_rng is None:  # Reseed with the episode seed.
                self.sensor_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(9321,)))
            self.opponent_sensor = OpponentSensor(self.sensor_settings, self.sensor_rng)

    def _reset_opponent_motion(self, speed, acceleration):
        """Rebuild the opponent planner with scaled speed and acceleration limits."""
        self.active_opponent_speed = self.full_opponent_speed * speed
        self.active_opponent_acceleration = self.full_opponent_acceleration * acceleration
        self.opponent_motion = CubicGantry2D(self.opponent_bounds, self.active_opponent_speed,
            self.active_opponent_acceleration, self.active_opponent_acceleration, self.active_opponent_acceleration)

    def _opponent_target(self, s):
        """Scripted opponent: recover, block the predicted crossing, or line up and strike."""
        puck = np.array([s['puck_x'], s['puck_y']])
        mallet = np.array([s['opponent_x'], s['opponent_y']])
        radius = float(self.physics.model.geom('puck_geom').size[0])
        gap = radius + float(self.physics.model.geom('mallet_geom').size[0]) + .01
        target = np.array(self.opponent_park)
        # Puck in the robot's half: go home; incoming: block; slow on our side: attack.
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
            # Once within 25 mm of the line-up point, strike through the puck.
            if self.controller_mode == 'strike' or np.linalg.norm(mallet - behind) < .025:
                self.controller_mode = 'strike'
                target = puck + direction * .12
            else:
                self.controller_mode = 'approach'
                target = behind
        return np.clip(target, self.opponent_bounds[:, 0], self.opponent_bounds[:, 1])

    def _info(self, goal=None, scorer=None, goal_state=None):
        """Add score, opponent, command and drill diagnostics to the step info."""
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
        # Recorded drills succeed if no goal was conceded.
        if self.recorded_shots:
            info['recorded_shot_id'] = self.recorded_shot_id
            if self._finished:  # Judge success at the end.
                info['is_success'] = not self.goal_conceded
        info['opponent_present'] = self.opponent_mode != 'none'
        # Report command counts for velocity actions and reward profiles.
        if self.action_mode in ('xy_velocity', 'xy_velocity_time') or self.reward_profile:
            info.update(command_count=self.command_count, rejected_commands=self.rejected_commands)
        if self.practice_geometry is not None:  # Practice placement details.
            info['practice_geometry'] = self.practice_geometry
        info.update(rejection_reasons=dict(self.rejection_reasons), path_length_m=self.path_length_m,
                    stationary_seconds=self.stationary_seconds, contact_count=self.contact_count,
                    contacted=self.contact_count > 0, goal_reward_total=self.goal_reward_total,
                    rejection_penalty_total=self.rejection_penalty_total)
        if self.reward_profile:  # Per-component shaping totals.
            info.update({f'{key}_total': value for key, value in self.reward_totals.items()})
        # Incoming drill: first shot, and all results at the end.
        if self.shot_sampler is not None:
            info['shot'] = self.initial_shot
            if self._finished:  # Results only at match end.
                info['shot_results'] = list(self.shot_results)
        return info

    def step(self, action):
        """Validate the policy action and play it as a mallet target."""
        # Must reset after a match ends; actions must be finite.
        if self._finished:
            raise RuntimeError('Call reset before stepping a new match')
        action = np.asarray(action, dtype=float)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError('Expected finite robot XY action')
        return self._step_target(self._action_target(action))

    def _action_target(self, action):
        """Decode an action in [-1, 1] into a target, by action mode."""
        # Timed velocity, velocity, or position-only targets.
        if self.action_mode == "xy_velocity_time":
            from decision_making.hardware.actions import decode_timed_action
            return decode_timed_action(action, self.bounds, self.limits.max_speed, self.arrival_time_range_s)
        if self.action_mode == "xy_velocity":  # Position and velocity.
            from decision_making.hardware.actions import decode_action
            return decode_action(action, self.bounds, self.limits.max_speed)
        return self.bounds[:, 0] + (np.clip(action, -1, 1) + 1) * .5 * np.diff(self.bounds)[:, 0]

    def _command_robot(self, target):
        """Send the target unless a previous command is still held; return (accepted, held)."""
        held = target is None or self.elapsed + 1e-9 < self.release_time
        accepted = None if held else self.motion.command(target)
        # Timed commands block new ones for the command interval.
        if accepted and self.action_mode == 'xy_velocity_time':
            self.release_time = self.elapsed + min(target[4], self.command_interval_ms / 1000.)
        return accepted, held

    def _command_opponent(self):
        """Retarget the scripted opponent; a zero-speed practice defender stays put."""
        if self.opponent_mode == 'scripted' and (not self.practice or self.drill_speed > 0):  # Moving opponent only.
            self.opponent_motion.command(self._opponent_target(self.physics.get_state()))

    def _advance_mallets(self):
        """Step both planners and the physics by one timestep."""
        robot, _ = self.motion.advance(self.dt)
        opponent = (tuple(self.opponent_motion.advance(self.dt)[0])
                    if self.opponent_mode == 'scripted' else None)
        return self.physics.step(mallet_target=tuple(robot), opponent_target=opponent)

    def _step_target(self, target):
        """Command a target, simulate one decision, and compute the reward."""
        accepted, held = self._command_robot(target)
        self.held_commands += int(held)
        from .motion_diagnostics import command_reason
        reason = "held" if held else command_reason(self.motion, target, accepted)
        if not held and not accepted:  # Tally why the planner rejected it.
            self.rejection_reasons[reason] = self.rejection_reasons.get(reason, 0) + 1
        bonus = 0.
        if self.events is not None and target is not None:  # Log the command for events.
            self.events.command(target, accepted)
        started = self.elapsed
        self.command_count += int(not held)
        self.rejected_commands += int(not held and not accepted)
        self._command_opponent()
        self.goal_scored = self.goal_conceded = False
        goal = scorer = goal_state = None
        reward = 0.
        first_state = self.physics.get_state() if self.reward_profile else None
        contacts_before = self.contact_count
        # Simulate frame_skip ticks, stopping early on a goal or the horizon.
        for _ in range(self.frame_skip):
            before = self.physics.get_state()
            state = self._advance_mallets()
            distance = float(np.hypot(state['mallet_x']-before['mallet_x'], state['mallet_y']-before['mallet_y']))
            self.path_length_m += distance
            self.stationary_seconds += self.dt * int(distance / self.dt < .005)
            pair = {self.physics.model.geom('puck_geom').id, self.physics.model.geom('mallet_geom').id}
            contact = any({c.geom1, c.geom2} == pair and c.dist <= 0 for c in self.physics.data.contact)
            self.contact_count += int(contact and not self._robot_contact)
            new_touch = contact and not self._robot_contact
            if new_touch and self.shot_sampler is not None:  # Mark the incoming shot as touched.
                self.current_shot['contacted'] = True
            self._robot_contact = contact
            self.elapsed += self.dt
            goal = self.physics.check_goal()
            # Shaping bonus for the configured event, decaying to zero by halfway.
            if self.events is not None:
                events = self.events.tick(before, state, new_touch, goal)
                if self.shaping and self.shaping_step is not None and self.shaping['event'] in events:
                    fraction = self.shaping_step / self.shaping['steps']
                    bonus += self.shaping['weight'] * max(0., min(1., 2.-4.*fraction))
            # Goal: score it, set +/-1 reward (x10 with a reward profile), and re-serve.
            if goal is not None:
                goal_state = dict(state)
                scorer = 'opponent' if goal == 'robot' else 'robot'
                self.score[scorer] += 1
                self.goal_scored = scorer == 'robot'
                self.goal_conceded = not self.goal_scored
                reward = 1. if self.goal_scored else -1.
                if self.reward_profile:  # Incoming profiles weight goals 10x.
                    reward *= 10.
                if self.shot_sampler is not None:  # Close out the incoming shot.
                    self._finish_shot('goal_scored' if self.goal_scored else 'goal_conceded')
                # At the horizon there is no next incoming shot to play.
                if not self.recorded_shots and not self.practice and (self.shot_sampler is None or self.elapsed < self.episode_seconds - 1e-10):
                    self._serve(goal)
                self._robot_contact = False
                break
            if self.elapsed >= self.episode_seconds - 1e-10:  # Match time is up.
                break
        self.steps += 1
        goal_reward = reward
        components = {}
        # Incoming-shot shaping terms for this decision.
        if self.reward_profile:
            components = incoming_reward(first_state, state, self.contact_count - contacts_before,
                                         self.length / 2, self.table_diagonal, self.limits.max_speed,
                                         approach_bonus=self.reward_profile == 'incoming_v1')
            if self.reward_profile == PARKING_REWARD_PROFILE:  # Penalize distance from the park point.
                distance = math.dist(self.parking_point, (state['mallet_x'], state['mallet_y']))
                components['parking_penalty'] = -.1 * min(distance / self.parking_max_distance, 1.)
            for key, value in components.items():  # Accumulate episode totals.
                self.reward_totals[key] += value
        from .rejection import rejection_cost
        penalty = rejection_cost(self.rejection_penalty_per_second, accepted, self.elapsed-started, policy_requested=not held)
        if self.shaping_step is not None:  # Advance the shaping decay clock.
            self.shaping_step += 1
        task_reward = goal_reward + sum(components.values())
        reward = task_reward + penalty + bonus
        self.goal_reward_total += goal_reward
        self.rejection_penalty_total += penalty
        terminal = (self.practice or bool(self.recorded_shots)) and goal is not None
        self._finished = terminal or self.elapsed >= self.episode_seconds - 1e-10
        if self._finished and self.shot_sampler is not None and goal is None:  # Shot unresolved at the horizon.
            self._finish_shot('horizon')
        # Count practice vs live transitions during training.
        if self.training_step is not None:
            counts = self.mode_counts['practice' if self.practice else 'live']
            counts['attempts'] += int(self.steps == 1)
            counts['transitions'] += 1
            self.training_step += 1
        info = self._info(goal, scorer, goal_state)
        if self.shaping:  # Report this step's shaping bonus.
            info['shaping_bonus'] = bonus
        info.update(command_accepted=accepted, held_commands=self.held_commands, serve_practice=self.practice)
        info.update(command_reason=reason, goal_reward=goal_reward, task_reward=task_reward,
                    task_reward_total=self.goal_reward_total + sum(self.reward_totals.values()),
                    rejection_penalty=penalty, **components)
        return self._observation(), reward, terminal, self._finished and not terminal, info

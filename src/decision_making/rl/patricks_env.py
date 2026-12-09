# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Single-paddle return drill with reachability-based miss accounting."""
from copy import copy

import gymnasium as gym
import mujoco
import numpy as np

from decision_making.hardware.observations import PositionHistory
from decision_making.physics.air_hockey_physics import AirHockeyPhysics
from .hardware_scenarios import reset_scenario
from .interception_2d_env import Interception2DEnv
from .rejection import account_step
from .return_2d_env import back_wall_geoms
from .shot_sampler import ShotSampler

PHASES = (
    (.25, dict(crawl_direct=.30, direct=.70)),
    (.625, dict(crawl_direct=.15, direct=.25, left_bank=.30, right_bank=.30)),
    (1., dict(crawl_direct=.15, direct=.15, left_bank=.10, right_bank=.10,
              stationary=.15, drifting=.15, fast=.20)),
)
FEEDS = tuple(PHASES[-1][1])
CRAWL_BANDS = {'crawl_low': (.10, .20), 'crawl_high': (.20, .35)}
EPISODE_FIELDS = ('outcome', 'initially_feasible', 'feasible_contacts', 'feasible_misses',
                  'fallback_steps', 'fallback_failures', 'curriculum_phase', 'incoming_speed')
METRIC_FIELDS = ('feasible_return_rate', 'initially_feasible_episodes', 'feasible_contacts',
                 'feasible_misses', 'fallback_rate', 'fallback_failures', 'stall_rate',
                 'opponent_back_wall_rate', 'mean_launch_speed', 'mean_incoming_speed')
GROUP_FIELDS = ('successful_return_rate', 'feasible_return_rate', 'initially_feasible_episodes',
                'feasible_contacts', 'feasible_misses', 'goal_scored_rate', 'goal_conceded_rate',
                'opponent_back_wall_rate', 'stall_rate', 'timeout_rate', 'command_rejection_rate',
                'fallback_rate', 'fallback_failures', 'mean_launch_speed', 'mean_incoming_speed')
CURVE_FIELDS = METRIC_FIELDS + tuple(f'{group}_{key}' for group in (*FEEDS, *CRAWL_BANDS)
                                    for key in GROUP_FIELDS)

STALL_SPEED = .02
STALL_SECONDS = .25
WORKSPACE = dict(bounds_m=[[.059864, .603076], [.060245, .634445]], margin_m=.002)


def schedule(count):
    """Interleave every feed and both crawl bands independently of policy and seed."""
    rows = [{'feed': 'crawl_direct', 'crawl_band': band} for band in CRAWL_BANDS]
    rows.extend({'feed': feed} for feed in FEEDS if feed != 'crawl_direct')
    np.random.default_rng(0).shuffle(rows)
    return [dict(rows[index % len(rows)]) for index in range(count)]


def summarize(records):
    """Aggregate episode records into return, outcome and fallback rates."""
    eligible = [row for row in records if row['initially_feasible']]
    total_steps = sum(row['length'] for row in records)
    commands = sum(row['command_count'] for row in records)
    incoming = [row['incoming_speed'] for row in records if row['incoming_speed'] is not None]
    return dict(
        episodes=len(records),
        mean_return=sum(row['episode_return'] for row in records) / len(records),
        initially_feasible_episodes=len(eligible),
        feasible_return_rate=(sum(row['successful_return'] for row in eligible) / len(eligible)
                              if eligible else None),
        successful_return_rate=sum(row['successful_return'] for row in records) / len(records),
        feasible_contacts=sum(row['feasible_contacts'] for row in records),
        feasible_misses=sum(row['feasible_misses'] for row in records),
        goal_scored_rate=sum(row['goals_scored'] for row in records) / len(records),
        goal_conceded_rate=sum(row['goals_conceded'] for row in records) / len(records),
        opponent_back_wall_rate=sum(row['outcome'] == 'opponent_back_wall' for row in records) / len(records),
        stall_rate=sum(row['outcome'] == 'stall' for row in records) / len(records),
        timeout_rate=sum(row['timeout'] for row in records) / len(records),
        fallback_rate=sum(row['fallback_steps'] for row in records) / max(1, total_steps),
        fallback_failures=sum(row['fallback_failures'] for row in records),
        command_rejection_rate=sum(row['rejected_commands'] for row in records) / max(1, commands),
        mean_launch_speed=float(np.mean([row['launch_speed'] for row in records])),
        mean_incoming_speed=float(np.mean(incoming)) if incoming else None,
    )


def by_feed(records):
    """Summarize records per feed type and per crawl speed band."""
    groups = {}
    # Group by feed; crawl shots also join their speed band.
    for record in records:
        groups.setdefault(record['shot_type'], []).append(record)
        if record.get('crawl_band'):  # Crawl shots carry a band.
            groups.setdefault(record['crawl_band'], []).append(record)
    return {name: summarize(group) for name, group in groups.items()}


class InterceptSearch:
    """Search sampled puck centers and verify witnesses on private planner copies."""

    def __init__(self, env):
        """Build a ghost table whose mallet cannot touch the puck."""
        self.env = env
        self.physics = AirHockeyPhysics()
        mallet = self.physics.model.geom('mallet_geom').id
        self.physics.model.geom_contype[mallet] = self.physics.model.geom_conaffinity[mallet] = 0
        self.invalidate()

    def invalidate(self):
        """Drop the cached puck forecast so the next check re-simulates."""
        self.positions = np.empty((0, 2))
        self.times = np.empty(0)
        self.ready = False

    def forecast(self, state):
        """Simulate the free puck and cache its position at each future decision time."""
        env = self.env
        ghost = self.physics
        position = (state['puck_x'], state['puck_y'])
        velocity = (state['puck_vx'], state['puck_vy'])
        ghost.reset(puck_position=position, puck_velocity=velocity)
        qpos = [ghost._qpos['puck_x'], ghost._qpos['puck_y']]
        qvel = [ghost._dof['puck_x'], ghost._dof['puck_y']]
        step_seconds = env.dt * env.frame_skip
        count = int(np.ceil((env.episode_seconds - state['time']) / step_seconds - 1e-9))
        slow_seconds = env.slow_seconds
        armed = env.stall_armed
        positions = []
        # One sample per remaining decision step of the episode.
        for _ in range(count):
            # Physics steps within one decision; stop the forecast when the pass ends.
            for _ in range(env.frame_skip):
                mujoco.mj_step(ghost.model, ghost.data)
                y = ghost.data.qpos[qpos[1]]
                vx, vy = ghost.data.qvel[qvel]
                # Puck got past the reachable band, scored, or hit an end wall.
                if (y < env.lowest_contact_y and vy < 0 or ghost.check_goal()
                        or env._wall_contact(env.end_walls, ghost)):
                    break
                # Same stall rule as the live env.
                if vx*vx + vy*vy >= STALL_SPEED**2:
                    armed, slow_seconds = True, 0.
                elif armed:
                    slow_seconds += env.dt
                    if slow_seconds >= STALL_SECONDS - 1e-9:  # Puck stalled.
                        break
            else:  # Full decision step completed: record the puck position.
                positions.append(ghost.data.qpos[qpos].copy())
                continue
            break
        self.positions = np.asarray(positions, dtype=float).reshape(-1, 2)
        self.times = state['time'] + step_seconds * np.arange(1, len(positions) + 1)
        self.ready = True

    def feasible(self, state):
        """Whether the planner can still put the mallet on the puck at some future step."""
        env = self.env
        if not self.ready:  # Forecast lazily, once per pass.
            self.forecast(state)
        times = self.times - state['time']
        positions = self.positions
        if not len(times):  # No future puck positions to reach.
            return False

        planner = env.xy_motion
        start, velocity = planner.state()
        lo, hi = env.bounds.T
        radius = env.contact_radius
        nearest = np.clip(positions, lo, hi)
        workspace_gap = np.linalg.norm(positions - nearest, axis=1)
        delta = np.abs(positions - start)
        # Necessary bounds for each coordinate and the coupled motor speed.
        max_displacement = (np.abs(velocity) + .5 * np.maximum(times[:, None], 0.)
                            * [env.limits.max_acceleration_x, env.limits.max_acceleration_y])
        max_displacement = np.minimum(max_displacement, env.limits.max_speed) * times[:, None]
        motor_distance = np.maximum(delta.sum(axis=1) - radius*np.sqrt(2), 0)
        possible = ((times > 1e-8) & (workspace_gap <= radius)
                    & (motor_distance <= times * env.limits.max_speed)
                    & np.all(delta - radius <= max_displacement, axis=1))
        # Verify each candidate time on a copy of the real planner.
        for index in np.flatnonzero(possible):
            puck, t = positions[index], times[index]
            reached, _ = copy(planner).advance(t)
            if np.linalg.norm(reached - puck) <= radius:  # Current plan already meets it.
                return True
            direction = start - puck
            closer_edge = puck + .97 * radius * direction / max(np.linalg.norm(direction), 1e-12)
            candidates = (np.clip(closer_edge, lo, hi), nearest[index],
                          np.clip(puck + [0., -.97 * radius], lo, hi))
            # Try a few contact points on the puck's edge as new targets.
            for target in candidates:
                if np.linalg.norm(target - puck) > radius:  # Clipping moved it off the puck.
                    continue
                trial = copy(planner)  # command replaces its coefficient and target arrays
                if trial.command(target):  # Planner accepted the move.
                    reached, _ = trial.advance(t)
                    if np.linalg.norm(reached - puck) <= radius:  # Arrives in time.
                        return True
        return False


class PatricksEnv(Interception2DEnv):
    """Train returns and compare learned defense with a goal-cover controller."""

    def __init__(self, *, defense_mode='learned', workspace=WORKSPACE, episode_seconds=10.,
                 rejection_penalty_per_second=.5, **kwargs):
        """Set up walls, the goal-cover point, the feasibility search and feed samplers."""
        super().__init__(workspace=workspace, episode_seconds=episode_seconds,
                         rejection_penalty_per_second=rejection_penalty_per_second, **kwargs)
        # Validate the defense mode and the base env configuration.
        if defense_mode not in ('learned', 'enforced', 'goal_cover'):
            raise ValueError('Invalid defense mode')
        if (self.action_space.shape != (2,) or self.continuous or self.scenario_mixture is not None
                or self.shot_sampler is not None):
            raise ValueError('patricks_env requires single-paddle XY actions and its own feed sampler')
        self.defense_mode = defense_mode
        self.feed_mixture = PHASES[-1][1]
        self.curriculum_phase = None
        self.far_wall = back_wall_geoms(self.physics.model)
        self.robot_wall = back_wall_geoms(self.physics.model, end='neg')
        self.end_walls = self.far_wall | self.robot_wall
        mouth = self.physics.goal_puck_center_bounds('rail_end_neg')
        self.goal_cover = np.array([np.clip(np.mean(mouth), *self.bounds[0]), self.bounds[1, 0]])
        self.lowest_contact_y = self.bounds[1, 0] - self.contact_radius
        self.search = InterceptSearch(self)
        self.samplers = {
            'crawl_direct': ShotSampler(speed_range=(.10, .35), launch_y_range=(.71, .77)),
            'direct': ShotSampler(speed_range=(.35, .65), launch_y_range=(.72, 1.12)),
            'bank': ShotSampler(speed_range=(.60, 1.40), launch_y_range=(.72, 1.12)),
        }

    def set_curriculum_phase(self, index, phase):
        """Switch to a curriculum phase's feed mixture."""
        self.curriculum_phase = index
        self.feed_mixture = phase['mixture']

    def reset(self, *, seed=None, options=None):
        """Clear episode accounting, spawn a feed, and check initial reachability."""
        gym.Env.reset(self, seed=seed)
        options = dict(options or {})
        # Reject unknown options.
        if set(options) - {'feed', 'crawl_band', 'puck_position', 'puck_velocity', 'paddle_position'}:
            raise ValueError('Unsupported patricks_env reset options')
        self._reset_accounting()
        self.contacted = self.successful_return = False
        self.feasible_contacts = self.feasible_misses = 0
        self.fallback_steps = self.fallback_failures = 0
        self.goals_scored = self.goals_conceded = 0
        self.open_opportunity = self.pass_closed = self.robot_wall_active = False
        self.recovering_contact = False
        self.currently_feasible = self.initially_feasible = False
        self.incoming_speed = None
        self.episode_phase = self.curriculum_phase
        self.slow_seconds = 0.
        self.outcome, self._finished = None, False
        self.shot_results = []
        self.shot_counts = dict(contact=0, miss=0, timeout=0)
        self.search.invalidate()
        self._reset_feed(options)
        state = self.physics.get_state()
        self.stall_armed = np.hypot(state['puck_vx'], state['puck_vy']) >= STALL_SPEED
        self._record_entry(state)
        self.currently_feasible = self.initially_feasible = self.search.feasible(state)
        return self._observation(), self._info()

    def _reset_feed(self, options):
        """Place the puck and paddle for a custom, sampled, or possession feed."""
        rng = self.np_random
        custom = any(key in options for key in ('puck_position', 'puck_velocity', 'paddle_position'))
        feed = options.get('feed')
        # Custom states, else the requested feed, else sample from the mixture.
        if custom:
            if feed or 'crawl_band' in options or not {'puck_position', 'puck_velocity'} <= options.keys():  # Need both puck fields, no feed.
                raise ValueError('Custom feeds require puck_position and puck_velocity')
            feed = 'custom'
        elif feed is None:
            probs = np.array(list(self.feed_mixture.values()))
            feed = rng.choice(tuple(self.feed_mixture), p=probs/probs.sum())
        band = options.get('crawl_band')
        if band is not None and (feed != 'crawl_direct' or band not in CRAWL_BANDS):  # Bands are crawl-only.
            raise ValueError('Invalid crawl band')
        # Possession feeds reuse the hardware possession scenario.
        if feed in ('stationary', 'drifting'):
            self.scenario_mixture = {'possession': 1.}
            try:
                reset_scenario(self, None, dict(scenario='possession', possession_mode=feed))
            finally:
                self.scenario_mixture = self.scenario_stats = None
            self.shot_metadata = dict(shot_type=feed, launch_speed=self.shot_metadata['launch_speed'])
            return

        paddle = np.asarray(options.get('paddle_position', (rng.uniform(*self.bounds[0]), self.defense_y)))
        # Paddle must start inside the gantry workspace.
        if (paddle.shape != (2,) or not np.isfinite(paddle).all()
                or np.any(paddle < self.bounds[:, 0]) or np.any(paddle > self.bounds[:, 1])):
            raise ValueError('Paddle position must be inside the gantry workspace')
        # Puck state per feed: custom, fast shot at the goal, or sampled shot.
        if custom:
            position = np.asarray(options['puck_position'], dtype=float)
            velocity = np.asarray(options['puck_velocity'], dtype=float)
            if position.shape != (2,) or velocity.shape != (2,) or not np.isfinite([position, velocity]).all():  # Validate it.
                raise ValueError('Expected finite two-dimensional puck position and velocity')
        elif feed == 'fast':
            mouth = self.physics.goal_puck_center_bounds('rail_end_neg')
            position = np.array([rng.uniform(*self.bounds[0]), rng.uniform(.66, .84)])
            direction = np.array([rng.uniform(*mouth), 0.]) - position
            velocity = direction / np.linalg.norm(direction) * rng.uniform(1.4, 3.)
        elif feed in ('direct', 'crawl_direct', 'left_bank', 'right_bank'):
            key = feed if feed in self.samplers else 'bank'
            speed = None
            if feed == 'crawl_direct':  # Crawl speed comes from its band.
                band = band or rng.choice(tuple(CRAWL_BANDS))
                speed = rng.uniform(*CRAWL_BANDS[band])
            position, velocity, _ = self.samplers[key].sample(
                rng, defense_y=self.bounds[1, 1] if feed == 'crawl_direct' else self.defense_y,
                x_limits=self.bounds[0], seconds=self.episode_seconds,
                shot_type='direct' if feed == 'crawl_direct' else feed, speed=speed,
                minimum_crossing_speed=STALL_SPEED if feed == 'crawl_direct' else None)
        else:
            raise ValueError(f'Unknown feed: {feed}')
        self.physics.reset(puck_position=position, puck_velocity=velocity, mallet_position=paddle)
        self.xy_motion.reset(paddle)
        self.puck_history = PositionHistory()
        self.shot_metadata = dict(shot_type=str(feed), launch_speed=float(np.linalg.norm(velocity)))
        if band is not None:  # Tag crawl shots with their band.
            self.shot_metadata['crawl_band'] = str(band)

    def _record_entry(self, state):
        """Record puck speed the first time it enters the gantry workspace."""
        # Only the first entry counts.
        if self.incoming_speed is None and all(
            self.bounds[axis, 0] <= state[key] <= self.bounds[axis, 1]
            for axis, key in enumerate(('puck_x', 'puck_y'))
        ):
            self.incoming_speed = float(np.hypot(state['puck_vx'], state['puck_vy']))

    def _wall_contact(self, walls, physics):
        """Whether the puck touches any of the given wall geoms."""
        return any(c.dist <= 0 and ((c.geom1 == self.puck_geom and c.geom2 in walls)
                                   or (c.geom2 == self.puck_geom and c.geom1 in walls))
                   for c in physics.data.contact)

    def _info(self, accepted=True):
        """Add feasibility, fallback and outcome fields to the step info."""
        info = super()._info(accepted)
        info.update({key: getattr(self, key) for key in EPISODE_FIELDS})
        info['curriculum_phase'] = self.episode_phase
        return dict(info, is_success=self.successful_return, contacted=self.contacted,
                    successful_return=self.successful_return, goals_scored=self.goals_scored,
                    goals_conceded=self.goals_conceded, currently_feasible=self.currently_feasible)

    def _close_pass(self):
        """End the current pass; return -1 if a reachable puck was missed."""
        missed = int(self.open_opportunity)
        self.feasible_misses += missed
        self.open_opportunity = False
        self.pass_closed = True
        return -float(missed)

    @account_step
    def step(self, action):
        """Command the paddle (or goal-cover fallback), simulate, and score the pass."""
        # Must reset after an episode ends; actions must be finite.
        if self._finished:
            raise RuntimeError('Call reset() before stepping a new episode')
        action = np.asarray(action, dtype=float)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError('Expected finite XY action')
        state = self.physics.get_state()
        # Re-check reachability after the first step (reset already checked it).
        if state['time'] > 0:
            self.currently_feasible = (not self.pass_closed
                                       and not self._movement_contact_active
                                       and self.search.feasible(state))
        self.open_opportunity |= self.currently_feasible
        fallback = self.defense_mode == 'goal_cover' or (
            self.defense_mode == 'enforced' and not self.currently_feasible)
        # Fallback covers the goal; this command isn't the policy's, so it isn't charged.
        if fallback:
            self._capture_policy_request = False
            accepted = self._command(self.goal_cover)
            self.fallback_steps += 1
            self.fallback_failures += int(not accepted)
        else:
            accepted = self._command(self._action_target(np.clip(action, -1., 1.)))
        reward = 0.
        contact_active = self._movement_contact_active
        # Hold this command for frame_skip physics steps.
        for _ in range(self.frame_skip):
            state = self._advance()
            self._record_entry(state)
            # New contact: credit a feasible contact and close the pass.
            if self._movement_contact_active and not contact_active:
                self.contacted = True
                self.feasible_contacts += int(self.open_opportunity)
                self.open_opportunity = False
                self.pass_closed = self.recovering_contact = True
                self.search.invalidate()
            contact_active = self._movement_contact_active
            # Reopen the pass once the puck is no longer moving away.
            if self.recovering_contact and not contact_active and state['puck_vy'] <= STALL_SPEED:
                self.pass_closed = self.recovering_contact = False

            goal = self.physics.check_goal()
            robot_wall = self._wall_contact(self.robot_wall, self.physics)
            if robot_wall and not self.robot_wall_active:  # Puck reached our end wall: pass over.
                reward += self._close_pass()
            # Rebounding off our end wall starts a new pass.
            if self.robot_wall_active and not robot_wall:
                self.pass_closed = False
                self.search.invalidate()
            self.robot_wall_active = robot_wall
            # Puck got behind the lowest reachable line.
            if state['puck_y'] < self.lowest_contact_y and state['puck_vy'] < 0:
                reward += self._close_pass()

            # Time how long a once-moving puck has been nearly still.
            if np.hypot(state['puck_vx'], state['puck_vy']) >= STALL_SPEED:
                self.stall_armed = True
                self.slow_seconds = 0.
            elif self.stall_armed:
                self.slow_seconds += self.dt
            # Episode outcome: goal, far back wall, stall, or timeout.
            if goal:
                self.goals_scored = int(goal == 'opponent')
                self.goals_conceded = int(goal == 'robot')
                self.outcome = 'goal_scored' if self.goals_scored else 'goal_conceded'
                reward += 2. if self.goals_scored else -2.5
            elif self._wall_contact(self.far_wall, self.physics):
                self.outcome = 'opponent_back_wall'
                reward += 1.25
            elif self.slow_seconds >= STALL_SECONDS - 1e-9:
                self.outcome = 'stall'
            elif state['time'] >= self.episode_seconds - 1e-9:
                self.outcome = 'timeout'
            # Episode over: settle misses and record the result.
            if self.outcome:
                reward += self._close_pass()
                self.successful_return = self.contacted and self.outcome in ('goal_scored', 'opponent_back_wall')
                self.shot_results = [dict(shot_type=self.shot_metadata['shot_type'],
                                          outcome=self.outcome, is_success=self.successful_return)]
                self.shot_counts = dict(contact=int(self.contacted), miss=self.feasible_misses,
                                        timeout=int(self.outcome == 'timeout'))
                break
        self._finished = self.outcome is not None
        if self.render_mode == 'human':  # Update the live viewer.
            self.render()
        timeout = self.outcome == 'timeout'
        return self._observation(), reward, self._finished and not timeout, timeout, self._info(accepted)

    def close(self):
        """Close the feed samplers, the ghost table and the base env."""
        for sampler in self.samplers.values():  # Each sampler owns a physics model.
            sampler.close()
        self.search.physics.close()
        super().close()

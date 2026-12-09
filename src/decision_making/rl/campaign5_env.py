# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Goal-bound Campaign 5 drills using the existing XY controller and shot sampler."""
from functools import partial

import gymnasium as gym
import numpy as np

from decision_making.hardware.observations import PositionHistory
from decision_making.physics.gantry_motion import MotionLimits
from .bank_goals import BANK_GOAL_REWARD, SIDE_RAILS, puck_contact_partners
from .interception_2d_env import Interception2DEnv
from .shot_sampler import ShotSamplingError, wall_hit_category

BANK_MIX = dict(left_bank=.5, right_bank=.5)
DEFENSE_MIX = dict(left_bank=.375, right_bank=.375, direct=.25)
TRAIN_SHOT_SPEED_LIMIT = 5.5
EVAL_SHOT_SPEED_LIMIT = 4.
TRAIN_SPEED_BANDS = ((.45, 2.), (2., 3.), (3., TRAIN_SHOT_SPEED_LIMIT))
TRAIN_SPEED_WEIGHTS = (.05, .20, .75)
BANK_ANGLE_BANDS = ((45., 62.), (62., 70.), (70., 78.), (78., 86.))
DIRECT_ANGLE_BANDS = ((0., 10.), (10., 20.), (20., 40.))
CONCEDE = -10.
AIM_CAP = 1.5
SPEED_CAP = 2.5
POST_CONTACT_SECONDS = 1.5


class Campaign5FeedEnv(Interception2DEnv):
    """End training on first contact or a goal. Evaluations play the shot out."""

    def __init__(self, config, *, specialist=False, play_out=False, show_contact_shaping=False,
                 training_feeds=True):
        """Configure the XY interception env for Campaign 5 bank or defense feeds."""
        kwargs = dict(config['environment_kwargs'])
        # Campaign 5 fine-tunes an XY interception checkpoint only.
        if config['environment'] != 'interception_2d' or kwargs.get('action_mode', 'xy') != 'xy':
            raise ValueError('Campaign 5 requires an XY interception checkpoint')
        kwargs.update(
            limits=MotionLimits(**kwargs['limits']), scenario_mixture=None,
            shot_mixture=DEFENSE_MIX if specialist else BANK_MIX,
            shot_speed_range=(.45, TRAIN_SHOT_SPEED_LIMIT if training_feeds else EVAL_SHOT_SPEED_LIMIT),
            launch_y_range=(.40, 1.30) if training_feeds else (.48, 1.25),
            episode_seconds=5., slow_feed_seconds=None, honor_feed_timeout=False,
            continuous=False, initial_recovery_seconds=(0., 0.),
            contact_reward=0., miss_reward=0., rejection_penalty_per_second=0.,
            first_contact_shaping=None if specialist and not show_contact_shaping else dict(
                direction_bonus=0., placement_bonus=AIM_CAP, measure_wall_contacts=True,
                forward_speed_curve=((1., 0.), (4., SPEED_CAP))),
            render_mode=None,
        )
        super().__init__(**kwargs)
        self.play_out = play_out
        self.specialist = specialist
        self.training_feeds = training_feeds
        model = self.physics.model
        table = model.geom('table')
        self.goal_y = float(table.pos[1] - table.size[1])
        self.puck_radius = float(model.geom('puck_geom').size[0])
        self.own_mouth = self.physics.goal_puck_center_bounds('rail_end_neg')
        rollout_model = self.shot_sampler.physics.model
        self.rollout_side_rails = {rollout_model.geom(name).id for name in SIDE_RAILS}

    def training_physics(self):
        # The sampler and isolated reward rollout use the same puck-only model.
        """Return the live table and the puck-only rollout physics."""
        return self.physics, self.shot_sampler.physics

    def reset(self, *, seed=None, options=None):
        """Sample a goal-bound feed and place the mallet randomly behind it."""
        gym.Env.reset(self, seed=seed)
        options = options or {}
        # The sampler traces with the mallet disabled, through the whole-puck
        # goal plane. Its shot type verifies the number and side of rail hits.
        kind = options.get('shot_type')
        if kind is None:
            kind = self.np_random.choice(list(self.shot_sampler.mixture), p=self.shot_sampler.weights)
        aim = self.own_mouth
        # With the simulator's inelastic rail, a shot aimed at the mirror
        # image of the mouth comes off too shallow. Trace steep proposals.
        reach = 11. * self.shot_sampler.width
        if kind == 'left_bank':
            aim = (aim[0], aim[1] + reach)
        elif kind == 'right_bank':
            aim = (aim[0] - reach, aim[1])
        speed_range = angle_range = None
        # Training feeds sample a speed band and angle band.
        if self.training_feeds:
            # Choose the band before rejecting any trajectories so the
            # curriculum reflects accepted shots, not proposal success rates.
            band = self.np_random.choice(len(TRAIN_SPEED_BANDS), p=TRAIN_SPEED_WEIGHTS)
            speed_range = TRAIN_SPEED_BANDS[band]
            angle_bands = DIRECT_ANGLE_BANDS if kind == 'direct' else BANK_ANGLE_BANDS
            angle_range = angle_bands[self.np_random.integers(len(angle_bands))]
        sample = partial(
            self.shot_sampler.sample,
            self.np_random, defense_y=self.goal_y - self.puck_radius - 1e-9,
            x_limits=self.own_mouth, aim_x_limits=aim, seconds=4.75,
            shot_type=kind, minimum_crossing_speed=.12, speed_range=speed_range,
            approach_angle_range=angle_range)
        # Plain CPU tracing, or prefilter then verify on the accelerated probe.
        if self.shot_sampler.physics.puck_probe is None:
            position, velocity, trace = sample()
        else:
            try:
                position, velocity, trace = sample(verify=self.verify_prefiltered_feed)
            except ShotSamplingError:
                position, velocity, trace = sample(verify=self.verify_accelerated_feed)
        x = self.np_random.uniform(*self.bounds[0])
        low, high = self.bounds[1]
        y = self.np_random.uniform(low, min(high, position[1] - self.contact_radius))
        self._reset_accounting()
        self.xy_motion.reset((x, y))
        self.physics.reset(puck_position=position, puck_velocity=velocity, mallet_position=(x, y))
        self.puck_history = PositionHistory()
        self.shot_metadata = dict(trace, launch_speed=float(np.hypot(*velocity)),
                                  launch_angle_deg=float(np.degrees(np.arctan2(velocity[0], -velocity[1]))),
                                  episode_seconds=5. if self.play_out else max(3., trace['arrival_seconds'] + .25))
        self.shot_results = []
        self.shot_counts = dict(contact=0, conceded=0, cleared=0, timeout=0)
        self.outcome, self._finished = None, False
        return self._observation(), self._info()

    def verify_prefiltered_feed(self, position, velocity, **requirements):
        """Cheaply trace a proposal, then verify it on the training simulator."""
        proposal = self.shot_sampler.trace(position, velocity, **requirements)
        # Reject proposals that miss the robot's goal mouth.
        if proposal is None or not self.own_mouth[0] <= proposal['crossing_x'] <= self.own_mouth[1]:
            return None
        return self.verify_accelerated_feed(position, velocity, **requirements)

    def verify_accelerated_feed(self, position, velocity, *, defense_y, seconds,
                                minimum_crossing_speed, required_wall_hits):
        """Verify that the configured feed scores in the training simulator."""
        physics = self.shot_sampler.physics
        physics.reset(puck_position=position, puck_velocity=velocity)
        # Reject starts where the puck already touches something.
        if puck_contact_partners(physics, self.shot_sampler.puck):
            return None
        flight = physics.puck_probe(seconds, allowed_rails=required_wall_hits)
        hits = ['corner' if name.startswith(('corner_', 'nub_')) else name
                for name, count in flight.rail_onsets.items() for _ in range(count)]
        # Require a robot goal, enough speed, and the requested rail hits.
        if (flight.goal != 'robot' or flight.speed < minimum_crossing_speed
                or (required_wall_hits is not None and hits != required_wall_hits)):
            return None
        return dict(shot_type=wall_hit_category(hits), wall_hits=hits, crossing_x=flight.x,
                    arrival_seconds=flight.seconds, arrival_speed=flight.speed)

    def rollout_after_contact(self, state):
        """Resolve the outgoing puck with no mallets, without moving the live table."""
        physics = self.shot_sampler.physics
        physics.reset(puck_position=(state['puck_x'], state['puck_y']),
                      puck_velocity=(state['puck_vx'], state['puck_vy']))
        # Use the accelerated probe when available.
        if physics.puck_probe is not None:
            flight = physics.puck_probe(POST_CONTACT_SECONDS)
            return flight.goal, any(name in flight.rail_onsets for name in SIDE_RAILS)
        rail_contacts = puck_contact_partners(physics, self.shot_sampler.puck) & self.rollout_side_rails
        banked = False
        goal = physics.check_goal()
        dt = float(physics.model.opt.timestep)
        # Step the puck-only model until a goal or the time limit.
        for _ in range(int(POST_CONTACT_SECONDS / dt)):
            # Stop at the first goal.
            if goal:
                break
            physics.step()
            new_contacts = puck_contact_partners(physics, self.shot_sampler.puck) & self.rollout_side_rails
            banked |= bool(new_contacts - rail_contacts)
            rail_contacts = new_contacts
            goal = physics.check_goal()
        return goal, banked

    def step(self, action):
        """Act, then end the drill on first contact, a goal or timeout."""
        # A finished feed must be reset first.
        if self._finished:
            raise RuntimeError('Reset the feed before stepping')
        action = np.asarray(action)
        # Require a finite XY action.
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError('Expected a finite XY action')
        accepted = True
        # In play-out, stop commanding the mallet after first contact.
        if not (self.play_out and self.shot_results):
            accepted = self._command(self._action_target(np.clip(action, -1., 1.)))
        reward = 0.
        # Run physics ticks until the decision ends or the drill resolves.
        for _ in range(self.frame_skip):
            self._advance()
            goal = self.physics.check_goal()
            # On first contact, score the hit and roll the puck out alone.
            if not goal and not self.shot_results and self._contact():
                self.shot_counts['contact'] = 1
                result = dict(shot_type=self.shot_metadata['shot_type'], outcome='contact')
                self.shot_results.append(result)
                contact_bonus = self._contact_bonus(result)
                # Without hit shaping, step once more so the impact resolves.
                if self.first_contact_shaping is None:
                    # Resolve the impact tick even when the reward has no hit shaping.
                    self._advance()
                goal_side, banked = self.rollout_after_contact(self.physics.get_state())
                goal_reward = CONCEDE if goal_side == 'robot' else 0.
                # Bank goals earn the bank reward, except for the defense specialist.
                if goal_side == 'opponent' and banked and not self.specialist:
                    goal_reward = BANK_GOAL_REWARD
                result.update(rollout_goal=goal_side, rollout_banked=banked,
                              rollout_goal_reward=goal_reward)
                reward += goal_reward
                # Bank training adds the first-contact hit bonus.
                if not self.specialist:
                    reward += contact_bonus
                goal = self.physics.check_goal()
                # Training ends on contact unless the puck already scored.
                if not self.play_out and not goal:
                    self.outcome = 'contact'
            # Record a goal at either end.
            if goal:
                self.outcome = 'conceded' if goal == 'robot' else 'cleared'
                self.shot_counts[self.outcome] = 1
                # After contact, the isolated rollout supplies the reward.
                # The live result still drives save metrics.
                if goal == 'robot' and not self.shot_results:
                    reward += CONCEDE
            # Time out once the feed's episode length has passed.
            if self.outcome is None and self.physics.data.time >= self.shot_metadata['episode_seconds'] - 1e-10:
                self.outcome = 'timeout'
                self.shot_counts['timeout'] = 1
            # Stop once the drill has an outcome.
            if self.outcome is not None:
                break
        self._finished = self.outcome is not None
        truncated = self.outcome == 'timeout'
        info = self._info(accepted)
        info.update(contacted=bool(self.shot_results), is_success=self.outcome == 'cleared')
        return self._observation(), reward, self._finished and not truncated, truncated, info

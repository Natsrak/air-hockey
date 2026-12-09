# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Full rallies with one external learner action and one frozen PPO opponent."""
import gymnasium as gym
import numpy as np

from .bank_goals import BANK_GOAL_REWARD, SIDE_RAILS, puck_contact_partners
from .corner_starts import CornerStarts, START_TYPES, START_WEIGHTS
from .interception_2d_env import goal_alignment
from .train_ppo import make_env
from .two_mallet_table import TwoMalletTable, slow_serve


HARD_RETURN_SPEED = 1.5
FULL_SPEED_BONUS_AT = 4.


def forward_speed_bonus(velocity, cap):
    """Bonus rising linearly from 1.5 to 4 m/s forward puck speed, up to cap."""
    fraction = (velocity - HARD_RETURN_SPEED) / (FULL_SPEED_BONUS_AT - HARD_RETURN_SPEED)
    return cap * min(1., max(0., fraction))


class StallClock:
    """Require meaningful displacement from an anchor before clearing the clock."""

    def __init__(self, position, tolerance):
        """Anchor at position; moving tolerance metres resets the clock."""
        self.anchor = tuple(position)
        self.tolerance_squared = tolerance ** 2
        self.seconds = 0.

    def update(self, x, y, dt, enabled=True):
        """Advance or reset the stall clock and return the stalled seconds."""
        dx, dy = x - self.anchor[0], y - self.anchor[1]
        # Moved far enough (or disabled): re-anchor; else keep counting.
        if not enabled or dx * dx + dy * dy >= self.tolerance_squared:
            self.anchor = (x, y)
            self.seconds = 0.
        else:
            self.seconds += dt
        return self.seconds


class SelfPlayEnv(gym.Env):
    """Keep the interception checkpoint's eight observations and XY actions."""

    contact_reward = .03
    behind_rate = .05
    midfield_start = .75
    corner_rate = .10
    stall_rate = .10
    terminal_stall_cost = 0.
    aim_cap = .20
    speed_cap = 0.
    rally_seconds = 10.

    def __init__(self, learner, config, opponent, opponent_config):
        """Build two tables, with the learner on the near end and on the far end."""
        self.tables = []
        # One table per learner end.
        for far in (False, True):
            learner_env = make_env(config)
            opponent_env = make_env(opponent_config)
            self.tables.append(self.make_table(far, learner, learner_env, opponent, opponent_env))
        self.action_space = learner_env.action_space
        self.observation_space = learner_env.observation_space
        self.frame_skip = learner_env.frame_skip
        self.episode_index = 0
        self.finished = True

    def make_table(self, far, learner, learner_env, opponent, opponent_env):
        """Seat the learner and opponent on a two-mallet table."""
        # On the far table the learner plays the opponent mallet.
        if far:
            return TwoMalletTable(opponent, opponent_env, opponent_agent=learner,
                                  opponent_env=learner_env)
        return TwoMalletTable(learner, learner_env, opponent_agent=opponent,
                              opponent_env=opponent_env)

    def reset(self, *, seed=None, options=None):
        """Pick the learner's end and server, spawn the puck, and reset rally state."""
        super().reset(seed=seed)
        options = options or {}
        # A four-rally block covers both ends and both serving halves.
        far = bool(options.get('learner_far', self.episode_index % 2))
        serve_far = bool(options.get('serve_far', (self.episode_index // 2) % 2))
        self.episode_index += 1
        self.table = self.tables[far]
        self.physics = self.table.physics
        self.controller = self.table.opponent if far else self.table.robot
        self.body = 'opponent' if far else 'mallet'
        self.learner_score_side = 'opponent' if far else 'robot'
        self.action_name = 'opponent_action' if far else 'robot_action'
        self.table.reset()
        self.spawn(serve_far, options)
        self.puck_stall = StallClock(self.physics.data.body('puck').xpos[:2], .005)
        self.mallet_stall = StallClock(self.physics.data.body(self.body).xpos[:2], .010)
        self.puck_geom = self.physics.model.geom('puck_geom').id
        self.mallet_geom = self.physics.model.geom(f'{self.body}_geom').id
        self.contact_distance = (self.physics.model.geom_size[self.puck_geom, 0]
                                 + self.physics.model.geom_size[self.mallet_geom, 0])
        self.walls = {geom for geom in range(self.physics.model.ngeom)
                      if self.physics.model.geom(geom).name.startswith(('rail_', 'corner_', 'nub_'))}
        model_table = self.physics.model.geom('table')
        self.mid_x, self.mid_y = model_table.pos[:2]
        self.width, self.length = 2 * model_table.size[:2]
        # Target goal mouth in the learner's own frame (mirrored on the far end).
        if far:
            left, right = self.physics.goal_puck_center_bounds('rail_end_neg')
            self.goal_mouth = (2 * self.mid_x - right, 2 * self.mid_x - left)
        else:
            self.goal_mouth = self.physics.goal_puck_center_bounds('rail_end_pos')
        self.contacts = 0
        self.last_hit = None
        self.aim_reward = self.speed_reward = self.goal_reward = 0.
        self.contact_active = self.pending_aim = self.pending_speed = False
        self.finished = False
        return self.observation(), {'learner_far': far, 'serve_far': serve_far}

    def observation(self):
        """Return the learner's 8-value observation in its own frame."""
        puck = self.physics.data.body('puck').xpos[:2]
        return self.controller.observation(puck, float(self.physics.data.time))

    def training_physics(self):
        """Return both tables' physics for training hooks."""
        return tuple(table.physics for table in self.tables)

    def step(self, action):
        """Apply the learner action for frame_skip ticks and report the rally outcome."""
        # Must reset after a rally ends; actions must be finite.
        if self.finished:
            raise RuntimeError('Reset the rally before stepping')
        action = np.asarray(action)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError(f'Expected finite action with shape {self.action_space.shape}')
        reward = 0.
        outcome = None
        # Accumulate reward until the rally ends or the decision is over.
        for _ in range(self.frame_skip):
            change, outcome = self.advance(action)
            reward += change
            if outcome is not None:  # Rally ended mid-decision.
                break
        terminated = outcome in ('scored', 'conceded', 'stall')
        truncated = outcome in ('timeout', 'opponent_stall')
        return self.observation(), reward, terminated, truncated, {
            'outcome': outcome, 'contacts': self.contacts, 'contacted': self.contacts > 0,
            'is_success': outcome == 'scored',
        }

    def spawn(self, serve_far, options):
        """Drift a slow serve from the serving half toward the other end."""
        self.table.set_puck(*slow_serve(self.physics, self.np_random, -1. if serve_far else 1.))

    def stalls(self):
        """Return (learner stall, opponent stall); 2 s still puck or mallet stalls the learner."""
        return max(self.puck_stall.seconds, self.mallet_stall.seconds) >= 2. - 1e-10, False

    def advance(self, action=None):
        """Advance one physics tick. With no action, both policies are frozen."""
        if self.finished:  # Rally already over.
            raise RuntimeError('Reset the rally before stepping')
        state = self.table.step(**{self.action_name: action})
        reward = self.shaping(state)
        scorer = self.table.last_scorer
        outcome = None
        # A goal ends the rally; otherwise check stalls and the time limit.
        if scorer is not None:
            scored = scorer == self.learner_score_side
            outcome = 'scored' if scored else 'conceded'
            self.goal_reward = self.scoring_reward() if scored else -10.
            reward += self.goal_reward
        else:
            learner_stall, opponent_stall = self.stalls()
            # Learner stall is penalized; opponent stall or timeout just truncates.
            if learner_stall:
                outcome = 'stall'
                reward -= self.terminal_stall_cost
            elif opponent_stall:
                outcome = 'opponent_stall'
            elif self.table.steps * self.table.dt >= self.rally_seconds - 1e-10:
                outcome = 'timeout'
        self.finished = outcome is not None
        return reward, outcome

    def scoring_reward(self):
        """Reward for a learner goal."""
        return 10.

    def stall_seconds(self, state, mx, my, corner):
        """Update stall clocks; the mallet clock runs only inside a corner zone."""
        dt = self.table.dt
        puck = self.puck_stall.update(state['puck_x'], state['puck_y'], dt)
        mallet = self.mallet_stall.update(mx, my, dt, enabled=corner > 0.)
        return max(puck, mallet)

    def corner_depth(self, x, y):
        """How deep (0 to 1) a point is in a home-end corner zone."""
        corner_x = max(0., 1. - min(x, self.width - x) / .14)
        corner_y = max(0., 1. - y / .18)
        return min(1., corner_x, corner_y)

    def shaping(self, state):
        """Per-tick shaping: hit rewards minus position costs."""
        return self.hit_shaping(state) - self.position_cost(state)

    def hit_shaping(self, state):
        """Pay contact, aim and speed rewards for the learner's hits."""
        px, py = state['puck_x'], state['puck_y']
        mx, my = state[f'{self.body}_x'], state[f'{self.body}_y']
        reward = 0.
        # The tick after a hit, score its aim and speed.
        if self.pending_aim or self.pending_speed:
            vx, vy = state['puck_vx'], state['puck_vy']
            # Work in the learner's frame.
            if self.controller.side.opposite:
                vx, vy = -vx, -vy
                px_local, py_local = 2 * self.mid_x - px, 2 * self.mid_y - py
            else:
                px_local, py_local = px, py
            aim = 0.
            # Aim reward for a forward shot headed at the goal mouth.
            if self.pending_aim and vy > 0.:
                projected = px_local + (self.length - py_local) * vx / vy
                aim = self.aim_cap * goal_alignment(projected, self.goal_mouth)
            speed = forward_speed_bonus(vy, self.speed_cap) if self.pending_speed else 0.
            self.last_hit = (vy, aim, speed)
            self.aim_reward += aim
            self.speed_reward += speed
            reward += aim + speed
            self.pending_aim = self.pending_speed = False

        contact = wall = False
        # Check whether the puck touches the learner mallet or a wall.
        for hit in self.physics.puck_contacts:
            if hit.dist <= 0. and self.puck_geom in (hit.geom1, hit.geom2):  # Touching the puck.
                other = hit.geom2 if hit.geom1 == self.puck_geom else hit.geom1
                contact |= other == self.mallet_geom
                wall |= other in self.walls
        # New hit: pay contact and score aim/speed next tick; re-arm once separated.
        if contact and not self.contact_active:
            self.contacts += 1
            reward += self.contact_reward
            self.contact_active = True
            self.pending_aim = not wall
            self.pending_speed = self.speed_cap > 0.
        elif (px - mx) ** 2 + (py - my) ** 2 > (self.contact_distance + .002) ** 2:
            self.contact_active = False

        return reward

    def position_cost(self, state):
        """Charge for being behind the puck, near midfield, in a corner, or stalled."""
        py = state['puck_y']
        mx, my = state[f'{self.body}_x'], state[f'{self.body}_y']
        if self.controller.side.opposite:  # Mirror into the learner's frame.
            mx, my, py = self.width - mx, self.length - my, self.length - py
        # Midfield and corner costs rise linearly from the edge of each zone.
        midfield = min(1., max(0., (my / self.mid_y - self.midfield_start) / (1. - self.midfield_start)))
        corner = self.corner_depth(mx, my)
        dt = self.table.dt
        stall_charge = min(dt, max(0., self.stall_seconds(state, mx, my, corner) - 1.))
        return (self.behind_rate * dt * (py < self.mid_y and py < my)
                + dt * (.10 * midfield + self.corner_rate * corner) + self.stall_rate * stall_charge)

    def close(self):
        """Close every controller env and table."""
        # Close both tables and their controllers' envs.
        for table in self.tables:
            for controller in table.controllers:
                controller.env.close()
            table.physics.close()


class CornerSelfPlayEnv(SelfPlayEnv):
    """Task 185 rallies with mixed corner starts and mallet-only stalls."""

    contact_reward = 0.
    behind_rate = .10
    midfield_start = 2. / 3.
    corner_rate = .50
    stall_rate = .50
    terminal_stall_cost = 7.

    def __init__(self, learner, config, opponent, opponent_config):
        """Add a corner-start sampler for each learner end."""
        super().__init__(learner, config, opponent, opponent_config)
        self.start_samplers = [CornerStarts(table.physics, controller.side)
                               for table, controller in zip(self.tables, (self.tables[0].robot,
                                                                          self.tables[1].opponent))]

    def spawn(self, serve_far, options):
        """Place the puck with a sampled corner or serve start."""
        sampler = self.start_samplers[self.controller.side.opposite]
        position, velocity, self.start_kind = sampler.sample(
            self.np_random, serve_far, kind=options.get('start'),
            right=options.get('corner_right'), band=options.get('speed_band'))
        self.table.set_puck(position, velocity)

    def reset(self, *, seed=None, options=None):
        """Reset and start a stall clock for the opponent mallet."""
        observation, info = super().reset(seed=seed, options=options)
        self.other_body = 'mallet' if info['learner_far'] else 'opponent'
        self.opponent_stall = StallClock(self.physics.data.body(self.other_body).xpos[:2], .010)
        return observation, dict(info, start=self.start_kind)

    def stalls(self):
        """Either mallet stuck 2 s in a corner stalls; the puck is not timed."""
        return (self.mallet_stall.seconds >= 2. - 1e-10,
                self.opponent_stall.seconds >= 2. - 1e-10)

    def stall_seconds(self, state, mx, my, corner):
        """Update both mallets' corner stall clocks; return the learner's."""
        ox, oy = state[f'{self.other_body}_x'], state[f'{self.other_body}_y']
        opponent_y = oy if self.controller.side.opposite else self.length - oy
        opponent_corner = self.corner_depth(ox, opponent_y) > 0.
        self.opponent_stall.update(ox, oy, self.table.dt, enabled=opponent_corner)
        return self.mallet_stall.update(mx, my, self.table.dt, enabled=corner > 0.)


class AttackSelfPlayEnv(SelfPlayEnv):
    """Campaign 4 rallies with goals and per-hit reward for aim and forward speed."""

    contact_reward = 0.
    aim_cap = 2.
    speed_cap = 3.
    rally_seconds = 15.
    start_types = ('serve',)

    def reset(self, *, seed=None, options=None):
        """Reset, allowing only this campaign's start types."""
        if (options or {}).get('start') not in (None, *self.start_types):  # Unsupported start type.
            raise ValueError('Campaign 4 self-play uses wide serves only')
        obs, info = super().reset(seed=seed, options=options)
        return obs, dict(info, start='serve')

    def position_cost(self, state):
        """No position costs in attack self-play."""
        return 0.

    def stalls(self):
        """Stalls never end attack rallies."""
        return False, False


class Campaign5SelfPlayEnv(AttackSelfPlayEnv):
    """Mirror serves and reward bank goals by the learner."""

    def __init__(self, learner, config, opponent, opponent_config, *, varied_starts=False):
        """Optionally add corner-start samplers for varied starts."""
        super().__init__(learner, config, opponent, opponent_config)
        self.varied_starts = varied_starts
        if varied_starts:  # Allow every start type.
            self.start_types = START_TYPES
            self.start_samplers = (
                CornerStarts(self.tables[0].physics, self.tables[0].robot.side),
                CornerStarts(self.tables[1].physics, self.tables[1].opponent.side),
            )

    def reset(self, *, seed=None, options=None):
        """Reset and clear bank-shot tracking."""
        obs, info = super().reset(seed=seed, options=options)
        self.side_rails = {self.physics.model.geom(name).id for name in SIDE_RAILS}
        other = 'mallet' if info['learner_far'] else 'opponent'
        self.other_mallet_geom = self.physics.model.geom(f'{other}_geom').id
        self.rail_contacts = set()
        self.learner_touched = self.learner_banked = False
        return obs, dict(info, start=self.start_kind)

    def shaping(self, state):
        """Base shaping plus tracking whether the learner's shot has banked."""
        contacts_before = self.contacts
        reward = super().shaping(state)
        partners = puck_contact_partners(self.physics, self.puck_geom)
        rails = partners & self.side_rails
        # Opponent touch clears; learner hit starts a shot; new rail hits mark a bank.
        if self.other_mallet_geom in partners:
            self.learner_touched = self.learner_banked = False
        elif self.contacts > contacts_before:
            self.learner_touched, self.learner_banked = True, False
        elif self.learner_touched and self.mallet_geom not in partners:
            self.learner_banked |= bool(rails - self.rail_contacts)
        self.rail_contacts = rails
        return reward

    def scoring_reward(self):
        """Bank goals earn the larger bank reward."""
        return BANK_GOAL_REWARD if self.learner_banked else super().scoring_reward()

    def spawn(self, serve_far, options):
        """Place the puck with a mirrored serve or a sampled corner start."""
        self.start_kind = options.get('start')
        if self.start_kind is None:  # Sample a start type if none was given.
            self.start_kind = (str(self.np_random.choice(START_TYPES, p=START_WEIGHTS))
                               if self.varied_starts else 'serve')
        # Non-serve starts come from the corner sampler.
        if self.start_kind != 'serve':
            sampler = self.start_samplers[self.controller.side.opposite]
            position, velocity, _ = sampler.sample(
                self.np_random, serve_far, kind=self.start_kind,
                right=options.get('corner_right'), band=options.get('speed_band'))
            self.table.set_puck(position, velocity)
            return
        position, velocity = slow_serve(self.physics, self.np_random, 1.)
        if self.varied_starts:  # Faster serves, 1 to 4x.
            velocity *= self.np_random.uniform(1., 4.)
        if serve_far:  # Mirror the serve through the table center.
            center = self.physics.model.geom('table').pos[:2]
            position, velocity = 2. * center - position, -velocity
        self.table.set_puck(position, velocity)

# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Goal-bound releases and setup-to-shot rewards for Task 533 transfer."""

import math
from time import perf_counter

import mujoco
import numpy as np

from decision_making.physics.air_hockey_physics import AirHockeyPhysics
from .human_scripted_mallet import stroke_for
from .scripted_curriculum import BankCurriculumEnv, ShotFlight


ARMS = ('control', 'hard_shot', 'setup_then_shot')
SPEED_START = 1.5
SPEED_FULL = 4.
HARD_CAP = 5.
SETUP_BONUS = 2.
SETUP_WINDOW = 1.5
SETUP_INCOMING = .60
SETUP_OUTGOING = .35
SETUP_SHOT_SPEED = 2.


class OffensivePossession:
    """Track opportunities and pay only for completed offensive releases."""

    def __init__(self):
        self.setup = None
        self.shot_paid = self.setup_paid = False
        self.releases = []

    def update(self, now, *, on_own_half, opponent_contact):
        if opponent_contact:
            self.shot_paid = self.setup_paid = False
        if (opponent_contact or not on_own_half
                or (self.setup is not None and now - self.setup['time'] > SETUP_WINDOW + 1e-10)):
            self.setup = None

    def release(self, now, position, incoming, speed, shot_kind, *, reachable, arm):
        reward = 0.
        if shot_kind is not None:
            hard = speed >= SETUP_SHOT_SPEED
            setup = self.setup if hard else None
            if arm != 'control' and not self.shot_paid:
                reward = HARD_CAP * min(1., (speed - SPEED_START) / (SPEED_FULL - SPEED_START))
                self.shot_paid = True
            if setup is not None:
                self.setup = None
                if arm == 'setup_then_shot' and not self.setup_paid:
                    reward += SETUP_BONUS
                    self.setup_paid = True
            self.releases.append(dict(time=now, position=position, speed=speed, kind=shot_kind,
                                      setup=setup, reward=reward))
        elif reachable and incoming >= SETUP_INCOMING and speed <= min(SETUP_OUTGOING, incoming / 2):
            self.setup = dict(time=now, position=position, incoming_speed=incoming, release_speed=speed)
        return reward


class GoalForecast:
    """Classify an undefended shot using the same puck, walls, and goals as the rally."""

    def __init__(self, model_path):
        self.physics = AirHockeyPhysics(model_path)
        geometry = self.physics.model.geom('mallet_geom')
        self.physics.model.geom_contype[geometry.id] = 0
        self.physics.model.geom_conaffinity[geometry.id] = 0
        self.calls = 0
        self.seconds = 0.

    def classify(self, position, velocity, side):
        physics = self.physics
        start = perf_counter()
        self.calls += 1
        try:
            physics.reset(puck_position=position, puck_velocity=velocity)
            goal = 'robot' if side.opposite else 'opponent'
            features = ShotFlight(physics, side, defense_y=0.)
            puck = physics.data.body('puck')
            dt = float(physics.model.opt.timestep)
            for _ in range(round(3. / dt)):
                mujoco.mj_step(physics.model, physics.data)
                features.step(puck.xpos[:2], puck.cvel[3:5])
                if physics.check_goal() == goal:
                    if not features.hits:
                        return 'direct'
                    if len(features.hits) == 1:
                        rail = features.hits[0][0]
                        if rail == 'rail_left_straight':
                            return 'left_bank'
                        if rail == 'rail_right_straight':
                            return 'right_bank'
                    return 'other_bank'
                if side.velocity(puck.cvel[3:5])[1] <= 0.:
                    break
            return None
        finally:
            self.seconds += perf_counter() - start

    def close(self):
        self.physics.close()


def training_start(seed, episode):
    """One stationary and one moving start per eight scheduled rallies."""

    block, slot = divmod(episode, 8)
    rng = np.random.default_rng(np.random.SeedSequence([seed, block, 1]))
    even, odd = (2 * rng.integers(4), 2 * rng.integers(4) + 1)
    stationary, moving = (even, odd) if block % 2 == 0 else (odd, even)
    kind = 'stationary' if slot == stationary else 'moving' if slot == moving else None
    reset_seed = int(np.random.SeedSequence([seed, episode, 2]).generate_state(1)[0])
    return reset_seed, kind


class OffenseCurriculumEnv(BankCurriculumEnv):
    possession_starts = True

    def __init__(self, agent, config, catalog, *, training_steps=None, arm='control',
                 forward_speed_cap=None):
        if arm not in ARMS:
            raise ValueError(f'Unknown offense reward arm: {arm}')
        if forward_speed_cap is not None and (arm != 'control'
                                              or not math.isfinite(forward_speed_cap)
                                              or forward_speed_cap <= 0.):
            raise ValueError('A forward speed cap must be positive and use the original reward')
        super().__init__(agent, config, catalog, training_steps=training_steps)
        self.arm = arm
        self.training_seed = config['seed']
        if arm != 'control':
            self.speed_cap = 0.
        elif forward_speed_cap is not None:
            self.speed_cap = forward_speed_cap
        self.forecast = (GoalForecast(self.tables[0].physics.model_path)
                         if arm != 'control' or training_steps is None else None)

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        if self.training_steps is not None and self.possession_starts:
            seed, kind = training_start(self.training_seed, self.episode_index)
            if kind:
                options['learner_possession'] = kind
        result = super().reset(seed=seed, options=options)
        self.offense = OffensivePossession()
        self.incoming_speed = None
        return result

    def spawn(self, serve_far, options):
        kind = options.get('learner_possession')
        if kind is None:
            super().spawn(serve_far, options)
            return

        self.set_script_side(options)
        side = self.controller.side
        bounds = self.controller.env.bounds
        mallet = self.controller.motion.state()[0]
        puck_radius = self.physics.model.geom('puck_geom').size[0]
        mallet_radius = self.physics.model.geom(f'{self.body}_geom').size[0]
        clearance = float(puck_radius + mallet_radius + .02)
        low = np.maximum(bounds[:, 0], (mallet[0] - .12, mallet[1] + clearance))
        high = np.minimum(bounds[:, 1], (mallet[0] + .12, mallet[1] + .26))
        if np.any(high <= low):
            raise ValueError('The checkpoint workspace has no clear possession start')
        position = self.np_random.uniform(low, high)
        velocity = np.zeros(2)
        if kind == 'moving':
            angle = self.np_random.uniform(-.7, .7)
            velocity = self.np_random.uniform(.15, .30) * np.array([math.sin(angle), -math.cos(angle)])
        self.script.configure(stroke_for(self.phase, 'direct'), 'direct', self.script.side.center[0],
                              self.physics, None, rng=self.np_random, phase=self.phase)
        self.table.set_puck(side.position(position), side.velocity(velocity))
        self.first_shot_speed = 0.
        self.start_kind = self.shot = 'possession_' + kind

    def advance(self, action=None):
        if self.forecast is None:
            return super().advance(action)
        puck = self.physics.data.body('puck')
        previous_speed = float(np.linalg.norm(puck.cvel[3:5]))
        was_touching = self.learner_pending
        contacts = self.contacts
        reward, outcome = super().advance(action)
        side = self.controller.side
        position = side.position(puck.xpos[:2])
        on_own_half = 0. <= position[1] < self.mid_y
        self.offense.update(float(self.physics.data.time), on_own_half=on_own_half,
                            opponent_contact=self.script_contact)
        if self.script_contact:
            self.incoming_speed = None
        elif self.contacts > contacts:
            self.incoming_speed = previous_speed
        elif was_touching and not self.learner_pending and self.incoming_speed is not None:
            velocity = side.velocity(puck.cvel[3:5])
            speed = float(np.linalg.norm(velocity))
            kind = None
            if speed > SPEED_START and velocity[1] > 0.:
                kind = self.forecast.classify(puck.xpos[:2], puck.cvel[3:5], side)
            bounds = self.controller.env.bounds
            nearest = np.clip(position, *bounds.T)
            reachable = on_own_half and np.linalg.norm(nearest - position) <= self.contact_distance
            reward += self.offense.release(float(self.physics.data.time), position.tolist(),
                                           self.incoming_speed, speed, kind,
                                           reachable=reachable, arm=self.arm)
            self.incoming_speed = None
        return reward, outcome

    def close(self):
        if self.forecast is not None:
            self.forecast.close()
        super().close()

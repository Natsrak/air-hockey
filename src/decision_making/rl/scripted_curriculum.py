# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Physical scripted opponents for the Campaign 3.2 checkpoint interface."""

from dataclasses import asdict, dataclass

import numpy as np

from decision_making.physics.gantry_motion import CubicGantry2D
from .self_play_env import CornerSelfPlayEnv
from .two_mallet_table import PolicyMallet, TwoMalletTable


SHOTS = ('direct', 'left_bank', 'right_bank')
MIXTURES = ((1., 0., 0.), (1., 0., 0.), (.50, .25, .25), (.20, .40, .40))
BANK_MIXTURES = ((.25, .375, .375),) * 4


@dataclass(frozen=True)
class Stroke:
    speed: float
    acceleration: float
    backswing: float
    bank_scale: float = 1.

    def as_dict(self):
        return asdict(self)


def heading(puck, goal_x, width, length, radius, shot, bank_scale):
    if shot == 'direct':
        dx = goal_x - puck[0]
    else:
        wall = radius if shot == 'left_bank' else width - radius
        dx = wall - puck[0] + bank_scale * (wall - goal_x)
    vector = np.array((dx, length - puck[1]))
    return vector / np.linalg.norm(vector)


class ScriptedMallet(PolicyMallet):
    """Line up behind the puck, deliver a constrained stroke, then recover."""

    def reset(self):
        position = super().reset()
        self.enabled = False
        self.mode = 'park'
        return position

    def configure(self, stroke, shot, goal_x, physics, opening, *, rng=None, phase=0):
        self.enabled, self.shot, self.goal_x = True, shot, goal_x
        self.physics, self.stroke = physics, stroke
        self.width, self.length = 2 * physics.model.geom('table').size[:2]
        self.radius = float(physics.model.geom('puck_geom').size[0])
        self.gap = self.radius + float(physics.model.geom('mallet_geom').size[0])
        self.configure_stroke(opening, rng, phase)

    def configure_stroke(self, opening, rng, phase):
        stroke = self.stroke
        self.motion = CubicGantry2D(self.env.bounds, stroke.speed, stroke.acceleration,
                                    stroke.acceleration, stroke.acceleration)
        self.initial_position = self.targets(opening)[0]
        self.motion.reset(self.initial_position)
        self.mode = 'opening'

    def targets(self, puck):
        direction = heading(puck, self.goal_x, self.width, self.length,
                            self.radius, self.shot, self.stroke.bank_scale)
        low, high = self.env.bounds.T
        if np.any((puck < low) | (puck > high)):
            puck = np.clip(puck, low, high)
        targets = []
        for vector, distance in ((-direction, self.gap + self.stroke.backswing), (direction, .13)):
            for axis, speed in enumerate(vector):
                if speed:
                    boundary = high[axis] if speed > 0. else low[axis]
                    distance = min(distance, (boundary - puck[axis]) / speed)
            targets.append(np.clip(puck + vector * distance, low, high))
        return targets

    def command(self, puck, timestamp, action=None):
        if not self.enabled:
            return
        puck = self.side.position(puck)
        if self.mode == 'opening':
            self.motion.command(self.targets(puck)[1])
            self.mode = 'strike'
            return
        if self.mode == 'strike' and self.motion.remaining > 0.:
            return
        velocity = self.side.velocity(self.physics.data.body('puck').cvel[3:5])
        park = self.env._center()
        if puck[1] >= self.length / 2.:
            self.mode = 'park'
            self.motion.command(park)
        elif velocity[1] < -.18 and puck[1] > park[1] and self.mode != 'line_up':
            span = self.width - 2 * self.radius
            crossing = puck[0] + velocity[0] * (park[1] - puck[1]) / velocity[1]
            folded = (crossing - self.radius) % (2 * span)
            park[0] = self.radius + min(folded, 2 * span - folded)
            self.motion.command(np.clip(park, *self.motion.bounds.T))
        else:
            behind, forward = self.targets(puck)
            planned, _ = self.motion.state()
            if np.linalg.norm(planned - behind) < .018:
                if self.motion.command(forward):
                    self.mode = 'strike'
            elif self.motion.command(behind):
                self.mode = 'line_up'


class ShotFlight:
    """Record actual rail-contact onsets, not the selected shot label."""

    def __init__(self, physics, side, defense_y, *, require_early_bank=True):
        self.physics, self.side = physics, side
        self.defense_y = defense_y
        self.midfield = float(physics.model.geom('table').pos[1])
        self.puck = physics.model.geom('puck_geom').id
        model = physics.model
        self.rails = {index: model.geom(index).name for index in range(model.ngeom)
                      if model.geom(index).name.startswith(('rail_', 'corner_', 'nub_'))}
        self.previous = set()
        self.hits = []
        self.rebound_speeds = []
        self.arrival_speed = None
        self.require_early_bank = require_early_bank

    def step(self, position, velocity):
        _, y = self.side.position(position)
        active = set()
        for hit in self.physics.data.contact:
            if hit.dist <= 0. and self.puck in (hit.geom1, hit.geom2):
                other = hit.geom2 if hit.geom1 == self.puck else hit.geom1
                if other in self.rails:
                    active.add(other)
        for index in sorted(active - self.previous):
            name = self.rails[index]
            if self.side.opposite and name in ('rail_left_straight', 'rail_right_straight'):
                name = 'rail_right_straight' if name == 'rail_left_straight' else 'rail_left_straight'
            self.hits.append((name, float(y)))
        if self.previous and not active:
            self.rebound_speeds.append(float(np.linalg.norm(velocity)))
        self.previous = active
        if self.arrival_speed is None and y >= 2 * self.midfield - self.defense_y:
            self.arrival_speed = float(np.linalg.norm(velocity))

    def early_bank(self, shot):
        expected = 'rail_left_straight' if shot == 'left_bank' else 'rail_right_straight'
        return bool(self.hits) and self.hits[0][0] == expected and self.hits[0][1] < self.midfield

    def matches(self, shot, *, rail_contacts=1, complete=True):
        rails = ('rail_left_straight', 'rail_right_straight')
        first = int(shot == 'right_bank')
        expected = [] if shot == 'direct' else [rails[(first + i) % 2] for i in range(rail_contacts)]
        observed = [rail for rail, _ in self.hits]
        if self.require_early_bank and self.hits and self.hits[0][1] >= self.midfield:
            return False
        return observed == (expected if complete else expected[:len(observed)])


class ScriptedRallyEnv(CornerSelfPlayEnv):
    stall_rate = 0.
    terminal_stall_cost = 0.
    mixtures = MIXTURES
    require_early_bank = True

    def __init__(self, agent, config, catalog=None, *, training_steps=None, opponent='gantry',
                 attack_observer=None):
        if opponent in ('human', 'aggressive_human', 'bank_opening_human'):
            from .human_scripted_mallet import AggressiveHumanMallet, BankOpeningHumanMallet, HumanMallet
            self.script_controller = {'human': HumanMallet, 'aggressive_human': AggressiveHumanMallet,
                                      'bank_opening_human': BankOpeningHumanMallet}[opponent]
        elif opponent == 'gantry':
            self.script_controller = ScriptedMallet
        else:
            raise ValueError(f'Unknown scripted opponent: {opponent}')
        self.catalog = catalog
        self.attack_observer = attack_observer
        self.training_steps = training_steps
        self.transitions = 0
        self.phase = 0
        super().__init__(agent, config, self, config)
        model = self.tables[0].physics.model
        self.mallet_collision = {
            model.geom(name).id: (int(model.geom(name).contype[0]), int(model.geom(name).conaffinity[0]))
            for name in ('mallet_geom', 'opponent_geom')
        }

    def make_table(self, far, learner, learner_env, opponent, opponent_env):
        if far:
            return TwoMalletTable(opponent, opponent_env, opponent_agent=learner,
                                  opponent_env=learner_env, near_controller=self.script_controller)
        return TwoMalletTable(learner, learner_env, opponent_agent=opponent,
                              opponent_env=opponent_env, far_controller=self.script_controller)

    def set_phase(self, phase):
        self.phase = phase

    def reset(self, *, seed=None, options=None):
        if self.training_steps is not None:
            self.phase = min(3, 4 * self.transitions // self.training_steps)
        self.live_phase = self.phase
        self.outgoing = []
        self.outgoing_forward = []
        self.first_shot_speed = None
        self.opening_hit = False
        self.script_contact = False
        self.learner_hit = False
        self.learner_pending = False
        observation, info = super().reset(seed=seed, options=options)
        self.flight = ShotFlight(self.physics, self.script.side, self.controller.env.defense_y,
                                 require_early_bank=self.require_early_bank)
        if self.attack_observer is not None:
            self.attack_observer.reset(self.script.side, self.table.dt)
        return observation, dict(info, shot=self.shot, curriculum_phase=self.live_phase)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        self.transitions += 1
        if (self.training_steps is not None and self.transitions < self.training_steps
                and self.transitions % (self.training_steps // 4) == 0
                and not (terminated or truncated)):
            self.finished = truncated = True
            info['outcome'] = 'curriculum_boundary'
        info['curriculum_phase'] = self.live_phase
        return obs, reward, terminated, truncated, info

    def set_script_side(self, options):
        self.script = self.table.robot if self.controller.side.opposite else self.table.opponent
        self.defender_geom = self.physics.model.geom(f'{self.body}_geom').id
        self.script_geom = self.physics.model.geom(
            'mallet_geom' if self.controller.side.opposite else 'opponent_geom').id
        for geom, enabled in ((self.script_geom, 'feed' not in options),
                              (self.defender_geom, options.get('defender', True))):
            types = self.mallet_collision[geom] if enabled else (0, 0)
            self.physics.model.geom_contype[geom], self.physics.model.geom_conaffinity[geom] = types

    def spawn(self, serve_far, options):
        self.set_script_side(options)
        if 'feed' in options:
            position, velocity = options['feed']
            self.shot = options['shot']
            self.start_kind = 'controlled_feed'
            self.first_shot_speed = float(np.linalg.norm(velocity))
            self.table.set_puck(self.script.side.position(position), self.script.side.velocity(velocity))
            return

        self.shot = options.get('shot') or self.np_random.choice(SHOTS, p=self.mixtures[self.phase])
        if 'stroke' in options:
            profile, puck, goal = options['stroke'], options['opening'], options['goal_x']
        else:
            population = self.catalog[self.phase][self.shot][str(int(self.controller.side.opposite))]
            row = population[int(self.np_random.integers(len(population)))]
            profile, puck, goal = Stroke(**row['stroke']), row['opening'], row['goal_x']
        # Catalog selection and physical swing variation use independent draws.
        stroke_rng = (np.random.default_rng(options['stroke_seed'])
                      if 'stroke_seed' in options else self.np_random)
        self.script.configure(profile, self.shot, goal, self.physics, np.asarray(puck),
                              rng=stroke_rng, phase=self.phase)
        shooter = self.script.side.position(self.script.initial_position)
        learner = self.controller.side.position(self.controller.motion.state()[0])
        near, far = (shooter, learner) if self.controller.side.opposite else (learner, shooter)
        position = self.script.side.position(puck)
        self.physics.reset(puck_position=position, mallet_position=near, opponent_position=far)
        self.table.set_puck(position)
        self.start_kind = 'scripted_possession'

    @staticmethod
    def opening_position(rng, shot):
        if shot == 'direct':
            x = rng.uniform(.22, .43)
        else:
            x = rng.uniform(.135, .175)
            if shot == 'right_bank':
                x = .6564 - x
        return x, rng.uniform(.30, .35)

    def advance(self, action=None):
        reward, outcome = super().advance(action)
        position = self.physics.data.body('puck').xpos[:2]
        velocity = self.physics.data.body('puck').cvel[3:5]
        contacts = set()
        for hit in self.physics.data.contact:
            if hit.dist <= 0. and self.puck_geom in (hit.geom1, hit.geom2):
                contacts.add(hit.geom2 if hit.geom1 == self.puck_geom else hit.geom1)
        learner_contact = self.defender_geom in contacts
        script_contact = self.script_geom in contacts
        released = self.script_contact and not script_contact
        if self.attack_observer is not None:
            self.attack_observer.record(position, velocity, released, self.first_shot_speed is not None)
        if released and hasattr(self.script, 'puck_released'):
            self.script.puck_released(float(self.physics.data.time))
        self.script_contact = script_contact
        if self.first_shot_speed is None:
            if script_contact:
                self.opening_hit = True
            elif self.opening_hit:
                self.first_shot_speed = float(np.linalg.norm(velocity))
        if self.learner_pending and not learner_contact:
            forward = float(self.controller.side.velocity(velocity)[1])
            if forward > 0.:
                self.outgoing.append(float(np.linalg.norm(velocity)))
                self.outgoing_forward.append(forward)
            self.learner_pending = False
        if learner_contact:
            self.learner_hit = self.learner_pending = True
        if not self.learner_hit and self.first_shot_speed is not None:
            self.flight.step(position, velocity)
        return reward, outcome


class BankCurriculumEnv(ScriptedRallyEnv):
    """Campaign 4 learner rewards and human-driven bank openings."""

    aim_cap = 2.
    speed_cap = 3.
    rally_seconds = 15.
    mixtures = BANK_MIXTURES

    def __init__(self, agent, config, catalog=None, *, training_steps=None):
        super().__init__(agent, config, catalog, training_steps=training_steps, opponent='bank_opening_human')

    def stalls(self):
        return False, False

    def position_cost(self, state):
        return 0.

    def reset(self, *, seed=None, options=None):
        observation, info = super().reset(seed=seed, options=options)
        self.followup_shots = []
        self.followup_flight = None
        return observation, info

    def advance(self, action=None):
        opening_released = self.first_shot_speed is not None
        contact_before = self.script_contact
        learner_contacts_before = self.contacts
        reward, outcome = super().advance(action)
        if self.followup_flight is not None:
            if self.script_contact or self.contacts > learner_contacts_before:
                self.followup_flight = None
        if opening_released and contact_before and not self.script_contact:
            puck = self.physics.data.body('puck')
            if self.script.side.velocity(puck.cvel[3:5])[1] > 0.:
                self.followup_flight = ShotFlight(self.physics, self.script.side, self.controller.env.defense_y)
                self.followup_shots.append(dict(planned_shot=self.script.shot,
                                                launch_speed=float(np.linalg.norm(puck.cvel[3:5])),
                                                arrival_speed=None, rails=self.followup_flight.hits))
        if self.followup_flight is not None:
            puck = self.physics.data.body('puck')
            self.followup_flight.step(puck.xpos[:2], puck.cvel[3:5])
            self.followup_shots[-1]['arrival_speed'] = self.followup_flight.arrival_speed
        return reward, outcome


def campaign_environment(agent, config, spec, catalog, *, training_steps=None):
    if spec.get('rules') == 'campaign4_full_rail':
        from .full_rail_curriculum import FullRailCurriculumEnv
        return FullRailCurriculumEnv(agent, config, catalog, training_steps=training_steps,
                                     forward_speed_cap=spec.get('forward_speed_cap'),
                                     require_early_bank=spec.get('require_early_bank', False))
    if spec.get('rules') == 'campaign4_offense':
        from .offense_curriculum import OffenseCurriculumEnv
        return OffenseCurriculumEnv(agent, config, catalog, training_steps=training_steps,
                                    arm=spec.get('offense_arm', 'control'),
                                    forward_speed_cap=spec.get('forward_speed_cap'))
    if spec.get('rules') == 'campaign4_banks':
        return BankCurriculumEnv(agent, config, catalog, training_steps=training_steps)
    return ScriptedRallyEnv(agent, config, catalog, training_steps=training_steps,
                           opponent=spec.get('opponent', 'gantry'))

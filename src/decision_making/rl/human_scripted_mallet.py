# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""A delayed, force-driven scripted mallet for a repeatable human-style opponent."""

from collections import deque
from dataclasses import replace
import math

import numpy as np

from .scripted_curriculum import MIXTURES, SHOTS, ScriptedMallet, Stroke

REACTION_SECONDS = (.08, .17)
WINDUP_HOLD_SECONDS = (.02, .065)
AIM_ERROR_METRES = .004
HAND_DRAG = .20
DIRECT_STROKES = (Stroke(.35, 5., .05), Stroke(.7, 9., .10), Stroke(1.4, 16., .14),
                  Stroke(2.5, 25., .18))
# These scales seed shots from new positions. Scheduled openings have individually
# calibrated angles in the manifest.
BANK_STROKES = (None, None, Stroke(2.5, 25., .18, 4.), Stroke(5.5, 75., .20, 4.))


def stroke_for(phase, shot):
    """Return the stroke profile for this difficulty and shot type."""
    return (DIRECT_STROKES if shot == 'direct' else BANK_STROKES)[phase]


class HumanMallet(ScriptedMallet):
    """Aim from delayed observations and apply planar force through contact."""

    opening_aim_error = AIM_ERROR_METRES
    opening_position_gain = None

    def bind_force_drive(self, physics, body):
        """Drive this mallet body by applied force instead of its position servos."""
        model = physics.model
        self.drive_data = physics.data
        self.drive_dofs = [model.joint(f'{body}_{axis}').dofadr[0] for axis in ('x', 'y')]
        self.drive_qpos = [model.joint(f'{body}_{axis}').qposadr[0] for axis in ('x', 'y')]
        self.mass = float(model.body(body).mass[0])
        model.dof_damping[self.drive_dofs] = HAND_DRAG
        # Zero both position servos so only the applied force moves the mallet.
        for axis in ('x', 'y'):
            servo = model.actuator(f'{body}_{axis}_target')
            servo.gainprm[:] = 0.
            servo.biasprm[:] = 0.

    def configure_stroke(self, opening, rng, phase):
        """Draw reaction delay, windup hold and aim error, and set the starting pose."""
        self.rng, self.phase = rng, phase
        self.delay = rng.uniform(*REACTION_SECONDS)
        self.windup_hold = rng.uniform(*WINDUP_HOLD_SECONDS)
        self.samples = deque()
        self.aim_center = self.goal_x
        self.goal_x += rng.uniform(-self.opening_aim_error, self.opening_aim_error)
        # No opening: start at home and wait for the puck.
        if opening is None:
            self.initial_position = self.drive_target = self.env._center()
            self.mode = 'wait'
            self.ready_at = None
            self.swing_until = 0.
            return
        behind, forward = self.targets(opening)
        swing = forward - behind
        self.initial_position = behind + swing * (
            .35 * self.stroke.backswing / max(float(np.linalg.norm(swing)), 1e-9))
        self.drive_target = self.initial_position
        self.mode = 'wait'
        self.ready_at = None
        self.swing_until = 0.

    def position(self):
        """Mallet position in this player's frame."""
        return self.side.position(self.drive_data.qpos[self.drive_qpos])

    def command(self, puck, timestamp, action=None):
        """Buffer puck sightings and respond to the one from a reaction delay ago."""
        # Do nothing while disabled.
        if not self.enabled:
            return
        self.samples.append((timestamp, self.side.position(puck),
                             self.side.velocity(self.physics.data.body('puck').cvel[3:5])))
        cutoff = timestamp - self.delay
        # Wait until a sighting is old enough.
        if self.samples[0][0] > cutoff:
            return
        # Drop sightings older than the delay, keeping one before it.
        while len(self.samples) > 1 and self.samples[1][0] <= cutoff:
            self.samples.popleft()
        _, delayed_puck, delayed_velocity = self.samples[0]
        self.respond(delayed_puck, delayed_velocity, timestamp)

    def respond(self, puck, velocity, timestamp):
        """Choose recover, guard, windup or swing from the delayed puck state."""
        position = self.position()
        # Finish a swing before reconsidering.
        if self.mode == 'swing' and timestamp < self.swing_until:
            return

        home = self.env._center()
        # Recover home when the puck is away or a swing just ended; guard an incoming puck; otherwise attack.
        if puck[1] >= self.length / 2. or self.mode == 'swing':
            self.mode = 'recover'
            self.drive_target = home
            self.ready_at = None
        elif velocity[1] < -.18 and puck[1] > home[1]:
            self.mode = 'guard'
            self.ready_at = None
            distance = min(.30, float(puck[1] - home[1]))
            span = self.width - 2 * self.radius
            crossing = puck[0] + velocity[0] * distance / -velocity[1]
            folded = (crossing - self.radius) % (2 * span)
            home[0] = self.radius + min(folded, 2 * span - folded)
            self.drive_target = home
        else:
            # Pick a fresh shot after recovering or guarding.
            if self.mode in ('recover', 'guard'):
                self.shot = self.rng.choice(SHOTS, p=MIXTURES[self.phase])
                self.stroke = stroke_for(self.phase, self.shot)
                self.goal_x = self.aim_center + self.rng.uniform(-.02, .02)
                self.windup_hold = self.rng.uniform(*WINDUP_HOLD_SECONDS)
            self.mode = 'windup'
            behind, forward = self.targets(puck)
            self.drive_target = behind
            # Swing once settled behind the puck and the windup hold has passed.
            if np.linalg.norm(position - behind) > .012:
                self.ready_at = None
            elif self.ready_at is None:
                self.ready_at = timestamp + self.windup_hold
            elif timestamp >= self.ready_at:
                self.mode = 'swing'
                self.ready_at = None
                self.drive_target = forward
                travel = float(np.linalg.norm(forward - position))
                self.swing_until = (timestamp + travel / self.stroke.speed
                                    + 2 * math.sqrt(travel / self.stroke.acceleration) + .04)
        self.drive_target = np.clip(self.drive_target, *self.env.bounds.T)

    def advance(self, dt):
        """Apply a force that tracks the drive target within the stroke's limits."""
        # Disabled: apply no force.
        if not self.enabled:
            self.drive_data.qfrc_applied[self.drive_dofs] = 0.
            return None
        offset = self.drive_target - self.position()
        velocity = self.side.velocity(self.drive_data.qvel[self.drive_dofs])
        distance = float(np.linalg.norm(offset))
        desired_speed = min(self.stroke.speed, math.sqrt(2 * self.stroke.acceleration * distance))
        # Optionally slow the approach while setting up the opening.
        if self.opening_position_gain is not None and self.mode in ('wait', 'windup'):
            desired_speed = min(desired_speed, self.opening_position_gain * distance)
        desired_velocity = offset * (desired_speed / max(distance, 1e-9))
        force = self.mass * (desired_velocity - velocity) / .035 + HAND_DRAG * velocity
        limit = self.mass * self.stroke.acceleration
        norm = float(np.linalg.norm(force))
        self.drive_data.qfrc_applied[self.drive_dofs] = self.side.velocity(force * min(1., limit / max(norm, 1e-9)))
        return None


class AggressiveHumanMallet(HumanMallet):
    """Settle the opening aim and take quick follow-up swings from possession."""

    opening_aim_error = .0005
    opening_position_tolerance = .0015
    opening_velocity_tolerance = .025

    def configure_stroke(self, opening, rng, phase):
        """Also track whether the opening shot is still pending."""
        super().configure_stroke(opening, rng, phase)
        self.opening = opening is not None
        self.follow_through_until = 0.

    def puck_released(self, timestamp):
        """Enter a short follow-through after the puck leaves the mallet."""
        self.opening = False
        self.follow_through_until = timestamp + .045
        self.mode = 'follow_through'

    def respond(self, puck, velocity, timestamp):
        """Finish the opening, defend, or attack from possession."""
        # Let the follow-through finish.
        if self.mode == 'follow_through' and timestamp < self.follow_through_until:
            return
        # Then recover.
        if self.mode == 'follow_through':
            self.mode = 'recover'
        # Opening shot, defense of a far or incoming puck, or a quick attack.
        if self.opening:
            self.opening_swing(puck, velocity, timestamp)
        elif puck[1] >= self.length / 2. or (puck[1] > self.env.defense_y and velocity[1] < -.18):
            # Abandon a swing to defend.
            if self.mode == 'swing':
                self.mode = 'recover'
            super().respond(puck, velocity, timestamp)
        elif self.mode != 'swing' or timestamp >= self.swing_until:
            self.attack(puck, velocity, timestamp)

    def opening_swing(self, puck, velocity, timestamp):
        """Settle precisely behind the puck before the opening strike."""
        # Defend instead if the puck is moving or a swing is under way.
        if self.mode == 'swing' or np.linalg.norm(velocity) > .18:
            super().respond(puck, velocity, timestamp)
            return
        behind, forward = self.targets(puck)
        self.mode = 'windup'
        self.drive_target = behind
        settled = (np.linalg.norm(self.position() - behind) <= self.opening_position_tolerance
                   and np.linalg.norm(self.drive_data.qvel[self.drive_dofs]) <= self.opening_velocity_tolerance)
        # Strike once settled and the windup hold has passed.
        if not settled:
            self.ready_at = None
        elif self.ready_at is None:
            self.ready_at = timestamp + self.windup_hold
        elif timestamp >= self.ready_at:
            self.strike(forward, timestamp)

    def attack(self, puck, velocity, timestamp):
        """Quick strike from possession toward a freshly chosen shot."""
        predicted = puck + velocity * min(.20, self.delay + .04)
        # Choose a new shot only when starting a windup.
        if self.mode != 'quick_windup':
            self.shot = self.rng.choice(SHOTS, p=MIXTURES[self.phase])
            self.stroke = replace(stroke_for(self.phase, self.shot), backswing=.035)
            self.goal_x = self.aim_center + self.rng.uniform(-.012, .012)
        self.mode = 'quick_windup'
        behind, forward = self.targets(predicted)
        # A bank with no room for a clean backswing is a poor possession shot.
        if self.shot != 'direct' and np.linalg.norm(behind - predicted) < self.gap + .015:
            self.shot = 'direct'
            self.stroke = replace(stroke_for(self.phase, 'direct'), backswing=.035)
            behind, forward = self.targets(predicted)
        self.drive_target = behind
        # Strike as soon as the mallet reaches the windup point.
        if np.linalg.norm(self.position() - behind) <= .016:
            self.strike(forward, timestamp)

    def strike(self, forward, timestamp):
        """Swing through toward the forward target and time the swing."""
        self.mode = 'swing'
        self.ready_at = None
        self.drive_target = forward
        travel = float(np.linalg.norm(forward - self.position()))
        self.swing_until = (timestamp + travel / self.stroke.speed
                            + 2 * math.sqrt(travel / self.stroke.acceleration) + .04)


class BankOpeningHumanMallet(AggressiveHumanMallet):
    """Settle the backswing precisely for the speed-banded opening catalog."""

    opening_aim_error = .00008
    opening_position_gain = 18.
    opening_position_tolerance = .00015
    opening_velocity_tolerance = .003

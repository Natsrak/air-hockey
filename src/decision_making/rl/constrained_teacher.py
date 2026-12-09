# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Sensor-driven single-paddle teacher with an exact, read-only feasibility oracle.

Geometry, workspace, contact radius, defense line and limits are documented
control parameters. Only the feasibility oracle reads planner internals; target
selection never reads simulator velocities, contacts, scores or future state.
"""
from dataclasses import dataclass
import numpy as np
from decision_making.hardware.actions import decode_action

TEACHER_VERSION = 'constrained-v1'


@dataclass
class TeacherDecision:
    action: object
    available: bool
    reason: str


class ConstrainedTeacher:
    def __init__(self, env):
        """Bind to an xy_velocity env and cache table geometry."""
        # Only the four-action xy_velocity interface is supported.
        if env.action_space.shape != (4,) or env.action_mode != 'xy_velocity':
            raise ValueError('Teacher requires four-action xy_velocity interface v5')
        self.env = env
        # Static geometry, not dynamic simulator state.
        self.radius = float(env.physics.model.geom('puck_geom').size[0])
        self.width = float(2*env.physics.model.geom('table').size[0])
        self.reset()

    def reset(self):
        """Start each episode approaching the puck."""
        self.mode = 'approach'

    def encode(self, position, velocity=(0., 0.)):
        """Encode a world position and arrival velocity as a [-1, 1] action."""
        b = self.env.bounds
        return np.clip(np.r_[2*(position-b[:, 0])/(b[:, 1]-b[:, 0])-1,
                             np.asarray(velocity)/self.env.limits.max_speed], -1, 1).astype(np.float32)

    def feasible(self, action):
        """Ask a planner copy whether this action would be accepted."""
        target = decode_action(action, self.env.bounds, self.env.limits.max_speed)
        return self.env.xy_motion.preview(target)

    def _bounce(self, x):
        """Fold an X coordinate off the side rails, as a puck bounces."""
        lo, hi = self.radius, self.width-self.radius
        z = (x-lo) % (2*(hi-lo))
        return lo + min(z, 2*(hi-lo)-z)

    def decide(self, observation):
        """Pick a feasible action: intercept an incoming puck, else push it toward goal."""
        o = np.asarray(observation)
        # Reject observations that do not match the env's contract.
        if o.shape != self.env.observation_space.shape or not np.isfinite(o).all():
            raise ValueError('Teacher observation contract mismatch')
        puck, velocity, mallet = o[:2], o[2:4], o[4:6]
        b, gap = self.env.bounds, self.env.contact_radius
        candidates = []
        returning = hasattr(self.env, 'return_bonus')
        # Incoming puck ahead of the mallet: intercept it.
        if velocity[1] < -.08 and puck[1] > mallet[1]+gap:
            # Predict reflected paths; choose earliest reachable meeting point.
            self.mode = 'approach'
            for t in np.arange(.08, 1.61, .08):
                p = puck + velocity*t
                p[0] = self._bounce(p[0])
                # Only meeting points inside the Y workspace.
                if b[1, 0]+.008 <= p[1]-gap <= b[1, 1]-.008:
                    target = np.array([p[0], p[1]-gap*.9])
                    # The target must lie in the workspace.
                    if np.all(target >= b[:, 0]) and np.all(target <= b[:, 1]):
                        a = self.encode(target, (0., .45 if returning else 0.))
                        # Also check arrival timing, on a private planner copy.
                        import copy
                        planner = copy.deepcopy(self.env.xy_motion)
                        # Accept if the planner arrives in time.
                        if planner.command(decode_action(a, b, self.env.limits.max_speed)) and planner.duration <= t+.04:
                            return TeacherDecision(a, True, 'incoming')
            # Defend the deepest reachable line when no timed solution exists.
            t = max(0., (b[1, 0]+gap-puck[1])/velocity[1])
            candidates.append(self.encode(np.array([self._bounce(puck[0]+velocity[0]*t), b[1, 0]+.01])))
        else:
            # Approach behind the puck, then push through toward the far goal.
            direction = np.array([self.width/2, 1.358])-puck
            direction /= max(np.linalg.norm(direction), 1e-9)
            behind = puck-direction*(gap+.018)
            # Switch to striking once lined up behind the puck.
            if np.linalg.norm(mallet-behind) < .035:
                self.mode = 'strike'
            # Go back to approaching if the puck got away.
            if self.mode == 'strike' and np.linalg.norm(mallet-puck) > gap+.16:
                self.mode = 'approach'
            target = puck+direction*.10 if self.mode == 'strike' else behind
            target = np.clip(target, b[:, 0]+.004, b[:, 1]-.004)
            # Strike with decreasing follow-through speeds, or approach.
            if self.mode == 'strike':
                candidates.extend(self.encode(target, direction*v) for v in (.6, .3, 0.))
            else:
                # Route around rather than push a nearby puck away from goal.
                if mallet[1] > puck[1]-.5*gap and abs(mallet[0]-puck[0]) < gap+.025:
                    side = 1 if puck[0] < np.mean(b[0]) else -1
                    target = np.clip(puck+np.array([side*(gap+.04), -gap-.018]), b[:, 0]+.004, b[:, 1]-.004)
                candidates.append(self.encode(target))
        # A smaller displacement and zero arrival speed often rescue replanning.
        for a in list(candidates):
            p = decode_action(a, b, self.env.limits.max_speed)[:2]
            candidates.extend(self.encode(mallet+(p-mallet)*fraction) for fraction in (.5, .2))
        # Return the first candidate the planner accepts.
        for action in candidates:
            # Use it if the planner accepts it.
            if self.feasible(action):
                return TeacherDecision(action, True, self.mode)
        # Safe fallback is executed but NEVER counted as a valid teacher label.
        hold = self.encode(mallet)
        if not self.feasible(hold) and self.env.xy_motion.request is not None:
            request = self.env.xy_motion.request
            hold = self.encode(request[:2], request[2:])
        return TeacherDecision(hold, False, 'no_feasible_task_action')


class StationaryHold:
    def __init__(self, env):
        """Wrap a teacher used only to encode the first mallet position."""
        self.teacher = ConstrainedTeacher(env)
        self.action = None

    def reset(self):
        """Forget the held position for a new episode."""
        self.action = None

    def decide(self, observation):
        """Hold the mallet where it was at the first decision."""
        # Latch the mallet's position on the first call.
        if self.action is None:
            self.action = self.teacher.encode(np.asarray(observation)[4:6])
        return TeacherDecision(self.action, True, 'stationary_hold')

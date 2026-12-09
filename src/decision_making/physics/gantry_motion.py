# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""SI-unit, coordinated-axis approximation of gantry/trajectory.cpp's zero-speed MOVE.

Preemption starts from the planned state, as step-count firmware does. No serial
latency, step quantization, missed steps or feedback correction is modeled.
"""
from dataclasses import dataclass
import math
import numpy as np

from refactor.air_hockey_control.motion import brake_time, cubic, exceeds_limit as _exceeds_motion_limit


@dataclass(frozen=True)
class MotionLimits:
    """Tuned SI defaults for new robot environments; saved overrides remain explicit."""
    x_min: float = 0.059864
    x_max: float = 0.603076
    max_speed: float = 1.5
    max_acceleration: float = 11.0
    max_acceleration_x: float = 11.0
    max_acceleration_y: float = 7.0

    def __post_init__(self):
        """Validate the limits when constructed."""
        # Limits must be finite, ordered and positive.
        if (not all(math.isfinite(v) for v in vars(self).values())
                or self.x_min >= self.x_max
                or min(self.max_speed, self.max_acceleration, self.max_acceleration_x, self.max_acceleration_y) <= 0):
            raise ValueError('Invalid motion limits')


class CubicGantry1D:
    """Continuous position/velocity replanning, with analytic extrema checks.

    For fixed Y, both CoreXY motor velocities equal X velocity. Search follows
    the firmware's 10 ms geometric scan and eight bisections, without its float
    tolerance (only double-precision roundoff is tolerated). A rejected command
    leaves the previous trajectory running.
    """
    def __init__(self, limits=MotionLimits()):
        """Start the mallet at rest midway between the X limits."""
        self.limits = limits
        self.reset((limits.x_min + limits.x_max) / 2)

    def reset(self, x):
        """Hold at rest at x, with no move in progress."""
        # Refuse a starting position outside the rails.
        if not self.limits.x_min <= x <= self.limits.x_max:
            raise ValueError('Initial mallet position outside motion limits')
        self.coefficients = np.array([x, 0., 0., 0.])
        self.elapsed = self.duration = 0.
        self.target = float(x)

    @property
    def remaining(self):
        """Seconds left in the current move."""
        return max(0., self.duration - self.elapsed)

    def state(self):
        """Return (position, velocity) along the current cubic."""
        # After arrival the mallet holds at the target.
        if self.remaining <= 0:
            return self.target, 0.
        c = self.coefficients
        t = self.elapsed
        return (float(c[0] + t*(c[1] + t*(c[2] + t*c[3]))),
                float(c[1] + t*(2*c[2] + 3*t*c[3])))

    def advance(self, dt):
        """Step the plan forward by dt seconds and return the new state."""
        # Reject a non-positive or non-finite timestep.
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('dt must be positive and finite')
        self.elapsed = min(self.duration, self.elapsed + dt)
        return self.state()

    def _candidate(self, x, v, target, duration):
        """Return cubic coefficients for this duration, or None if limits are broken."""
        d, t = target - x, duration
        c = np.array([x, v, (3*d-2*v*t)/t**2, (-2*d+v*t)/t**3])
        velocity_times = [0., t]
        # A cubic term can put a speed peak inside the move.
        if c[3] != 0:
            vertex = -c[2]/(3*c[3])
            # Only peaks inside the move window matter.
            if 0 < vertex < t:
                velocity_times.append(vertex)
        speeds = [abs(c[1]+2*c[2]*s+3*c[3]*s*s) for s in velocity_times]
        accelerations = [abs(2*c[2]), abs(2*c[2]+6*c[3]*t)]
        position_times = [0., t]
        # Add interior position extrema where velocity crosses zero.
        for root in np.roots([3*c[3], 2*c[2], c[1]]):
            # Keep only real roots inside the move window.
            if abs(root.imag) < 1e-10 and 0 < root.real < t:
                position_times.append(float(root.real))
        positions = [c[0]+s*(c[1]+s*(c[2]+s*c[3])) for s in position_times]
        lim = self.limits
        valid = (not _exceeds_motion_limit(max(speeds), lim.max_speed) and
                 not _exceeds_motion_limit(max(accelerations), min(lim.max_acceleration, lim.max_acceleration_x)) and
                 min(positions) >= lim.x_min-1e-10 and
                 max(positions) <= lim.x_max+1e-10)
        return c if valid else None

    def command(self, target):
        """Plan the fastest feasible move to target; False if rejected."""
        # Reject targets off the rails.
        if not math.isfinite(target) or not self.limits.x_min <= target <= self.limits.x_max:
            return False
        # Repeating the current target is a no-op.
        if abs(target - self.target) < 1e-10:
            return True  # Holding a target must not repeatedly restart its move.
        x, v = self.state()
        lo, hi = 0., .01
        # Geometric scan for the first feasible duration, up to 5 s.
        while hi <= 5.:
            # Stop at the first duration that respects the limits.
            if self._candidate(x, v, target, hi) is not None:
                break
            lo, hi = hi, hi*1.25
        else:
            return False
        # Bisect between the last infeasible and first feasible durations.
        if lo:
            # Eight bisections, as in the firmware.
            for _ in range(8):
                mid = (lo+hi)/2
                # Infeasible midpoints raise the lower bound.
                if self._candidate(x, v, target, mid) is None:
                    lo = mid
                else:
                    hi = mid
        self.coefficients = self._candidate(x, v, target, hi)
        self.duration, self.elapsed, self.target = hi, 0., float(target)
        return True


class CubicGantry2D(CubicGantry1D):
    """SI approximation of Pico zero-terminal-velocity MOVE, with coupled motors.

    Shared duration, geometric search and preemption match trajectory.cpp.
    Extrema are checked analytically, with stricter bounds than firmware's
    floating-point tolerances. No serial latency or step quantization is modeled.
    Like the firmware, this preserves position/velocity, not acceleration/jerk.
    """
    def __init__(self, bounds, max_speed=MotionLimits.max_speed,
                 max_acceleration=MotionLimits.max_acceleration,
                 max_acceleration_x=MotionLimits.max_acceleration_x,
                 max_acceleration_y=MotionLimits.max_acceleration_y):
        """Store XY bounds and per-motor and per-axis limits, then center the mallet."""
        self.bounds = np.array(bounds, dtype=float, copy=True)
        # Bounds must be finite and ordered per axis.
        if (self.bounds.shape != (2, 2) or not np.isfinite(self.bounds).all()
                or np.any(self.bounds[:, 0] >= self.bounds[:, 1])):
            raise ValueError('Expected finite ordered XY bounds')
        self.limits = MotionLimits(*self.bounds[0], max_speed, max_acceleration,
                                   max_acceleration_x, max_acceleration_y)
        self.reset(self.bounds.mean(axis=1))

    def reset(self, position):
        """Hold at rest at an XY position, with no move in progress."""
        position = np.asarray(position, dtype=float)
        # Refuse a starting position outside the workspace.
        if (position.shape != (2,) or not np.isfinite(position).all()
                or np.any(position < self.bounds[:, 0])
                or np.any(position > self.bounds[:, 1])):
            raise ValueError('Initial position outside XY motion limits')
        self.coefficients = np.zeros((4, 2))
        self.coefficients[0] = position
        self.target = position.copy()
        self.elapsed = self.duration = 0.

    def reset_moving(self, position, velocity):
        """Initialize a measured state with a feasible brake if no new command arrives."""
        self.reset(position)
        vx, vy = np.asarray(velocity, dtype=float)
        # The velocity must be finite and within each motor's speed limit.
        if (not np.isfinite((vx, vy)).all()
                or max(abs(vx + vy), abs(vx - vy)) > self.limits.max_speed + 1e-9):
            raise ValueError('Initial velocity outside gantry limits')
        duration = max(abs(vx + vy) / self.limits.max_acceleration,
                       abs(vx - vy) / self.limits.max_acceleration,
                       abs(vx) / self.limits.max_acceleration_x,
                       abs(vy) / self.limits.max_acceleration_y)
        # Already at rest: nothing to brake.
        if duration == 0.:
            return
        target = np.asarray(position) + np.array([vx, vy]) * duration / 2
        # The brake must stop inside the workspace.
        if np.any(target < self.bounds[:, 0]) or np.any(target > self.bounds[:, 1]):
            raise ValueError('Initial velocity cannot brake within the gantry workspace')
        self.target, self.duration = target, duration
        self.coefficients[1] = (vx, vy)
        self.coefficients[2] = -np.array([vx, vy]) / (2 * duration)

    def state(self):
        """Return (position, velocity) along the current XY cubic."""
        # After arrival the mallet holds at the target.
        if self.remaining <= 0:
            return self.target.copy(), np.zeros(2)
        c, t = self.coefficients, self.elapsed
        return (c[0]+t*(c[1]+t*(c[2]+t*c[3])),
                c[1]+t*(2*c[2]+3*t*c[3]))

    def _candidate(self, x, v, target, duration):
        """Return XY cubic coefficients if both motors and axes stay within limits."""
        d, t = target-x, duration
        c = np.array([x, v, (3*d-2*v*t)/t**2, (-2*d+v*t)/t**3])
        # Check speed and acceleration for CoreXY motors A = x + y and B = x - y.
        for m in (c[:, 0]+c[:, 1], c[:, 0]-c[:, 1]):
            times = [0., t]
            # A cubic term can put a speed peak inside the move.
            if m[3] != 0:
                vertex = -m[2]/(3*m[3])
                # Only peaks inside the move window matter.
                if 0 < vertex < t:
                    times.append(vertex)
            # Reject motor overspeed.
            if _exceeds_motion_limit(max(abs(m[1]+s*(2*m[2]+3*s*m[3])) for s in times), self.limits.max_speed):
                return None
            # Reject motor over-acceleration.
            if _exceeds_motion_limit(max(abs(2*m[2]), abs(2*m[2]+6*t*m[3])), self.limits.max_acceleration):
                return None
        # Check per-axis acceleration and wall bounds.
        for axis in range(2):
            a = c[:, axis]
            axis_limit = (self.limits.max_acceleration_x, self.limits.max_acceleration_y)[axis]
            # Reject axis over-acceleration.
            if _exceeds_motion_limit(max(abs(2*a[2]), abs(2*a[2]+6*t*a[3])), axis_limit):
                return None
            times = [0., t]
            # Add interior position extrema where axis velocity crosses zero.
            for root in np.roots([3*a[3], 2*a[2], a[1]]):
                # Keep only real roots inside the move window.
                if abs(root.imag) < 1e-10 and 0 < root.real < t:
                    times.append(float(root.real))
            positions = [a[0]+s*(a[1]+s*(a[2]+s*a[3])) for s in times]
            # Reject paths that leave the workspace.
            if (min(positions) < self.bounds[axis, 0]-1e-10
                    or max(positions) > self.bounds[axis, 1]+1e-10):
                return None
        return c

    def command(self, target):
        """Plan the fastest feasible XY move to target; False if rejected."""
        target = np.asarray(target, dtype=float)
        # Reject malformed targets or targets outside the workspace.
        if (target.shape != (2,) or not np.isfinite(target).all()
                or np.any(target < self.bounds[:, 0])
                or np.any(target > self.bounds[:, 1])):
            return False
        # Repeating a position target is a no-op (velocity gantries compare more).
        if not isinstance(self, VelocityGantry2D) and np.max(np.abs(target-self.target)) < 1e-10:
            return True
        x, v = self.state()
        lo, hi = 0., .01
        # Geometric scan for the first feasible duration, up to 5 s.
        while hi <= 5.:
            # Stop at the first duration that respects the limits.
            if self._candidate(x, v, target, hi) is not None:
                break
            lo, hi = hi, hi*1.25
        else:
            return False
        # Bisect between the last infeasible and first feasible durations.
        if lo:
            # Eight bisections, as in the firmware.
            for _ in range(8):
                mid = (lo+hi)/2
                # Infeasible midpoints raise the lower bound.
                if self._candidate(x, v, target, mid) is None:
                    lo = mid
                else:
                    hi = mid
        self.coefficients = self._candidate(x, v, target, hi)
        self.duration, self.elapsed, self.target = hi, 0., target.copy()
        return True

    def observation(self):
        """Flatten per-axis position, velocity, target and time remaining."""
        position, velocity = self.state()
        return [value for axis in range(2) for value in
                (position[axis], velocity[axis], self.target[axis], self.remaining)]

    def preview(self, target):
        """Run the exact command path on a private copy, without planner mutation."""
        import copy
        return copy.deepcopy(self).command(target)

    def axis(self, index):
        """Return a single-axis view of this trajectory."""
        return _AxisView(self, index)


class VelocityGantry2D(CubicGantry2D):
    """Hermite arrival followed by the firmware's straight-line brake and hold."""
    def reset(self, position):
        """Hold at rest, clearing any arrival velocity and brake."""
        super().reset(position)
        self.arrival_velocity = np.zeros(2)
        self.brake_seconds = 0.
        self.request = None

    def state(self):
        """Return (position, velocity) across the arrival, brake and hold phases."""
        # Still on the Hermite arrival segment.
        if self.elapsed < self.duration:
            return super().state()
        t = min(max(0., self.elapsed-self.duration), self.brake_seconds)
        v = self.arrival_velocity
        # Brake finished: hold where the mallet stopped.
        if self.elapsed >= self.duration+self.brake_seconds:
            return self.target+v*self.brake_seconds/2, np.zeros(2)
        # No arrival velocity means no brake phase.
        if self.brake_seconds == 0:
            return self.target.copy(), np.zeros(2)
        return (self.target + v*(t-t*t/(2*self.brake_seconds)),
                v*(1-t/self.brake_seconds))

    def advance(self, dt):
        """Step through the arrival and brake, then return the new state."""
        # Reject a non-positive or non-finite timestep.
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('dt must be positive and finite')
        self.elapsed = min(self.duration+self.brake_seconds, self.elapsed+dt)
        return self.state()

    def _candidate(self, x, v, target, duration):
        # Reuse analytic extrema checks with the general Hermite coefficients.
        """Return Hermite coefficients ending at the proposed arrival velocity, or None."""
        return self._checked_candidate(x, v, target, duration)

    def command(self, target):
        """Accept an (x, y[, vx, vy]) goal if the arrival and brake are feasible."""
        request = np.asarray(target, dtype=float)
        # A bare XY target arrives at rest.
        if request.shape == (2,):
            request = np.concatenate((request, np.zeros(2)))
        # Reject malformed or non-finite goals.
        if request.shape != (4,) or not np.isfinite(request).all():
            return False
        # An identical repeated goal is a no-op.
        if self.request is not None and np.max(abs(request-self.request)) < 1e-10:
            return True
        p, velocity = request[:2], request[2:]
        lim = self.limits
        brake = brake_time(velocity, (lim.max_acceleration, lim.max_acceleration_x,
                                      lim.max_acceleration_y))
        end = p + velocity*brake/2
        # Both the arrival point and the brake end must lie inside the workspace.
        if (np.any(p < self.bounds[:,0]) or np.any(p > self.bounds[:,1]) or
                np.any(end < self.bounds[:,0]) or np.any(end > self.bounds[:,1])):
            return False
        self._proposed_velocity = velocity
        previous = self.target.copy()
        # Parent duplicate suppression compares positions only; velocity matters here.
        accepted = super().command(p)
        if not accepted:
            self.target = previous
            return False
        self.arrival_velocity = velocity.copy()
        self.brake_seconds = brake
        self.request = request.copy()
        return True

    def _checked_candidate(self, x, v, target, duration):
        """Fit the firmware's Hermite to the proposed arrival velocity and check limits."""
        limits = self.limits
        return cubic(x, v, target, self._proposed_velocity, duration, self.bounds,
                     limits.max_speed, (limits.max_acceleration, limits.max_acceleration_x,
                                        limits.max_acceleration_y))


class TimedVelocityGantry2D(VelocityGantry2D):
    """Explicit arrival duration; internal XY commands retain automatic timing."""
    def command(self, target):
        """Accept a goal with an explicit arrival time, or fall back to automatic timing."""
        request = np.asarray(target, dtype=float)
        # Position or position-velocity goals use automatic timing.
        if request.shape in ((2,), (4,)):
            # The automatic planner's duplicate cache contains four values.
            previous_request = self.request
            if previous_request is not None and previous_request.shape == (5,):
                self.request = None
            accepted = super().command(request)
            # On rejection restore the previous duplicate cache.
            if not accepted:
                self.request = previous_request
            return accepted
        # Timed goals need five finite values and at least 1 ms.
        if request.shape != (5,) or not np.isfinite(request).all() or request[4] < .001:
            return False
        p, velocity, duration = request[:2], request[2:4], float(request[4])
        lim = self.limits
        brake = brake_time(velocity, (lim.max_acceleration, lim.max_acceleration_x,
                                      lim.max_acceleration_y))
        end = p + velocity*brake/2
        # Both the arrival point and the brake end must lie inside the workspace.
        if (np.any(p < self.bounds[:,0]) or np.any(p > self.bounds[:,1]) or
                np.any(end < self.bounds[:,0]) or np.any(end > self.bounds[:,1])):
            return False
        old_proposed = getattr(self, '_proposed_velocity', np.zeros(2))
        self._proposed_velocity = velocity
        coefficients = self._candidate(*self.state(), p, duration)
        self._proposed_velocity = old_proposed
        # The fixed duration must respect the motion limits.
        if coefficients is None:
            return False
        self.coefficients = coefficients
        self.target = p.copy()
        self.duration, self.elapsed = duration, 0.
        self.arrival_velocity = velocity.copy()
        self.brake_seconds = brake
        self.request = request.copy()
        return True


class _AxisView:
    """Read-only per-axis telemetry for the shared XY trajectory."""
    def __init__(self, motion, index):
        """Bind this view to one axis of a 2-D trajectory."""
        self.motion, self.index = motion, index

    @property
    def target(self):
        """This axis's target position."""
        return float(self.motion.target[self.index])

    @property
    def remaining(self):
        """Seconds left in the shared move."""
        return self.motion.remaining

    def state(self):
        """Return this axis's (position, velocity)."""
        return tuple(float(value[self.index]) for value in self.motion.state())

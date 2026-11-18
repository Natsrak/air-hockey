"""SI-unit, coordinated-axis approximation of gantry/trajectory.cpp's zero-speed MOVE.

Preemption starts from the planned state, as step-count firmware does. No serial
latency, step quantization, missed steps or feedback correction is modeled.
"""
from dataclasses import dataclass
import math
import numpy as np


def _exceeds_motion_limit(value, limit):
    """Ignore double-precision roundoff at an otherwise valid physical limit.

    Cubic extrema can round above the configured speed or acceleration cap.
    This is much tighter than firmware tolerance and does not admit meaningful
    overspeed or acceleration violations.
    """
    return value > limit and not math.isclose(value, limit, rel_tol=1e-12, abs_tol=1e-12)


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
        self.limits = limits
        self.reset((limits.x_min + limits.x_max) / 2)

    def reset(self, x):
        if not self.limits.x_min <= x <= self.limits.x_max:
            raise ValueError('Initial mallet position outside motion limits')
        self.coefficients = np.array([x, 0., 0., 0.])
        self.elapsed = self.duration = 0.
        self.target = float(x)

    @property
    def remaining(self):
        return max(0., self.duration - self.elapsed)

    def state(self):
        if self.remaining <= 0:
            return self.target, 0.
        c = self.coefficients
        t = self.elapsed
        return (float(c[0] + t*(c[1] + t*(c[2] + t*c[3]))),
                float(c[1] + t*(2*c[2] + 3*t*c[3])))

    def advance(self, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('dt must be positive and finite')
        self.elapsed = min(self.duration, self.elapsed + dt)
        return self.state()

    def _candidate(self, x, v, target, duration):
        d, t = target - x, duration
        c = np.array([x, v, (3*d-2*v*t)/t**2, (-2*d+v*t)/t**3])
        velocity_times = [0., t]
        if c[3] != 0:
            vertex = -c[2]/(3*c[3])
            if 0 < vertex < t:
                velocity_times.append(vertex)
        speeds = [abs(c[1]+2*c[2]*s+3*c[3]*s*s) for s in velocity_times]
        accelerations = [abs(2*c[2]), abs(2*c[2]+6*c[3]*t)]
        position_times = [0., t]
        for root in np.roots([3*c[3], 2*c[2], c[1]]):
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
        if not math.isfinite(target) or not self.limits.x_min <= target <= self.limits.x_max:
            return False
        if abs(target - self.target) < 1e-10:
            return True  # Holding a target must not repeatedly restart its move.
        x, v = self.state()
        lo, hi = 0., .01
        while hi <= 5.:
            if self._candidate(x, v, target, hi) is not None:
                break
            lo, hi = hi, hi*1.25
        else:
            return False
        if lo:
            for _ in range(8):
                mid = (lo+hi)/2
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
        self.bounds = np.array(bounds, dtype=float, copy=True)
        if (self.bounds.shape != (2, 2) or not np.isfinite(self.bounds).all()
                or np.any(self.bounds[:, 0] >= self.bounds[:, 1])):
            raise ValueError('Expected finite ordered XY bounds')
        self.limits = MotionLimits(*self.bounds[0], max_speed, max_acceleration,
                                   max_acceleration_x, max_acceleration_y)
        self.reset(self.bounds.mean(axis=1))

    def reset(self, position):
        position = np.asarray(position, dtype=float)
        if (position.shape != (2,) or not np.isfinite(position).all()
                or np.any(position < self.bounds[:, 0])
                or np.any(position > self.bounds[:, 1])):
            raise ValueError('Initial position outside XY motion limits')
        self.coefficients = np.zeros((4, 2))
        self.coefficients[0] = position
        self.target = position.copy()
        self.elapsed = self.duration = 0.

    def state(self):
        if self.remaining <= 0:
            return self.target.copy(), np.zeros(2)
        c, t = self.coefficients, self.elapsed
        return (c[0]+t*(c[1]+t*(c[2]+t*c[3])),
                c[1]+t*(2*c[2]+3*t*c[3]))

    def _candidate(self, x, v, target, duration):
        d, t = target-x, duration
        c = np.array([x, v, (3*d-2*v*t)/t**2, (-2*d+v*t)/t**3])
        for m in (c[:, 0]+c[:, 1], c[:, 0]-c[:, 1]):
            times = [0., t]
            if m[3] != 0:
                vertex = -m[2]/(3*m[3])
                if 0 < vertex < t:
                    times.append(vertex)
            if _exceeds_motion_limit(max(abs(m[1]+s*(2*m[2]+3*s*m[3])) for s in times), self.limits.max_speed):
                return None
            if _exceeds_motion_limit(max(abs(2*m[2]), abs(2*m[2]+6*t*m[3])), self.limits.max_acceleration):
                return None
        for axis in range(2):
            a = c[:, axis]
            axis_limit = (self.limits.max_acceleration_x, self.limits.max_acceleration_y)[axis]
            if _exceeds_motion_limit(max(abs(2*a[2]), abs(2*a[2]+6*t*a[3])), axis_limit):
                return None
            times = [0., t]
            for root in np.roots([3*a[3], 2*a[2], a[1]]):
                if abs(root.imag) < 1e-10 and 0 < root.real < t:
                    times.append(float(root.real))
            positions = [a[0]+s*(a[1]+s*(a[2]+s*a[3])) for s in times]
            if (min(positions) < self.bounds[axis, 0]-1e-10
                    or max(positions) > self.bounds[axis, 1]+1e-10):
                return None
        return c

    def command(self, target):
        target = np.asarray(target, dtype=float)
        if (target.shape != (2,) or not np.isfinite(target).all()
                or np.any(target < self.bounds[:, 0])
                or np.any(target > self.bounds[:, 1])):
            return False
        if not isinstance(self, VelocityGantry2D) and np.max(np.abs(target-self.target)) < 1e-10:
            return True
        x, v = self.state()
        lo, hi = 0., .01
        while hi <= 5.:
            if self._candidate(x, v, target, hi) is not None:
                break
            lo, hi = hi, hi*1.25
        else:
            return False
        if lo:
            for _ in range(8):
                mid = (lo+hi)/2
                if self._candidate(x, v, target, mid) is None:
                    lo = mid
                else:
                    hi = mid
        self.coefficients = self._candidate(x, v, target, hi)
        self.duration, self.elapsed, self.target = hi, 0., target.copy()
        return True

    def observation(self):
        position, velocity = self.state()
        return [value for axis in range(2) for value in
                (position[axis], velocity[axis], self.target[axis], self.remaining)]

    def preview(self, target):
        """Run the exact command path on a private copy, without planner mutation."""
        import copy
        return copy.deepcopy(self).command(target)

    def axis(self, index):
        return _AxisView(self, index)


class VelocityGantry2D(CubicGantry2D):
    """Hermite arrival followed by the firmware's straight-line brake and hold."""
    def reset(self, position):
        super().reset(position)
        self.arrival_velocity = np.zeros(2)
        self.brake_seconds = 0.
        self.request = None

    def state(self):
        if self.elapsed < self.duration:
            return super().state()
        t = min(max(0., self.elapsed-self.duration), self.brake_seconds)
        v = self.arrival_velocity
        if self.elapsed >= self.duration+self.brake_seconds:
            return self.target+v*self.brake_seconds/2, np.zeros(2)
        if self.brake_seconds == 0:
            return self.target.copy(), np.zeros(2)
        return (self.target + v*(t-t*t/(2*self.brake_seconds)),
                v*(1-t/self.brake_seconds))

    def advance(self, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('dt must be positive and finite')
        self.elapsed = min(self.duration+self.brake_seconds, self.elapsed+dt)
        return self.state()

    def _candidate(self, x, v, target, duration):
        # Reuse analytic extrema checks with the general Hermite coefficients.
        return self._checked_candidate(x, v, target, duration)

    def command(self, target):
        request = np.asarray(target, dtype=float)
        if request.shape == (2,):
            request = np.concatenate((request, np.zeros(2)))
        if request.shape != (4,) or not np.isfinite(request).all():
            return False
        if self.request is not None and np.max(abs(request-self.request)) < 1e-10:
            return True
        p, velocity = request[:2], request[2:]
        lim = self.limits
        brake = max(abs(velocity.sum())/lim.max_acceleration,
                    abs(velocity[0]-velocity[1])/lim.max_acceleration,
                    abs(velocity[0])/lim.max_acceleration_x,
                    abs(velocity[1])/lim.max_acceleration_y)
        end = p + velocity*brake/2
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
        d, t = target-x, duration
        w = self._proposed_velocity
        c = np.array([x, v, (3*d-(2*v+w)*t)/t**2, (-2*d+(v+w)*t)/t**3])
        for m in (c[:, 0]+c[:, 1], c[:, 0]-c[:, 1]):
            times = [0., t]
            if m[3] != 0:
                vertex = -m[2]/(3*m[3])
                if 0 < vertex < t:
                    times.append(vertex)
            if _exceeds_motion_limit(max(abs(m[1]+s*(2*m[2]+3*s*m[3])) for s in times), self.limits.max_speed):
                return None
            if _exceeds_motion_limit(max(abs(2*m[2]), abs(2*m[2]+6*t*m[3])), self.limits.max_acceleration):
                return None
        for axis in range(2):
            a = c[:, axis]
            axis_limit = (self.limits.max_acceleration_x, self.limits.max_acceleration_y)[axis]
            if _exceeds_motion_limit(max(abs(2*a[2]), abs(2*a[2]+6*t*a[3])), axis_limit):
                return None
            times = [0., t]
            for root in np.roots([3*a[3], 2*a[2], a[1]]):
                if abs(root.imag) < 1e-10 and 0 < root.real < t:
                    times.append(float(root.real))
            positions = [a[0]+s*(a[1]+s*(a[2]+s*a[3])) for s in times]
            if (min(positions) < self.bounds[axis, 0]-1e-10
                    or max(positions) > self.bounds[axis, 1]+1e-10):
                return None
        return c


class TimedVelocityGantry2D(VelocityGantry2D):
    """Explicit arrival duration; internal XY commands retain automatic timing."""
    def command(self, target):
        request = np.asarray(target, dtype=float)
        if request.shape == (2,):
            # The automatic planner's duplicate cache contains four values.
            previous_request = self.request
            if previous_request is not None and previous_request.shape == (5,):
                self.request = None
            accepted = super().command(request)
            if not accepted:
                self.request = previous_request
            return accepted
        if request.shape != (5,) or not np.isfinite(request).all() or request[4] < .001:
            return False
        p, velocity, duration = request[:2], request[2:4], float(request[4])
        lim = self.limits
        brake = max(abs(velocity.sum())/lim.max_acceleration,
                    abs(velocity[0]-velocity[1])/lim.max_acceleration,
                    abs(velocity[0])/lim.max_acceleration_x,
                    abs(velocity[1])/lim.max_acceleration_y)
        end = p + velocity*brake/2
        if (np.any(p < self.bounds[:,0]) or np.any(p > self.bounds[:,1]) or
                np.any(end < self.bounds[:,0]) or np.any(end > self.bounds[:,1])):
            return False
        old_proposed = getattr(self, '_proposed_velocity', np.zeros(2))
        self._proposed_velocity = velocity
        coefficients = self._candidate(*self.state(), p, duration)
        self._proposed_velocity = old_proposed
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
        self.motion, self.index = motion, index

    @property
    def target(self):
        return float(self.motion.target[self.index])

    @property
    def remaining(self):
        return self.motion.remaining

    def state(self):
        return tuple(float(value[self.index]) for value in self.motion.state())

"""SI-unit, one-axis approximation of gantry/trajectory.cpp's zero-speed MOVE.

Preemption starts from the planned state, as step-count firmware does. No serial
latency, step quantization, missed steps or feedback correction is modeled.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class MotionLimits:
    x_min: float = 0.059864
    x_max: float = 0.603076
    max_speed: float = 1.5
    max_acceleration: float = 7.0

    def __post_init__(self):
        if (not all(math.isfinite(v) for v in vars(self).values())
                or self.x_min >= self.x_max
                or min(self.max_speed, self.max_acceleration) <= 0):
            raise ValueError('Invalid motion limits')


class CubicGantry1D:
    """Continuous position/velocity replanning, with analytic extrema checks.

    For fixed Y, both CoreXY motor velocities equal X velocity. Search follows
    the firmware's 10 ms geometric scan and eight bisections, without its float
    tolerance. A rejected command leaves the previous trajectory running.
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
        valid = (max(speeds) <= lim.max_speed and
                 max(accelerations) <= lim.max_acceleration and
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

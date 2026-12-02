"""CoreXY Hermite trajectory preview in SI units."""
import math

import numpy as np


def exceeds_limit(value, limit):
    return value > limit and not math.isclose(value, limit, rel_tol=1e-12, abs_tol=1e-12)


def brake_time(velocity, limits):
    vx, vy = velocity
    motor, ax, ay = limits
    return max(abs(vx + vy) / motor, abs(vx - vy) / motor, abs(vx) / ax, abs(vy) / ay)


def cubic(position, velocity, target, arrival, seconds, bounds, speed, acceleration):
    """Return Hermite coefficients if the entire approach respects the limits."""
    def coefficients(x, v, end, w):
        distance = end - x
        return x, v, (3 * distance / seconds - 2 * v - w) / seconds, (
            -2 * distance / seconds + v + w) / seconds**2

    def inside(t):
        return 0 < t < seconds

    def extrema(v, a, b):
        if b == 0:
            if a:
                yield -v / (2 * a)
            return
        discriminant = a * a - 3 * b * v
        if discriminant >= 0:
            root = math.sqrt(discriminant)
            q = -a - math.copysign(root, a)
            if q:
                yield q / (3 * b)
                yield v / q
            else:
                yield 0.

    axes = tuple(coefficients(*values) for values in zip(position, velocity, target, arrival))
    x, y = axes
    for sign in (1, -1):
        _, v, a, b = (a + sign * b for a, b in zip(x, y))
        peak = max(abs(v), abs(v + seconds * (2 * a + 3 * b * seconds)))
        if b:
            vertex = -a / (3 * b)
            if inside(vertex):
                peak = max(peak, abs(v + a * vertex))
        if exceeds_limit(peak, speed) or exceeds_limit(
                max(abs(2 * a), abs(2 * a + 6 * b * seconds)), acceleration[0]):
            return None

    for (x0, v, a, b), (lo, hi), limit in zip(axes, bounds, acceleration[1:]):
        if exceeds_limit(max(abs(2 * a), abs(2 * a + 6 * b * seconds)), limit):
            return None
        for t in (0., seconds, *(t for t in extrema(v, a, b) if inside(t))):
            p = x0 + t * (v + t * (a + t * b))
            if not lo - 1e-10 <= p <= hi + 1e-10:
                return None
    return np.array(axes).T

"""K5: replay the Pico's step generator to predict when each move's last step is due.

The Pico reports `observed_arrival_us` = when the step counts first equal the endpoint's
rounded step counts. A rest-to-rest cubic creeps over its last fraction of a step, so that
happens a few ms before `planned_arrival_us` (the trajectory's end), by an amount fixed by
the move's geometry and the 0.05 mm step grid. This module replays the firmware
(refactor/refactor-movement/gantry, as of commit 3ce7ecc) to predict that last-step time,
so K5 can test the Pico's step timing against its own plan:

    error = observed_arrival_us - predicted_last_step_us,   |error| <= 2 ms

Replayed in float32, as on the RP2040:
  * gantry.ino handoff(): a MOVE starts at start = (now / 1000 + LEAD_SEGS) * 1000 us,
    with now just after receipt (rx_us). T = t_ms * 1e-3 - (start - rx) * 1e-6 for
    scheduled moves; for automatic moves T comes from planned_arrival_us - start.
  * trajectory.cpp build(): one cubic Hermite piece from p0 to p1 over T (both at rest),
    then a hold at p1. eval() uses Horner form.
  * motion.cpp: each 1 ms segment ending at segEnd samples t = (segEnd - start) * 1e-6,
    converts with xyToSteps (CoreXY, X_SIGN = Y_SIGN = -1, 20 steps/mm), rounds with
    lroundf, and spreads that segment's steps evenly: step i of n fires at
    ceil(((segStart << 16) + I/2 + i*I) / 65536) us, I = (1000 << 16) // n.
  * arrival_timing.h: observed = the time of the step after which both counts equal the
    endpoint's rounded counts.
Runs on the Jetson's Python 3.6 and numpy 1.13.
"""
import math

import numpy as np

SEG_US = 1000
LEAD_SEGS = 3
STEPS_PER_MM = np.float32(20.0)
X_SIGN = np.float32(-1.0)
Y_SIGN = np.float32(-1.0)
F = np.float32


def lroundf(value):
    """C lroundf: round half away from zero."""
    value = float(value)
    return int(math.floor(value + .5)) if value >= 0 else -int(math.floor(-value + .5))


def xy_to_steps(x, y):
    """Table mm to CoreXY motor A/B step positions (float32, unrounded)."""
    mx, my = F(x) * X_SIGN, F(y) * Y_SIGN
    return F((mx + my) * STEPS_PER_MM), F((mx - my) * STEPS_PER_MM)


class Cubic:
    """trajectory.cpp build() for v0 = v1 = 0, followed by a hold at p1."""

    def __init__(self, p0, p1, T):
        """Store endpoints and duration T (s); precompute per-axis cubic coefficients."""
        self.p0 = (F(p0[0]), F(p0[1]))
        self.p1 = (F(p1[0]), F(p1[1]))
        self.T = F(T)
        T2, T3 = F(self.T * self.T), F(self.T * self.T * self.T)
        self.c2, self.c3 = [], []
        # Rest-to-rest Hermite: c2 = 3D/T^2, c3 = -2D/T^3 per axis.
        for axis in range(2):
            D = F(self.p1[axis] - self.p0[axis])
            self.c2.append(F(F(F(3) * D) / T2))
            self.c3.append(F(F(F(-2) * D) / T3))

    def position(self, t):
        """Position (mm) at t seconds after start, as eval() computes it."""
        t = F(t)
        if t >= self.T:  # past arrival: hold at p1
            return self.p1
        s = t if t > 0 else F(0)
        return tuple(F(self.p0[a] + s * F(F(0) + s * F(self.c2[a] + s * self.c3[a]))) for a in range(2))


def step_times(seg_start, count):
    """motion.cpp startAxis()/service(): when each of `count` steps fires in a segment."""
    interval = (SEG_US << 16) // count
    first = (seg_start << 16) + interval // 2
    return [-(-(first + i * interval) // 65536) for i in range(count)]


def scheduled_T(rx_us, start_us, t_ms):
    """Duration (s) of a scheduled MOVE: t_ms minus the lead from receipt to start."""
    return F(F(F(t_ms) * F(1e-3)) - F(F(start_us - rx_us) * F(1e-6)))


def start_us(rx_us, delay_us=0):
    """Trajectory start: LEAD_SEGS segments after the 1 ms segment containing receipt."""
    return ((rx_us + delay_us) // SEG_US + LEAD_SEGS) * SEG_US


def predict_last_step(p0, p1, rx_us, planned_us, t_ms=0, delay_us=0, limit_ms=6000):
    """Predicted observed_arrival_us for a rest-to-rest MOVE from p0 to p1 (table mm)."""
    start = start_us(rx_us, delay_us)
    T = scheduled_T(rx_us, start, t_ms) if t_ms else F((planned_us - start) * 1e-6)
    curve = Cubic(p0, p1, T)
    counts = [lroundf(v) for v in xy_to_steps(*curve.p0)]
    target = [lroundf(v) for v in xy_to_steps(*curve.p1)]
    if counts == target:  # move shorter than one step: no arrival step
        return None
    seg_start = start
    # Step through 1 ms segments as core 1 does, up to limit_ms.
    for _ in range(limit_ms):
        seg_end = seg_start + SEG_US
        t = F(F(seg_end - start) * F(1e-6))
        wanted = [lroundf(v) for v in xy_to_steps(*curve.position(t))]
        last = None
        # Each motor emits this segment's steps evenly spread.
        for axis in range(2):
            delta = wanted[axis] - counts[axis]
            if delta:  # this motor steps in this segment
                times = step_times(seg_start, abs(delta))
                counts[axis] = wanted[axis]
                # Track this motor's final step when it reaches the endpoint.
                if counts == target or wanted[axis] == target[axis]:
                    last = max(last or 0, times[-1])
        if counts == target and last is not None:  # both motors at endpoint
            return last
        seg_start = seg_end
    return None

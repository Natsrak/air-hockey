"""Center-line triggered, straight-line interception; millimeters and monotonic seconds."""
from collections import deque
import math


class Predictor:
    def __init__(self, center_y, defense_y, xmin, xmax, max_gap=.12, window=.10):
        if not all(math.isfinite(v) for v in (center_y, defense_y, xmin, xmax, max_gap, window)):
            raise ValueError('Finite geometry/timing required')
        if defense_y >= center_y or xmin >= xmax or min(max_gap, window) <= 0:
            raise ValueError('Invalid defensive segment/timing')
        self.center_y, self.defense_y = center_y, defense_y
        self.xmin, self.xmax = xmin, xmax
        self.max_gap, self.window = max_gap, window
        self.samples = deque()
        self.armed = False

    def reset(self):
        """Require fresh opponent-side observations before the next trial."""
        self.samples.clear()
        self.armed = False

    def update(self, t, xy):
        if xy is None or not all(math.isfinite(v) for v in (t, *xy)):
            self.samples.clear()
            self.armed = False
            return None
        previous = self.samples[-1] if self.samples else None
        if previous and (t <= previous[0] or t-previous[0] > self.max_gap):
            self.samples.clear()
            self.armed = False
            previous = None
        if previous and math.hypot(xy[0]-previous[1], xy[1]-previous[2])/(t-previous[0]) > 5000:
            self.samples.clear()
            self.armed = False
            return None
        # A fresh trial must approach from clearly above center; tiny jitter
        # around the line cannot repeatedly trigger the same puck.
        if xy[1] >= self.center_y+5:
            self.armed = True
        self.samples.append((t, float(xy[0]), float(xy[1])))
        while len(self.samples) > 2 and t-self.samples[0][0] > self.window:
            self.samples.popleft()
        if not self.armed or previous is None or not previous[2] > self.center_y >= xy[1]:
            return None
        self.armed = False
        # Trigger on the FIRST observed defensive-side frame, using the
        # straddling pair immediately (or the short history if already available).
        # Do not wait for more post-crossing frames before dispatching.
        n = len(self.samples)
        mt = sum(s[0]-t for s in self.samples)/n
        mx = sum(s[1] for s in self.samples)/n
        my = sum(s[2] for s in self.samples)/n
        denom = sum((s[0]-t-mt)**2 for s in self.samples)
        vx = sum((s[0]-t-mt)*(s[1]-mx) for s in self.samples)/denom
        vy = sum((s[0]-t-mt)*(s[2]-my) for s in self.samples)/denom
        residual = max(math.hypot(s[1]-(mx+vx*(s[0]-t-mt)), s[2]-(my+vy*(s[0]-t-mt))) for s in self.samples)
        if vy >= -40 or residual > 8:
            return None
        dt = (self.defense_y-xy[1])/vy
        if dt <= 0:
            return None
        x = xy[0]+vx*dt
        return dict(crossing_x_mm=x, target_x_mm=max(self.xmin, min(self.xmax, x)),
                    target_y_mm=self.defense_y, arrival_monotonic_s=t+dt,
                    vx_mm_s=vx, vy_mm_s=vy,
                    fit_samples=n, fit_max_residual_mm=residual,
                    outside_workspace=not self.xmin <= x <= self.xmax)


def minimum_duration(dx, dy, vmax, amax, axmax=None, aymax=None):
    """Rest-to-rest cubic Hermite bounds used by gantry/trajectory.cpp, per CoreXY motor."""
    if not all(math.isfinite(v) for v in (dx, dy, vmax, amax)) or min(vmax, amax) <= 0:
        raise ValueError('Invalid displacement or motor limits')
    distance = max(abs(dx+dy), abs(dx-dy))
    duration = max(1.5*distance/vmax, math.sqrt(6*distance/amax))
    for displacement, limit in ((dx, axmax), (dy, aymax)):
        if limit is not None:
            if not math.isfinite(limit) or limit <= 0:
                raise ValueError('Invalid axis acceleration')
            duration = max(duration, math.sqrt(6*abs(displacement)/limit))
    return duration

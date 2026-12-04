"""Detect sustained loss or repeated policy destinations during continuous play."""
import random

from air_hockey_control.planner import distance_xy


class PuckStall:
    SECONDS = 1.
    TOLERANCE_M = .010

    def __init__(self):
        self.last_puck = self.last_seen = self.stationary_at = None
        self.loss_handled = self.repeat_handled = False
        self._clear_destinations()

    def _clear_destinations(self):
        self.destination = self.destination_since = None
        self.repeated = False

    def observe(self, puck, stamp):
        if puck is None:
            self._clear_destinations()
            return
        self.last_puck, self.last_seen = tuple(puck[:2]), stamp
        self.loss_handled = False
        if (self.stationary_at is None
                or distance_xy(self.last_puck, self.stationary_at) > self.TOLERANCE_M):
            self.stationary_at = self.last_puck
            self.repeat_handled = False
            self._clear_destinations()

    def request(self, destination, stamp):
        if self.last_seen != stamp or self.repeat_handled:
            return
        if self.destination is None or distance_xy(destination, self.destination) > self.TOLERANCE_M:
            self.destination, self.destination_since = tuple(destination), stamp
            self.repeated = False
        else:
            self.repeated = stamp - self.destination_since >= self.SECONDS

    def reason(self, stamp):
        if self.last_seen is None:
            return None
        if not self.loss_handled and stamp - self.last_seen >= self.SECONDS:
            return 'puck_lost'
        if self.repeated and not self.repeat_handled:
            return 'repeated_destination'
        return None

    def handled(self, reason):
        if reason == 'puck_lost':
            self.loss_handled = True
        else:
            self.repeat_handled = True


def recovery_target(last_puck, execution, workspace, is_2d):
    """Sample inside the half of each motion axis opposite the last puck fix."""
    target = []
    for axis, puck_axis in zip('xy' if is_2d else 'x', last_puck):
        lo, hi = execution[axis + '_min'], execution[axis + '_max']
        if workspace is not None:
            lo = max(lo, workspace[axis + 'min'] / 1000)
            hi = min(hi, workspace[axis + 'max'] / 1000)
        # Verify the intersection before interpolating. It may be degenerate for
        # an older model whose trained bounds only touch the firmware workspace.
        if lo >= hi:
            return None
        mid = (hi + lo) / 2
        margin = min(.005, (hi - lo) / 8)
        if puck_axis <= mid:
            target.append(random.uniform(mid + margin, hi - margin))
        else:
            target.append(random.uniform(lo + margin, mid - margin))
    return tuple(target) if is_2d else target[0]

"""Detect sustained loss or repeated policy destinations during continuous play."""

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


def recovery_target(last_puck, position, execution, workspace, is_2d):
    """Move in X toward the opposite rail while holding the settled Y position."""
    x, y = position
    lo, hi = execution['x_min'], execution['x_max']
    if workspace is not None:
        lo = max(lo, workspace['xmin'] / 1000)
        hi = min(hi, workspace['xmax'] / 1000)
    if lo >= hi:
        return None
    if is_2d:
        if not execution['y_min'] <= y <= execution['y_max']:
            return None
        if workspace is not None and not workspace['ymin'] / 1000 <= y <= workspace['ymax'] / 1000:
            return None

    margin = min(.005, (hi - lo) / 8)
    direction = 1 if last_puck[0] <= (lo + hi) / 2 else -1
    target_x = hi - margin if direction > 0 else lo + margin
    if direction * (target_x - x) < .0005:
        return None
    return (target_x, y) if is_2d else target_x

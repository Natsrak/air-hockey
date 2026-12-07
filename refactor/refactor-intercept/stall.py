"""Detect sustained loss or repeated policy destinations during continuous play."""
import random

from air_hockey_control.planner import distance_xy

LOW_Y_M = .150
CROSSOVER_Y_M = .100
SETTLE_TOLERANCE_M = .0005


class PuckStall:
    LOSS_SECONDS = 1.
    LOW_Y_LOSS_SECONDS = .6
    REPEAT_SECONDS = 1.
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
            self.repeated = stamp - self.destination_since >= self.REPEAT_SECONDS

    def reason(self, stamp):
        if self.last_seen is None:
            return None
        loss_seconds = self.LOW_Y_LOSS_SECONDS if self.last_puck[1] < LOW_Y_M else self.LOSS_SECONDS
        if not self.loss_handled and stamp - self.last_seen >= loss_seconds:
            return 'puck_lost'
        if self.repeated and not self.repeat_handled:
            return 'repeated_destination'
        return None

    def handled(self, reason):
        if reason == 'puck_lost':
            self.loss_handled = True
        else:
            self.repeat_handled = True


def motion_bounds(axis, execution, workspace):
    lo, hi = execution[axis + '_min'], execution[axis + '_max']
    if workspace is not None:
        lo = max(lo, workspace[axis + 'min'] / 1000)
        hi = min(hi, workspace[axis + 'max'] / 1000)
    return lo, hi


def recovery_waypoints(last_puck, position, execution, workspace, is_2d):
    """Return ordered stall recovery targets within the model and firmware bounds."""
    x, y = position
    x_lo, x_hi = motion_bounds('x', execution, workspace)
    if x_lo >= x_hi:
        return ()
    x_margin = min(.005, (x_hi - x_lo) / 8)
    far_x = x_hi - x_margin if x <= (x_lo + x_hi) / 2 else x_lo + x_margin
    low = min(y, last_puck[1]) < LOW_Y_M
    if not is_2d:
        x_target = far_x if low else random.uniform(x_lo + x_margin, x_hi - x_margin)
        return (x_target,) if abs(x_target - x) > SETTLE_TOLERANCE_M else ()

    y_lo, y_hi = motion_bounds('y', execution, workspace)
    if y_lo >= y_hi or not (x_lo <= x <= x_hi and y_lo <= y <= y_hi):
        return ()
    if low:
        # Cross at 100 mm or the current Y if already higher. With a raised
        # floor, leave space for the final leg down to the lowest allowed Y.
        clearance = min(.005, (y_hi - y_lo) / 2)
        turn_y = min(y_hi, max(CROSSOVER_Y_M, y, y_lo + clearance))
        goals = ((x, turn_y), (far_x, turn_y), (far_x, y_lo))
    else:
        y_margin = min(.005, (y_hi - y_lo) / 8)
        goals = ((random.uniform(x_lo + x_margin, x_hi - x_margin),
                  random.uniform(y_lo + y_margin, y_hi - y_margin)),)

    waypoints = []
    for goal in goals:
        if distance_xy(position, goal) > SETTLE_TOLERANCE_M:
            waypoints.append(goal)
            position = goal
    return tuple(waypoints)

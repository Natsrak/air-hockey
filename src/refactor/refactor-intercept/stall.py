"""Detect tracking loss, repeated policy destinations, or a stationary puck."""
from collections import deque
import random

from air_hockey_control.planner import distance_xy

LOW_Y_M = .150
CROSSOVER_Y_M = .075
SETTLE_TOLERANCE_M = .0005
# Telemetry can read a hair outside a bound the mallet was sent to; plan from the bound.
BOUND_SLACK_M = .001


class PuckStall:
    LOSS_SECONDS = 1.
    LOW_Y_LOSS_SECONDS = .6
    REPEAT_SECONDS = 1.
    TOLERANCE_M = .020
    STILL_SECONDS = 1.5
    STILL_RADIUS_M = .015

    def __init__(self):
        """Start with no puck history and no stall pending."""
        self.last_puck = self.last_seen = self.stationary_at = None
        self.first_seen = None
        self.tracking_frames = deque()
        self.loss_handled = self.repeat_handled = False
        self.still_anchor = self.still_since = None
        self._clear_destinations()

    def _clear_destinations(self):
        """Forget the policy destination being watched for repeats."""
        self.destination = self.destination_since = None
        self.repeated = False

    def observe(self, puck, stamp):
        """Record one camera frame's puck fix (or a miss) for stall detection."""
        if self.first_seen is None:  # Ignore misses until the puck is first seen.
            if puck is None:  # Still waiting for the first fix.
                return
            self.first_seen = stamp
        self.tracking_frames.append((stamp, puck is None))
        # Keep the longer window available when the latest fix crosses LOW_Y_M.
        cutoff = stamp - self.LOSS_SECONDS
        while self.tracking_frames[0][0] <= cutoff:  # Drop frames older than the loss window.
            self.tracking_frames.popleft()
        if puck is None:  # A miss invalidates the repeat watch.
            self._clear_destinations()
            return
        self.last_puck, self.last_seen = tuple(puck[:2]), stamp
        # Restart the stillness timer when the puck leaves its radius.
        if self.still_anchor is None or distance_xy(self.last_puck, self.still_anchor) > self.STILL_RADIUS_M:
            self.still_anchor, self.still_since = self.last_puck, stamp
        elif self.still_since is None:
            self.still_since = stamp
        # A moved puck resets the repeated-destination check.
        if (self.stationary_at is None
                or distance_xy(self.last_puck, self.stationary_at) > self.TOLERANCE_M):
            self.stationary_at = self.last_puck
            self.repeat_handled = False
            self._clear_destinations()

    def request(self, destination, stamp):
        """Note the policy's destination to detect it repeating for too long."""
        if self.last_seen != stamp or self.repeat_handled:  # Only on fresh puck fixes.
            return
        # A new destination restarts the timer; the same one accumulates time.
        if self.destination is None or distance_xy(destination, self.destination) > self.TOLERANCE_M:
            self.destination, self.destination_since = tuple(destination), stamp
            self.repeated = False
        else:
            self.repeated = stamp - self.destination_since >= self.REPEAT_SECONDS

    def reason(self, stamp):
        """Return the current stall reason, or None if play is progressing."""
        if self.last_seen is None:  # No puck yet, nothing to judge.
            return None
        loss_seconds = self.LOW_Y_LOSS_SECONDS if self.last_puck[1] < LOW_Y_M else self.LOSS_SECONDS
        cutoff = stamp - loss_seconds
        # Judge tracking loss only once a full window has elapsed.
        if cutoff >= self.first_seen:
            frames = missed = 0
            # Count misses within the loss window, newest first.
            for observed_at, missing in reversed(self.tracking_frames):
                if observed_at <= cutoff:  # Reached frames outside the window.
                    break
                frames += 1
                missed += missing
            # Mostly misses: lost; mostly hits: re-arm loss recovery.
            if missed * 2 > frames:
                return None if self.loss_handled else 'puck_lost'
            if missed * 2 < frames:  # Tracking is back; allow a new puck_lost.
                self.loss_handled = False
        # Puck has sat still long enough to need a sweep.
        if (self.still_since is not None and self.last_seen > self.still_since
                and stamp - self.still_since >= self.STILL_SECONDS):
            return 'stationary_puck'
        if self.repeated and not self.repeat_handled:  # Policy stuck on one target.
            return 'repeated_destination'
        return None

    def handled(self, reason):
        """Mark a stall reason as dealt with so it is not reported again."""
        # Each reason clears its own trigger.
        if reason == 'puck_lost':
            self.loss_handled = True
        elif reason == 'stationary_puck':
            self.still_since = None
            self._clear_destinations()
        else:
            self.repeat_handled = True


def motion_bounds(axis, execution, workspace):
    """Return one axis's (min, max) in metres, tightened to the firmware workspace."""
    lo, hi = execution[axis + '_min'], execution[axis + '_max']
    if workspace is not None:  # Workspace is in mm from the Pico.
        lo = max(lo, workspace[axis + 'min'] / 1000)
        hi = min(hi, workspace[axis + 'max'] / 1000)
    return lo, hi


def recovery_waypoints(last_puck, position, execution, workspace, is_2d, *, stationary_sweep=False):
    """Return ordered stall recovery targets within the model and firmware bounds."""
    x, y = position
    x_lo, x_hi = motion_bounds('x', execution, workspace)
    if x_lo >= x_hi:  # No X room to move.
        return ()
    x_margin = min(.005, (x_hi - x_lo) / 8)
    far_x = x_hi - x_margin if x <= (x_lo + x_hi) / 2 else x_lo + x_margin
    low = min(y, last_puck[1]) < LOW_Y_M
    if not is_2d:  # 1D policy: a single X move.
        x_target = far_x if stationary_sweep or low else random.uniform(x_lo + x_margin, x_hi - x_margin)
        return (x_target,) if abs(x_target - x) > SETTLE_TOLERANCE_M else ()

    y_lo, y_hi = motion_bounds('y', execution, workspace)
    # Give up if Y has no room or the mallet is well outside the bounds.
    if y_lo >= y_hi or not (x_lo - BOUND_SLACK_M <= x <= x_hi + BOUND_SLACK_M
                             and y <= y_hi + BOUND_SLACK_M):
        return ()
    # Below the model's floor (after a goal-mouth sweep, or telemetry a hair under it), or a
    # hair past another bound: plan from the bound. The first leg starts from the real position.
    x, y = min(max(x, x_lo), x_hi), min(max(y, y_lo), y_hi)
    far_x = x_hi - x_margin if x <= (x_lo + x_hi) / 2 else x_lo + x_margin
    # Low puck: cross above it, then drop. Otherwise sweep or jump to a random spot.
    if low and not stationary_sweep:
        # Cross at 75 mm or the current Y if already higher. With a raised
        # floor, leave space for the final leg down to the lowest allowed Y.
        clearance = min(.005, (y_hi - y_lo) / 2)
        turn_y = min(y_hi, max(CROSSOVER_Y_M, y, y_lo + clearance))
        goals = ((x, turn_y), (far_x, turn_y), (far_x, y_lo))
    else:
        y_margin = min(.005, (y_hi - y_lo) / 8)
        if stationary_sweep:  # L-shaped sweep to the far corner to nudge a still puck.
            far_y = y_hi - y_margin if y <= (y_lo + y_hi) / 2 else y_lo + y_margin
            goals = ((x, far_y), (far_x, far_y))
        else:
            goals = ((random.uniform(x_lo + x_margin, x_hi - x_margin),
                      random.uniform(y_lo + y_margin, y_hi - y_margin)),)

    waypoints = []
    # Keep only legs long enough to be real moves.
    for goal in goals:
        if distance_xy(position, goal) > SETTLE_TOLERANCE_M:  # Skip legs already reached.
            waypoints.append(goal)
            position = goal
    return tuple(waypoints)

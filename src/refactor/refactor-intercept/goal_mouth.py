"""Detect a stationary puck at the robot goal and attempt one lateral sweep."""

import math
from stall import motion_bounds
from worker import MotionFault

GOAL_MOUTH_M = (.2582, .4022, -.028, .028)  # x min/max, y min/max
SWEEP_START = (.250, .052)  # y just above the y_min limit (51.4 mm, remeasured Dec 7)
SWEEP_END = (.410, .052)
STILL_SECONDS = 1.
MAX_FRAME_GAP_S = .15
STILL_RADIUS_M = .010
STAGE_SPEED_M_S = .20
SWEEP_SPEED_M_S = .75
CAMERA_STAGE_SPEED_M_S = .50
# Keep sweeping while the puck was seen in the mouth this recently. The mallet
# covers the mouth as it passes, so the puck can hide for most of one pass.
MOUTH_SEEN_S = 1.
MAX_SWEEP_PASSES = 10


class CameraGoalSweep:
    """Repeat a bounded sweep across the goal using Pico telemetry alone."""

    def __init__(self, controller, execution):
        """Clip the sweep ends to the workspace; leave no ends if it cannot fit."""
        self.controller = controller
        self.index = self.target = self.started = None
        self.at_goal = False
        self.suspended = False
        x_lo, x_hi = motion_bounds('x', execution, controller.workspace)
        left, right = max(SWEEP_START[0], x_lo + .010), min(SWEEP_END[0], x_hi - .010)
        self.ends = ()
        if right <= left:  # No X room for a sweep.
            return
        # 2D sweeps run along a line just above the goal; 1D sweeps only set X.
        if controller.is_2d:
            y_lo, y_hi = motion_bounds('y', execution, controller.workspace)
            goal_y = max(SWEEP_START[1], y_lo + .012)
            if goal_y > y_hi - .012:  # Sweep line outside the Y bounds.
                return
            self.ends = ((left, goal_y), (right, goal_y))
        else:
            self.ends = (left, right)

    def rejected(self, event):
        """Stop sweeping if the Pico rejected the sweep's own MOVE."""
        xy = self.target if self.controller.is_2d else (self.target, self.controller.meta['defense_y'])
        if xy == (event['target_x_m'], event['target_y_m']):  # Rejection was for our target.
            self.suspended = True

    def step(self, now, timeout):
        """Send the next sweep MOVE when the last one has settled; return its target."""
        if not self.ends or self.suspended:  # Sweep unavailable or given up.
            return
        # Wait for the current pass to arrive, then turn around.
        if self.target is not None:
            if not self.controller.settled_at(self.target, now):  # Still moving.
                if now - self.started >= timeout:  # Mallet never arrived.
                    raise MotionFault('Camera recovery sweep move timed out')
                return
            self.target = None
            self.index = 1 - self.index
            self.at_goal = True
        position = self.controller.idle_position(now)
        if position is None:  # No telemetry or mallet still moving.
            return
        if self.index is None:  # First move: head to the nearer end.
            left, right = (end[0] if self.controller.is_2d else end for end in self.ends)
            self.index = int(position[0] > (left + right) / 2)
        target = self.ends[self.index]
        x, y = target if self.controller.is_2d else (target, position[1])
        dx, dy = abs(x - position[0]), abs(y - position[1])
        distance = math.hypot(dx, dy)
        if distance <= .0005:  # Already at this end; aim for the other.
            self.index = 1 - self.index
            self.at_goal = True
            return
        speed = SWEEP_SPEED_M_S if self.at_goal else CAMERA_STAGE_SPEED_M_S
        limits = self.controller.meta
        # A rest-to-rest cubic peaks at 1.5d/t for speed and 6d/t² for acceleration.
        motor_distance = dx + dy
        duration = max(.02, 1.5 * distance / speed, 1.5 * motor_distance / limits['max_speed'],
                       math.sqrt(6 * motor_distance / limits['max_acceleration']),
                       math.sqrt(6 * dx / limits['max_acceleration_x']),
                       math.sqrt(6 * dy / limits['max_acceleration_y'])) + .005  # Pico handoff
        if duration > 5.:  # Longer than a MOVE may take; give up.
            self.suspended = True
            return
        if self.controller.target(target, arrival_duration=duration):  # MOVE accepted.
            self.target, self.started = target, now
            return target


class GoalSweep:
    def __init__(self):
        """Start with no still puck in the goal mouth and no sweep running."""
        self.anchor = self.since = self.last_seen = None
        self.attempted = False
        self.target = self.started = None
        self.passes = 0
        self.mouth_seen_at = None

    def observe(self, puck, on_table, stamp):
        """Track a puck in the goal mouth; return true once it has sat still long enough."""
        # Remember when the puck was last seen in the mouth; forget once it is elsewhere.
        if puck is not None:
            self.mouth_seen_at = stamp
        elif on_table is not None:
            x, y = on_table
            xmin, xmax, ymin, ymax = GOAL_MOUTH_M
            if not (xmin <= x <= xmax and ymin <= y <= ymax):
                self.mouth_seen_at = None
        # No puck in the mouth: reset, and re-arm the sweep once it is seen elsewhere.
        if puck is None:
            self.anchor = self.since = self.last_seen = None
            if on_table is not None:
                x, y = on_table
                xmin, xmax, ymin, ymax = GOAL_MOUTH_M
                if not (xmin <= x <= xmax and ymin <= y <= ymax):
                    self.attempted = False
            return False
        # Restart the stillness timer after a gap or if the puck moved.
        if (self.anchor is None or stamp - self.last_seen > MAX_FRAME_GAP_S
                or math.hypot(puck[0] - self.anchor[0], puck[1] - self.anchor[1]) > STILL_RADIUS_M):
            self.anchor, self.since = tuple(puck), stamp
        self.last_seen = stamp
        return not self.attempted and stamp - self.since >= STILL_SECONDS

    def rejected(self, event, emit):
        """Drop the sweep target if the Pico rejected that MOVE."""
        if self.target == (event['target_x_m'], event['target_y_m']):  # Rejection was ours.
            emit('goal_sweep_rejected', target_m=self.target, reason=event['reason'])
            self.target = None

    def step(self, ready, controller, now, timeout, emit):
        """Return true while recovery owns this frame's movement decisions."""
        # Sweep in progress: wait for arrival, then reverse. New sweep: stage at the start.
        if self.target is not None:
            if not controller.settled_at(self.target, now):  # Still moving.
                if now - self.started >= timeout:  # Mallet never arrived.
                    raise MotionFault(f'Goal sweep move timed out at target {self.target}')
                return True
            position = self.target
            if self.passes:  # a pass just ended, not the staging move
                again = (self.passes < MAX_SWEEP_PASSES and self.mouth_seen_at is not None
                         and now - self.mouth_seen_at <= MOUTH_SEEN_S)
                if not again:  # Puck gone from the mouth or out of passes.
                    self.target = None
                    emit('goal_sweep_complete', passes=self.passes)
                    return True
            target = SWEEP_START if position == SWEEP_END else SWEEP_END
            speed = SWEEP_SPEED_M_S
        elif ready:
            position = controller.idle_position(now)
            if position is None:  # Wait for the mallet to be idle.
                return True
            # Sweep line outside the allowed workspace: give up on this puck.
            if any(not controller.in_scripted_workspace(point) for point in (SWEEP_START, SWEEP_END)):
                self.attempted = True
                emit('goal_sweep_unavailable', reason='outside_execution_workspace')
                return False
            self.passes = 0
            target, speed = SWEEP_START, STAGE_SPEED_M_S
            if math.hypot(position[0] - target[0], position[1] - target[1]) <= .0005:  # Already staged.
                target, speed = SWEEP_END, SWEEP_SPEED_M_S
        else:
            return False

        # Peak speed of a rest-to-rest cubic is 1.5 times the average speed.
        distance = math.hypot(position[0] - target[0], position[1] - target[1])
        duration = min(5., max(.020, 1.5 * distance / speed))
        if controller.target(target, arrival_duration=duration, scripted=True):  # MOVE accepted.
            if speed == SWEEP_SPEED_M_S:  # Count sweep passes, not the staging move.
                self.passes += 1
            self.target, self.started = target, now
            self.attempted = True
            emit('goal_sweep_queued', target_m=target, duration_s=duration, sweep_pass=self.passes)
        return True


SEARCH_WAIT_S = 2.
SEARCH_SWEEP_PASSES = 4
FOUND_S = .2  # the puck must stay visible this long to end a search; one stray frame is not enough


class LostPuckSearch:
    """Retry loop after every lost-puck recovery, until the puck is seen.

    Wait SEARCH_WAIT_S. Low (puck last seen or mallet below LOW_Y_M): sweep the goal mouth
    SEARCH_SWEEP_PASSES times, then ask for the recovery again (the n). High: ask for the
    recovery again straight away (another random move). The caller checks for the puck every
    frame, so between every move. Once found, the search watches: if the puck vanishes again
    before stall detection is re-armed, it asks for a new recovery.
    """

    def __init__(self):
        """Start idle, with no search in progress."""
        self.phase = self.target = self.started = None  # phase: None, 'wait', 'sweep', 'watch'
        self.wait_until = self.seen_since = self.last_seen = None
        self.low = True
        self.passes = 0

    @property
    def active(self):
        """Whether a search (or its post-find watch) is running."""
        return self.phase is not None

    @property
    def watching(self):
        """Whether the puck was found and the search is watching for it to vanish."""
        return self.phase == 'watch'

    def start(self, now, low=True):
        """Begin a search: wait first, then sweep if the loss was low on the table."""
        self.phase, self.wait_until, self.low = 'wait', now + SEARCH_WAIT_S, low
        self.target = self.seen_since = None
        self.passes = 0

    def cancel(self):
        """End the search and forget any sweep target."""
        self.phase = self.target = self.seen_since = None

    def found(self, seen, now):
        """Return true once the puck has stayed visible for FOUND_S; the search then watches."""
        if not seen:  # A miss restarts the visibility timer.
            self.seen_since = None
            return False
        if self.seen_since is None:  # First frame seen.
            self.seen_since = now
        if now - self.seen_since < FOUND_S:  # Not visible long enough yet.
            return False
        self.phase, self.target, self.last_seen = 'watch', None, now
        return True

    def lost_again(self, seen, now):
        """While watching: return true when the puck has been gone for SEARCH_WAIT_S again."""
        if seen:  # Puck still visible.
            self.last_seen = now
        return now - self.last_seen >= SEARCH_WAIT_S

    def rejected(self, event, emit):
        """Return true when the rejected MOVE was this search's; the caller then retries the recovery."""
        if self.target is None or self.target != (event['target_x_m'], event['target_y_m']):  # Not ours.
            return False
        emit('lost_puck_search_rejected', target_m=self.target, reason=event['reason'])
        self.cancel()
        return True

    def step(self, controller, now, timeout, emit):
        """Return true when the recovery should run again (sweeps done, impossible, or a high loss)."""
        # Wait phase: pause, then retry (high loss) or start sweeping the goal mouth.
        if self.phase == 'wait':
            if now < self.wait_until:  # Still waiting.
                return False
            if not self.low:  # High loss: ask for another recovery move.
                emit('lost_puck_search_retry')
                self.cancel()
                return True
            # Sweep line outside the allowed workspace.
            if any(not controller.in_scripted_workspace(point) for point in (SWEEP_START, SWEEP_END)):
                emit('lost_puck_search_unavailable', reason='outside_execution_workspace')
                self.cancel()
                return True
            self.phase = 'sweep'
        # Mid-sweep: wait for arrival, then reverse. Otherwise stage at the sweep start.
        if self.target is not None:
            if not controller.settled_at(self.target, now):  # Still moving.
                if now - self.started >= timeout:  # Mallet never arrived.
                    raise MotionFault(f'Lost-puck sweep move timed out at target {self.target}')
                return False
            if self.passes >= SEARCH_SWEEP_PASSES:  # All passes done; retry the recovery.
                emit('lost_puck_search_sweeps_done', passes=self.passes)
                self.cancel()
                return True
            # Keep self.target until the next MOVE is accepted, so a busy worker just retries.
            position = self.target
            target, speed = SWEEP_START if position == SWEEP_END else SWEEP_END, SWEEP_SPEED_M_S
        else:
            position = controller.idle_position(now)
            if position is None:  # Wait for the mallet to be idle.
                return False
            target, speed = SWEEP_START, STAGE_SPEED_M_S
            if math.hypot(position[0] - target[0], position[1] - target[1]) <= .0005:  # Already staged.
                target, speed = SWEEP_END, SWEEP_SPEED_M_S
        # Peak speed of a rest-to-rest cubic is 1.5 times the average speed.
        distance = math.hypot(position[0] - target[0], position[1] - target[1])
        duration = min(5., max(.020, 1.5 * distance / speed))
        if controller.target(target, arrival_duration=duration, scripted=True):  # MOVE accepted.
            if speed == SWEEP_SPEED_M_S:  # Count sweep passes, not the staging move.
                self.passes += 1
            self.target, self.started = target, now
            emit('lost_puck_search_sweep', target_m=target, duration_s=duration, sweep_pass=self.passes)
        return False

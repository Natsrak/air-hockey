"""Detect a stationary puck at the robot goal and attempt one lateral sweep."""

import math
from stall import motion_bounds
from worker import MotionFault

GOAL_MOUTH_M = (.2582, .4022, -.028, .028)  # x min/max, y min/max
SWEEP_START = (.250, .056)
SWEEP_END = (.410, .056)
STILL_SECONDS = 1.
MAX_FRAME_GAP_S = .15
STILL_RADIUS_M = .010
STAGE_SPEED_M_S = .20
SWEEP_SPEED_M_S = .75
CAMERA_STAGE_SPEED_M_S = .50


class CameraGoalSweep:
    """Repeat a bounded sweep across the goal using Pico telemetry alone."""

    def __init__(self, controller, execution):
        self.controller = controller
        self.index = self.target = self.started = None
        self.at_goal = False
        self.suspended = False
        x_lo, x_hi = motion_bounds('x', execution, controller.workspace)
        left, right = max(SWEEP_START[0], x_lo + .010), min(SWEEP_END[0], x_hi - .010)
        self.ends = ()
        if right <= left:
            return
        if controller.is_2d:
            y_lo, y_hi = motion_bounds('y', execution, controller.workspace)
            goal_y = max(SWEEP_START[1], y_lo + .012)
            if goal_y > y_hi - .012:
                return
            self.ends = ((left, goal_y), (right, goal_y))
        else:
            self.ends = (left, right)

    def rejected(self, event):
        xy = self.target if self.controller.is_2d else (self.target, self.controller.meta['defense_y'])
        if xy == (event['target_x_m'], event['target_y_m']):
            self.suspended = True

    def step(self, now, timeout):
        if not self.ends or self.suspended:
            return
        if self.target is not None:
            if not self.controller.settled_at(self.target, now):
                if now - self.started >= timeout:
                    raise MotionFault('Camera recovery sweep move timed out')
                return
            self.target = None
            self.index = 1 - self.index
            self.at_goal = True
        position = self.controller.idle_position(now)
        if position is None:
            return
        if self.index is None:
            left, right = (end[0] if self.controller.is_2d else end for end in self.ends)
            self.index = int(position[0] > (left + right) / 2)
        target = self.ends[self.index]
        x, y = target if self.controller.is_2d else (target, position[1])
        dx, dy = abs(x - position[0]), abs(y - position[1])
        distance = math.hypot(dx, dy)
        if distance <= .0005:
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
        if duration > 5.:
            self.suspended = True
            return
        if self.controller.target(target, arrival_duration=duration):
            self.target, self.started = target, now
            return target


class GoalSweep:
    def __init__(self):
        self.anchor = self.since = self.last_seen = None
        self.attempted = False
        self.target = self.started = None

    def observe(self, puck, on_table, stamp):
        if puck is None:
            self.anchor = self.since = self.last_seen = None
            if on_table is not None:
                x, y = on_table
                xmin, xmax, ymin, ymax = GOAL_MOUTH_M
                if not (xmin <= x <= xmax and ymin <= y <= ymax):
                    self.attempted = False
            return False
        if (self.anchor is None or stamp - self.last_seen > MAX_FRAME_GAP_S
                or math.hypot(puck[0] - self.anchor[0], puck[1] - self.anchor[1]) > STILL_RADIUS_M):
            self.anchor, self.since = tuple(puck), stamp
        self.last_seen = stamp
        return not self.attempted and stamp - self.since >= STILL_SECONDS

    def rejected(self, event, emit):
        if self.target == (event['target_x_m'], event['target_y_m']):
            emit('goal_sweep_rejected', target_m=self.target, reason=event['reason'])
            self.target = None

    def step(self, ready, controller, now, timeout, emit):
        """Return true while recovery owns this frame's movement decisions."""
        if self.target is not None:
            if not controller.settled_at(self.target, now):
                if now - self.started >= timeout:
                    raise MotionFault(f'Goal sweep move timed out at target {self.target}')
                return True
            if self.target == SWEEP_END:
                self.target = None
                emit('goal_sweep_complete')
                return True
            position, target, speed = SWEEP_START, SWEEP_END, SWEEP_SPEED_M_S
        elif ready:
            position = controller.idle_position(now)
            if position is None:
                return True
            if any(not controller.in_scripted_workspace(point) for point in (SWEEP_START, SWEEP_END)):
                self.attempted = True
                emit('goal_sweep_unavailable', reason='outside_execution_workspace')
                return False
            target, speed = SWEEP_START, STAGE_SPEED_M_S
            if math.hypot(position[0] - target[0], position[1] - target[1]) <= .0005:
                target, speed = SWEEP_END, SWEEP_SPEED_M_S
        else:
            return False

        # Peak speed of a rest-to-rest cubic is 1.5 times the average speed.
        distance = math.hypot(position[0] - target[0], position[1] - target[1])
        duration = min(5., max(.020, 1.5 * distance / speed))
        if controller.target(target, arrival_duration=duration, scripted=True):
            self.target, self.started = target, now
            self.attempted = True
            emit('goal_sweep_queued', target_m=target, duration_s=duration)
        return True

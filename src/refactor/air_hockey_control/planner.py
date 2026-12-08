"""Deterministic, sensor-only candidate generation and ranking in SI units."""
from itertools import product
import math
import time
from typing import NamedTuple, Optional

import numpy as np
from numpy.polynomial import polynomial

from .motion import brake_time, cubic

FAMILIES = ('left_bank', 'right_bank', 'direct')
MIN_MOVE_S = .020
TIE_DISTANCE_M = .001
STALL_SPEED = .04
STALL_SECONDS = .20
STALL_POSITION_TOLERANCE = .004
STALL_BREAK_SPEED = .15
MIN_STRIKE_SPEED = .20
# Five-point Gauss-Legendre quadrature on [0, 1].
NODES = np.array([.046910077, .230765345, .5, .769234655, .953089923])
WEIGHTS = np.array([.118463443, .239314335, .284444444, .239314335, .118463443])


class PlanningTimeout(TimeoutError):
    """The current camera frame has too little time left for planning."""


def check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise PlanningTimeout()


class _Table(NamedTuple):
    width: float
    length: float
    puck_radius: float
    mallet_radius: float
    goal: tuple  # Usable puck-center interval
    rail_keepout: float  # Distance from the end rail to the straight, clear side rail
    rail_restitution: tuple
    mallet_restitution: float
    drag: float  # Constant rolling deceleration in m/s²
    shot_speeds: tuple


class Table(_Table):
    __slots__ = ()

    def __new__(cls, *args, **kwargs):
        table = super().__new__(cls, *args, **kwargs)
        table.validate()
        return table

    def validate(self):
        values = (self.width, self.length, self.puck_radius, self.mallet_radius,
                  *self.goal, self.rail_keepout, *self.rail_restitution,
                  self.mallet_restitution, self.drag, *self.shot_speeds)
        if (not all(math.isfinite(v) for v in values) or not self.shot_speeds
                or not 0 < self.puck_radius < self.width / 2
                or not self.puck_radius < self.goal[0] < self.goal[1] < self.width - self.puck_radius
                or not 0 < self.mallet_radius < self.width / 2
                or not self.puck_radius < self.rail_keepout < min(self.length, self.width) / 2
                or len(self.rail_restitution) != 2
                or not all(0 < v <= 1 for v in self.rail_restitution)
                or not 0 <= self.mallet_restitution <= 1 or self.drag < 0
                or min(self.shot_speeds) <= 0):
            raise ValueError('Invalid deterministic rink or collision parameters')

    @property
    def contact_radius(self):
        return self.puck_radius + self.mallet_radius


class Move(NamedTuple):
    target: tuple
    velocity: tuple
    duration: float


class Candidate(NamedTuple):
    family: str
    moves: tuple
    path_m: float
    contact_s: float
    puck_at_contact: tuple
    goal_x: Optional[float]


class Leg(NamedTuple):
    start: float
    end: float
    position: tuple
    velocity: tuple
    half_accel: tuple

    def at(self, elapsed):
        dt = elapsed - self.start
        return (tuple(p + dt * (v + dt * a) for p, v, a in
                      zip(self.position, self.velocity, self.half_accel)),
                tuple(v + 2 * dt * a for v, a in zip(self.velocity, self.half_accel)))


def distance_xy(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def time_to_distance(distance, speed, drag):
    if distance < 0 or speed <= 0 or speed**2 < 2 * drag * distance:
        return math.inf
    return 2 * distance / (speed + math.sqrt(speed**2 - 2 * drag * distance))


def corner_clear(table, start, end):
    """Conservative rectangular keepout at both ends of each side rail."""
    for a, b in ((start, end), (end, start)):
        if a[1] < table.rail_keepout or a[1] > table.length - table.rail_keepout:
            edge = table.rail_keepout if a[1] < table.rail_keepout else table.length - table.rail_keepout
            if not table.rail_keepout <= a[0] <= table.width - table.rail_keepout:
                return False
            if (a[1] - edge) * (b[1] - edge) < 0:
                x = a[0] + (b[0] - a[0]) * (edge - a[1]) / (b[1] - a[1])
                if not table.rail_keepout <= x <= table.width - table.rail_keepout:
                    return False
    return True


def predict(table, puck, horizon):
    """Piecewise quadratic motion with drag and inelastic straight-rail bounces."""
    x, y, vx, vy = map(float, puck)
    radius = table.puck_radius
    if not radius - .003 <= x <= table.width - radius + .003 or not radius <= y <= table.length - radius:
        return ()
    position = (min(table.width - radius, max(radius, x)), y)
    velocity = (vx, vy)
    legs = []
    elapsed = 0.
    while elapsed < horizon and len(legs) < 16:
        speed = math.hypot(*velocity)
        if speed < 1e-8:
            legs.append(Leg(elapsed, horizon, position, (0., 0.), (0., 0.)))
            break
        vx, vy = velocity
        x, y = position
        side = int(vx > 0)
        wall = table.width - radius if side else radius
        end = table.length - radius if vy > 0 else radius
        side_time = time_to_distance((wall - x) * speed / vx, speed, table.drag) if vx else math.inf
        end_time = time_to_distance((end - y) * speed / vy, speed, table.drag) if vy else math.inf
        stop = speed / table.drag if table.drag else math.inf
        duration = min(horizon - elapsed, side_time, end_time, stop)
        leg = Leg(elapsed, elapsed + duration, position, velocity,
                  tuple(-.5 * table.drag * v / speed for v in velocity))
        position, velocity = leg.at(leg.end)
        if not corner_clear(table, leg.position, position):
            # Keep the known straight portion up to entry into the corner keepout.
            lo, hi = elapsed, leg.end
            for _ in range(16):
                mid = (lo + hi) / 2
                if corner_clear(table, leg.position, leg.at(mid)[0]):
                    lo = mid
                else:
                    hi = mid
            if lo > elapsed:
                legs.append(Leg(elapsed, lo, leg.position, leg.velocity, leg.half_accel))
            break
        if duration > 0:
            legs.append(leg)
        elapsed = leg.end
        if duration == end_time:
            break
        if duration == side_time:
            position = wall, position[1]
            velocity = -velocity[0] * table.rail_restitution[side], velocity[1]
        elif duration == stop:
            velocity = (0., 0.)
    return tuple(legs)


def outgoing(table, position, goal_x, family, speed):
    """Aim through a goal coordinate with normal restitution at a bank."""
    x, y = position
    dy = table.length - y
    if dy <= 0:
        return None
    goal = (goal_x, table.length)
    if family == 'direct':
        dx = goal_x - x
        distance = math.hypot(dx, dy)
        if corner_clear(table, position, goal) and speed**2 > 2 * table.drag * distance:
            return dx * speed / distance, dy * speed / distance
        return None

    right = family == 'right_bank'
    wall = table.width - table.puck_radius if right else table.puck_radius
    restitution = table.rail_restitution[right]
    dx = wall - x
    if abs(dx) < .001:
        return None
    virtual_dx = dx + (wall - goal_x) / restitution
    bank = (wall, y + dy * dx / virtual_dx)
    if (not table.rail_keepout < bank[1] < table.length - table.rail_keepout
            or not corner_clear(table, position, bank) or not corner_clear(table, bank, goal)):
        return None
    distance = math.hypot(virtual_dx, dy)
    direction = virtual_dx / distance, dy / distance
    first_length = distance_xy(position, bank)
    bank_speed_sq = speed**2 - 2 * table.drag * first_length
    post_bank_scale = (direction[0] * restitution)**2 + direction[1]**2
    if bank_speed_sq * post_bank_scale > 2 * table.drag * distance_xy(bank, goal):
        return direction[0] * speed, direction[1] * speed
    return None


def strike(table, puck, incoming, desired):
    change = tuple(end - start for end, start in zip(desired, incoming))
    impulse = math.hypot(*change)
    if impulse < 1e-8:
        return None
    normal = tuple(value / impulse for value in change)
    position = tuple(p - table.contact_radius * n for p, n in zip(puck, normal))
    normal_speed = sum(v * n for v, n in zip(incoming, normal)) + impulse / (1 + table.mallet_restitution)
    return position, tuple(normal_speed * n for n in normal)


def path_length(coefficients, duration):
    t = duration * NODES[:, None]
    velocities = coefficients[1] + t * (2 * coefficients[2] + 3 * t * coefficients[3])
    return float(duration * np.dot(WEIGHTS, np.hypot(velocities[:, 0], velocities[:, 1])))


def clears_puck(coefficients, start, duration, legs, radius):
    """Check continuous relative separation on each overlapping puck leg."""
    covered = start
    for leg in legs:
        lo = max(start, leg.start)
        hi = min(start + duration, leg.end)
        if hi <= lo:
            continue
        if lo > covered + 1e-8:
            return False
        covered = hi
        offset, span = lo - start, hi - lo
        a, b, c, d = coefficients
        p, v = leg.at(lo)
        # Relative positions as a cubic over normalized time [0, 1].
        relative = np.array((a + offset * (b + offset * (c + offset * d)) - p,
                             span * (b + offset * (2*c + 3*offset*d) - v),
                             span**2 * (c + 3*offset*d - leg.half_accel),
                             span**3 * d))
        # A separating Bézier hull axis proves clearance without root solving.
        a, b, c, d = relative
        hull = np.array((a, a + b/3, a + (2*b+c)/3, a+b+c+d))
        if np.any(hull.min(axis=0) >= radius) or np.any(hull.max(axis=0) <= -radius):
            continue
        squared = polynomial.polyadd(*(polynomial.polymul(axis, axis) for axis in relative.T))
        roots = polynomial.polyroots(polynomial.polyder(squared))
        times = [0., 1., *(root.real for root in roots if abs(root.imag) < 1e-7 and 0 < root.real < 1)]
        if min(polynomial.polyval(np.array(times), squared)) < (radius - 1e-6)**2:
            return False
    return covered >= start + duration - 1e-8


class Planner:
    def __init__(self, table, bounds, speed, acceleration, tick=.02, selector=None):
        self.table = table
        self.bounds = tuple(tuple(map(float, axis)) for axis in bounds)
        self.speed = float(speed)
        self.acceleration = tuple(map(float, acceleration))
        self.tick = float(tick)
        self.selector = selector
        self.goal_targets = tuple(table.goal[0] + fraction * (table.goal[1] - table.goal[0])
                                  for fraction in (.5, .25, .75))

    def preview(self, mallet, target, velocity, duration):
        if duration < MIN_MOVE_S or max(abs(velocity[0]+velocity[1]),
                                       abs(velocity[0]-velocity[1])) > self.speed:
            return None
        braking = brake_time(velocity, self.acceleration)
        for p, v, (lo, hi) in zip(target, velocity, self.bounds):
            if not lo <= p <= hi or not lo <= p + v * braking / 2 <= hi:
                return None
        return cubic(mallet[:2], mallet[2:], target, velocity, duration, self.bounds,
                     self.speed, self.acceleration)

    def _motion(self, mallet, target, velocity, minimum=MIN_MOVE_S, deadline=None):
        first = max(1, math.ceil(minimum / self.tick - 1e-12))
        for index in range(first, math.ceil(1.5 / self.tick) + 1):
            check_deadline(deadline)
            duration = index * self.tick
            if duration < MIN_MOVE_S:
                continue
            coefficients = self.preview(mallet, target, velocity, duration)
            if coefficients is not None:
                yield Move(target, velocity, duration), coefficients

    def _incoming(self, puck, mallet, age, lead, horizon, goals, deadline):
        start = age + lead
        legs = predict(self.table, puck, horizon)
        possible = {family: [] for family in (*FAMILIES, 'block')}
        index = 0
        for tick in range(1, math.floor(horizon / self.tick) + 1):
            check_deadline(deadline)
            eta = tick * self.tick
            duration = eta - start
            if duration < MIN_MOVE_S or not legs or eta > legs[-1].end:
                continue
            while legs[index].end < eta:
                index += 1
            point, incoming = legs[index].at(eta)
            if incoming[1] >= 0:
                continue
            # Add a faster return when incoming momentum would make the normal
            # contact speed too low with the configured goal-speed samples.
            restitution = self.table.mallet_restitution
            active_speed = (1 + restitution) * MIN_STRIKE_SPEED + restitution * math.hypot(*incoming) + .15
            speeds = self.table.shot_speeds
            if active_speed > max(speeds):
                speeds = (*speeds, active_speed)
            for family, goal, speed in product(FAMILIES, goals, speeds):
                desired = outgoing(self.table, point, goal, family, speed)
                solved = None if desired is None else strike(self.table, point, incoming, desired)
                if solved:
                    target, velocity = solved
                    if (velocity[1] > 0 and math.hypot(*velocity) >= MIN_STRIKE_SPEED
                            and all(lo <= p <= hi for p, (lo, hi) in zip(target, self.bounds))):
                        possible[family].append((distance_xy(mallet[:2], target), target, velocity,
                                                 duration, eta, point, goal))
            target = point[0], point[1] - self.table.contact_radius
            if all(lo <= p <= hi for p, (lo, hi) in zip(target, self.bounds)):
                possible['block'].append((distance_xy(mallet[:2], target), target, (0., 0.),
                                          duration, eta, point, None))
        results = []
        for family, options in possible.items():
            if family == 'block' and results:
                break
            best = None
            for lower, target, velocity, duration, eta, point, goal in sorted(options, key=lambda option: option[0]):
                if best and lower > best.path_m + 1e-8:
                    break
                check_deadline(deadline)
                coefficients = self.preview(mallet, target, velocity, duration)
                if coefficients is None or not clears_puck(coefficients, start, duration, legs,
                                                           self.table.contact_radius):
                    continue
                candidate = Candidate(family, (Move(target, velocity, duration),),
                                      max(lower, path_length(coefficients, duration)), eta, point, goal)
                if best is None or candidate.path_m < best.path_m:
                    best = candidate
            if best is not None:
                results.append(best)
        return results

    def _stalled(self, point, mallet, goals, deadline):
        radius = self.table.contact_radius
        legs = stationary(point, 1.6)
        fastest = max(self.table.shot_speeds)
        results = []
        for family, goal in product(FAMILIES, goals):
            check_deadline(deadline)
            desired = outgoing(self.table, point, goal, family, fastest)
            if desired is None:
                continue
            normal = tuple(v / fastest for v in desired)
            contact = tuple(p - radius * n for p, n in zip(point, normal))
            stage = tuple(p - .025 * n for p, n in zip(contact, normal))
            already_staged = distance_xy(mallet[:2], stage) <= .002 and math.hypot(*mallet[2:]) <= .01
            strike_start = mallet if already_staged else (*stage, 0., 0.)

            strikes = []
            for speed in self.table.shot_speeds:
                if outgoing(self.table, point, goal, family, speed) is None:
                    continue
                velocity = tuple(n * speed / (1 + self.table.mallet_restitution) for n in normal)
                if math.hypot(*velocity) >= MIN_STRIKE_SPEED:
                    path = self._clear_motion(strike_start, contact, velocity, legs, deadline)
                    if path is not None:
                        strikes.append(path)
            if not strikes:
                continue

            # All strike speeds for this aim share the same staging routes.
            routes = (((), 0.),) if already_staged else self._staging_routes(
                point, normal, stage, mallet, legs, deadline)
            for moves, distance in routes:
                stage_time = sum(move.duration for move in moves)
                for shot, shot_distance in strikes:
                    results.append(Candidate(family, (*moves, shot), distance + shot_distance,
                                             stage_time + shot.duration, point, goal))
        return results

    def _staging_routes(self, point, normal, stage, mallet, legs, deadline):
        # Go directly to the staging point, or travel around either side.
        dx, dy = normal
        offset = self.table.contact_radius + .025
        for side in (0, -1, 1):
            via = ((point[0] + side * offset * dy, point[1] - side * offset * dx),
                   (stage[0] + side * offset * dy, stage[1] - side * offset * dx)) if side else ()
            state, distance, moves = mallet, 0., []
            for waypoint in (*via, stage):
                leg = self._clear_motion(state, waypoint, (0., 0.), legs, deadline)
                if leg is None:
                    break
                move, length = leg
                moves.append(move)
                distance += length
                state = (*waypoint, 0., 0.)
            else:
                yield tuple(moves), distance

    def _clear_motion(self, mallet, target, velocity, legs, deadline):
        check_deadline(deadline)
        if distance_xy(mallet[:2], legs[0].position) < self.table.contact_radius - 1e-6:
            return None
        braking = brake_time(velocity, self.acceleration)
        if not all(lo <= p <= hi and lo <= p + v * braking / 2 <= hi
                   for p, v, (lo, hi) in zip(target, velocity, self.bounds)):
            return None
        if not any(mallet[2:]) and not any(velocity) and len(legs) == 1:
            # Stopped-to-stopped Hermite paths traverse a straight segment.
            x, y = mallet[:2]
            dx, dy = target[0] - x, target[1] - y
            px, py = legs[0].position
            length_sq = dx*dx + dy*dy
            u = max(0., min(1., ((px-x)*dx + (py-y)*dy)/length_sq)) if length_sq else 0.
            if math.hypot(x + u*dx - px, y + u*dy - py) < self.table.contact_radius - 1e-6:
                return None
            # A zero-velocity cubic peaks at 1.5 * travel / time for speed
            # and 6 * travel / time² for acceleration. Skip impossible ticks.
            motor_distance = abs(dx) + abs(dy)
            motor_accel, ax, ay = self.acceleration
            minimum = max(1.5 * motor_distance / self.speed,
                          math.sqrt(6 * motor_distance / motor_accel),
                          math.sqrt(6 * abs(dx) / ax), math.sqrt(6 * abs(dy) / ay))
            path = next(self._motion(mallet, target, velocity, minimum, deadline), None)
            return (path[0], math.sqrt(length_sq)) if path else None
        for move, coefficients in self._motion(mallet, target, velocity, deadline=deadline):
            if clears_puck(coefficients, 0., move.duration, legs, self.table.contact_radius):
                return move, path_length(coefficients, move.duration)
        return None

    def refresh_strike(self, candidate, mallet, point, deadline=None):
        old = candidate.moves[-1]
        speed = math.hypot(*old.velocity) * (1 + self.table.mallet_restitution)
        desired = outgoing(self.table, point, candidate.goal_x, candidate.family, speed)
        if desired is None:
            return None
        target, velocity = strike(self.table, point, (0., 0.), desired)
        fresh = self._clear_motion(mallet, target, velocity, stationary(point, 1.6), deadline)
        if fresh is None:
            return None
        move, _ = fresh
        return Candidate(candidate.family, (*candidate.moves[:-1], move), candidate.path_m,
                         move.duration, point, candidate.goal_x)

    def candidates(self, puck, mallet, age=0., lead=0., horizon=1.5, stalled=False,
                   deadline=None, center_only=False):
        check_deadline(deadline)
        goals = self.goal_targets[:1] if center_only else self.goal_targets
        if not all(math.isfinite(value) for value in (*puck, *mallet, age, lead, horizon)):
            return ()
        if stalled:
            point = tuple(puck[:2])
            if (self.table.puck_radius <= point[0] <= self.table.width - self.table.puck_radius
                    and self.table.puck_radius <= point[1] <= self.table.length - self.table.puck_radius
                    and math.hypot(*puck[2:]) < STALL_SPEED):
                return tuple(self._stalled(point, mallet, goals, deadline))
        elif puck[3] < 0 and math.hypot(*puck[2:]) >= STALL_SPEED:
            return tuple(self._incoming(puck, mallet, age, lead, min(1.5, horizon), goals, deadline))
        return ()

    def choose(self, puck, mallet, rejected_move=None, **options):
        candidates = self.candidates(puck, mallet, **options)
        if rejected_move is not None:
            candidates = tuple(candidate for candidate in candidates
                               if not same_move(candidate.moves[0], rejected_move, self.tick))
        if not candidates:
            return None
        if self.selector and candidates[0].family != 'block':
            family = self.selector(puck, mallet, candidates)
            preferred = tuple(c for c in candidates if c.family == family)
            if preferred:
                candidates = preferred
        return rank(candidates)


def rank(candidates):
    shortest = min(c.path_m for c in candidates)
    bank_ties = [c for c in candidates if c.family.endswith('_bank')
                 and c.path_m <= shortest + TIE_DISTANCE_M]
    return min(bank_ties or candidates, key=lambda c: (c.path_m, c.contact_s, c.family))


def same_move(move, previous, tick):
    return (previous is not None and distance_xy(move.target, previous.target) < .001
            and distance_xy(move.velocity, previous.velocity) < .02
            and abs(move.duration - previous.duration) <= tick + 1e-8)


def stationary(point, duration):
    return (Leg(0., duration, point, (0., 0.), (0., 0.)),)


class Play:
    """Track a staged or dispatched shot using measured puck state and motion acknowledgements."""
    def __init__(self, planner):
        self.planner = planner
        self.reset()

    def reset(self):
        self.still_since = self.still_position = None
        self.candidate = None
        self.next_index = 0
        self.wait_until = 0.
        self.expected = ()
        self.rejected_move = None

    def rejected(self):
        if self.candidate is not None and self.next_index:
            self.rejected_move = self.candidate.moves[self.next_index - 1]
        self.candidate = None

    def observe(self, puck, stamp):
        if puck is None or math.hypot(*puck[2:]) >= STALL_BREAK_SPEED:
            if self.is_stalled(stamp):
                self.rejected_move = None
            self.still_since = self.still_position = None
        elif (self.still_position is None
              or distance_xy(puck[:2], self.still_position) > STALL_POSITION_TOLERANCE):
            if self.is_stalled(stamp):
                self.rejected_move = None
            self.still_since = stamp
            self.still_position = tuple(puck[:2])

    def is_stalled(self, stamp):
        return self.still_since is not None and stamp - self.still_since >= STALL_SECONDS

    def decide(self, puck, mallet, stamp, now, lead, horizon, settled,
               deadline=None, center_only=False):
        check_deadline(deadline)
        stalled = self.is_stalled(stamp)
        if self.candidate is not None:
            if self.expected:
                matching = next((leg for leg in self.expected if leg.start <= stamp <= leg.end), None)
                if matching is not None and distance_xy(puck[:2], matching.at(stamp)[0]) > .020:
                    self.candidate = None
                elif now < self.wait_until:
                    return None
                else:
                    self.candidate = None
            elif not stalled or distance_xy(puck[:2], self.candidate.puck_at_contact) > .006:
                self.candidate = None
            elif self.next_index == len(self.candidate.moves):
                if now < self.wait_until:
                    return None
                self.candidate = None
            elif not settled(self.candidate.moves[self.next_index - 1].target):
                if now < self.wait_until + .25:
                    return None
                self.candidate = None
            else:
                point = tuple(puck[:2])
                if self.next_index == len(self.candidate.moves) - 1:
                    refreshed = self.planner.refresh_strike(self.candidate, mallet, point, deadline)
                    if refreshed is not None:
                        return refreshed, self.next_index, None
                else:
                    move = self.candidate.moves[self.next_index]
                    path = self.planner.preview(mallet, move.target, move.velocity, move.duration)
                    if path is not None and clears_puck(path, 0., move.duration,
                                                         stationary(point, move.duration),
                                                         self.planner.table.contact_radius):
                        return self.candidate, self.next_index, None
                self.candidate = None
        # A confirmed stationary puck may still have a noisy short-frame velocity fit.
        motion = (*puck[:2], 0., 0.) if stalled else puck
        candidate = self.planner.choose(motion, mallet, age=max(0., now-stamp),
                                        lead=lead, horizon=horizon, stalled=stalled,
                                        deadline=deadline, center_only=center_only,
                                        rejected_move=self.rejected_move if stalled else None)
        if candidate is None or same_move(candidate.moves[0], self.rejected_move, self.planner.tick):
            return None
        return candidate, 0, None if stalled else stamp + candidate.contact_s

    def sent(self, candidate, index, contact_at, now, puck, stamp):
        self.candidate, self.next_index = candidate, index + 1
        self.rejected_move = None
        if contact_at is None:
            self.expected = ()
            self.wait_until = now + candidate.moves[index].duration + (
                .08 if self.next_index == len(candidate.moves) else 0.)
        else:
            self.expected = tuple(Leg(stamp + leg.start, stamp + leg.end, leg.position,
                                      leg.velocity, leg.half_accel)
                                  for leg in predict(self.planner.table, puck, candidate.contact_s))
            self.wait_until = contact_at + .08

# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Seeded shot proposals, classified by an isolated rollout of actual rail physics."""
import mujoco
import numpy as np
from decision_making.physics.air_hockey_physics import AirHockeyPhysics

SHOT_TYPES = ('direct', 'left_bank', 'right_bank', 'multi_bank', 'corner')
SLOW_OPENING_SECONDS = 1.154


class ShotSamplingError(ValueError):
    """No physically valid launch was found within the proposal budget."""


def slow_opening(trace):
    """Return whether a traced shot arrives no sooner than the slow-opening time."""
    return trace['arrival_seconds'] >= SLOW_OPENING_SECONDS - 1e-9


def wall_hit_category(hits):
    """Classify a shot type from its ordered rail and corner hits."""
    left, right = 'rail_left_straight', 'rail_right_straight'
    return ('corner' if 'corner' in hits else
            'direct' if not hits else
            'left_bank' if hits == [left] else
            'right_bank' if hits == [right] else
            'multi_bank' if len(hits) >= 2 and set(hits) <= {left, right} else 'other')


def interval(value, name, *, positive=False):
    """Validate a (low, high) range and return it as a float tuple."""
    a = np.asarray(value, dtype=float)
    # Reject malformed, unordered or (when required) non-positive ranges.
    if a.shape != (2,) or not np.isfinite(a).all() or a[0] > a[1] or (positive and a[0] <= 0):
        raise ValueError(f'{name} must be an ordered finite pair' + (' above zero' if positive else ''))
    return tuple(a)


class ShotSampler:
    def __init__(self, *, mixture=None, speed_range=(.35, .65),
                 launch_y_range=(.65, 1.15), max_attempts=300):
        """Validate the shot mixture and ranges and load a puck-only physics table."""
        self.mixture = dict({'direct': 1.} if mixture is None else mixture)
        weights = np.asarray(list(self.mixture.values()), dtype=float)
        # The mixture needs known shot types and usable non-negative weights.
        if (set(self.mixture)-set(SHOT_TYPES) or not np.isfinite(weights).all()
                or np.any(weights < 0) or weights.sum() <= 0):
            raise ValueError('Invalid shot mixture')
        self.weights = weights/weights.sum()
        self.speed_range = interval(speed_range, 'speed_range', positive=True)
        self.launch_y_range = interval(launch_y_range, 'launch_y_range', positive=True)
        # The proposal budget must be a positive integer.
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError('max_attempts must be positive')
        self.max_attempts = max_attempts
        self.physics = AirHockeyPhysics()
        model = self.physics.model
        mallet = model.geom('mallet_geom').id
        model.geom_contype[mallet] = model.geom_conaffinity[mallet] = 0
        self.radius = float(model.geom('puck_geom').size[0])
        self.width, self.length = 2*model.geom('table').size[:2]
        self.puck = model.geom('puck_geom').id
        self.names = {i: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ''
                      for i in range(model.ngeom)}

    def trace(self, position, velocity, *, defense_y, seconds, minimum_crossing_speed=None,
              required_wall_hits=None):
        """Count collision onsets (not solver contact frames) before crossing the line."""
        self.physics.reset(puck_position=position, puck_velocity=velocity)
        # Puck already touching a rail or corner at launch.
        if any(c.dist <= 0 and self.puck in (c.geom1, c.geom2)
               for c in self.physics.data.contact):
            return None  # Reject a proposal starting embedded in a boundary.
        previous, hits = set(), []
        dt = self.physics.model.opt.timestep
        # Simulate the free puck until it crosses the defense line or time runs out.
        for _ in range(int(np.ceil(seconds/dt))):
            mujoco.mj_step(self.physics.model, self.physics.data)
            s = {'puck_x': float(self.physics.data.qpos[self.physics._qpos['puck_x']]),
                 'puck_y': float(self.physics.data.qpos[self.physics._qpos['puck_y']]),
                 'time': float(self.physics.data.time)}
            active = set()
            # Collect the boundaries the puck is touching this step.
            for c in self.physics.data.contact:
                # Only penetrating contacts that involve the puck.
                if c.dist <= 0 and self.puck in (c.geom1, c.geom2):
                    other = c.geom2 if c.geom1 == self.puck else c.geom1
                    name = self.names[other]
                    # Adjacent corner segments are one collision region.
                    if name.startswith(('corner_', 'nub_')):
                        active.add('corner')
                    elif name.startswith('rail_'):
                        active.add(name)
            # A newly touched boundary is a new collision onset.
            if active - previous:
                hits.extend(sorted(active-previous))
                # Stop early once the hits stray from the required bank sequence.
                if required_wall_hits is not None and hits != required_wall_hits[:len(hits)]:
                    return None
            previous = active
            # Puck reached the defense line: report the shot.
            if s['puck_y'] <= defense_y:
                # Optionally reject shots that arrive too slowly.
                if minimum_crossing_speed is not None:
                    vx = self.physics.data.qvel[self.physics._dof['puck_x']]
                    vy = self.physics.data.qvel[self.physics._dof['puck_y']]
                    if np.hypot(vx, vy) < minimum_crossing_speed:  # too slow at the line
                        return None
                return {'shot_type': wall_hit_category(hits), 'wall_hits': hits,
                        'crossing_x': s['puck_x'], 'arrival_seconds': s['time'],
                        'arrival_speed': float(np.hypot(
                            self.physics.data.qvel[self.physics._dof['puck_x']],
                            self.physics.data.qvel[self.physics._dof['puck_y']]))}
        return None

    def sample(self, rng, *, defense_y, x_limits, seconds, shot_type=None, speed=None,
               accept_position=None, minimum_crossing_speed=None, aim_x_limits=None,
               speed_range=None, approach_angle_range=None, verify=None):
        """Propose seeded launches until one is verified as the requested shot type."""
        category = shot_type or rng.choice(list(self.mixture), p=self.weights)
        # Validate the requested shot type, speeds and approach angles.
        if category not in SHOT_TYPES:
            raise ValueError(f'Unknown shot_type: {category}')
        # Narrow the configured speed range only from within.
        if speed_range is None:
            speed_range = self.speed_range
        else:
            speed_range = interval(speed_range, 'speed_range', positive=True)
            if speed_range[0] < self.speed_range[0] or speed_range[1] > self.speed_range[1]:  # wider than configured
                raise ValueError('Requested speed range is outside the configured range')
        if speed is not None and not speed_range[0] <= speed <= speed_range[1]:  # fixed speed out of range
            raise ValueError('Shot speed is outside the configured range')
        # Approach angles are measured from straight down the table.
        if approach_angle_range is not None:
            approach_angle_range = interval(approach_angle_range, 'approach_angle_range')
            if not 0. <= approach_angle_range[0] <= approach_angle_range[1] < 90.:  # must aim toward the robot
                raise ValueError('Approach angles must be between 0 and 90 degrees')
        lo_y, hi_y = self.launch_y_range
        # Launches must start on the table and ahead of the defense line.
        if not defense_y+.07 < lo_y <= hi_y < self.length-self.radius:
            raise ValueError('launch_y_range must be inside table and ahead of defense line')
        required_walls = {'direct': [], 'left_bank': ['rail_left_straight'],
                          'right_bank': ['rail_right_straight']}.get(category)
        bank_heading = approach_angle_range is not None and category in ('left_bank', 'right_bank')
        aim_x_limits = x_limits if aim_x_limits is None else aim_x_limits
        verify = self.trace if verify is None else verify
        # Rejection-sample launches within the proposal budget.
        for _ in range(self.max_attempts):
            x = rng.uniform(self.radius+.01, self.width-self.radius-.01)
            y = rng.uniform(lo_y, hi_y)
            # Skip launch points the caller's filter rejects.
            if accept_position is not None and not accept_position((x, y)):
                continue
            # Draw a launch heading directly for angle-banded banks. For a
            # direct shot the goal opening already supplies the target.
            if bank_heading:
                angle = np.radians(rng.uniform(*approach_angle_range))
                side = -1. if category == 'left_bank' else 1.
                direction = np.array([side * np.sin(angle), -np.cos(angle)])
            else:
                direction = self._aim_direction(rng, x, y, defense_y, category, aim_x_limits)
                # Discard aimed shots outside the requested approach band.
                if approach_angle_range is not None:
                    angle = np.degrees(np.arctan2(abs(direction[0]), -direction[1]))
                    if not approach_angle_range[0] <= angle <= approach_angle_range[1]:  # outside the band
                        continue
            velocity = direction*(rng.uniform(*speed_range) if speed is None else speed)
            result = verify((x, y), velocity, defense_y=defense_y, seconds=seconds,
                            minimum_crossing_speed=minimum_crossing_speed,
                            required_wall_hits=required_walls)
            # Accept only the right shot type crossing inside the x window.
            if (result and result['shot_type'] == category
                    and x_limits[0] <= result['crossing_x'] <= x_limits[1]):
                return (x, y), tuple(velocity), result
        raise ShotSamplingError(f'Could not sample {category} within {self.max_attempts} attempts; '
                                'widen speed/launch ranges or increase shot_seconds. '
                                'Corner shots need a defense line below the corner region.')

    def _aim_direction(self, rng, x, y, defense_y, category, aim_x_limits):
        """Return a unit launch direction aimed for the given shot type."""
        # The rails change speed and angle, so nominal aim can be wider
        # than the acceptance window.
        target = rng.uniform(*aim_x_limits)
        left, right = self.radius, self.width-self.radius
        # Mirror across a rail for banks, unfold several widths for multi-banks, aim at the nearer side for corners.
        if category == 'left_bank':
            target = 2*left-target
        elif category == 'right_bank':
            target = 2*right-target
        elif category == 'multi_bank':
            target += rng.choice([-1., 1.])*rng.uniform(5., 12.)*(right-left)
        elif category == 'corner':
            target = left if x < self.width/2 else right
        direction = np.array([target-x, defense_y-y])
        # Corner shots aim at a point low in the corner region.
        if category == 'corner':
            direction[1] = rng.uniform(.07, .13)-y
        return direction / np.linalg.norm(direction)

    def close(self):
        """Release the sampler's physics table."""
        self.physics.close()

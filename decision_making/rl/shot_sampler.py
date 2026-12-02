"""Seeded shot proposals, classified by an isolated rollout of actual rail physics."""
import mujoco
import numpy as np
from decision_making.physics.air_hockey_physics import AirHockeyPhysics

SHOT_TYPES = ('direct', 'left_bank', 'right_bank', 'multi_bank', 'corner')
SLOW_OPENING_SECONDS = 1.154


def slow_opening(trace):
    return trace['arrival_seconds'] >= SLOW_OPENING_SECONDS - 1e-9


def interval(value, name, *, positive=False):
    a = np.asarray(value, dtype=float)
    if a.shape != (2,) or not np.isfinite(a).all() or a[0] > a[1] or (positive and a[0] <= 0):
        raise ValueError(f'{name} must be an ordered finite pair' + (' above zero' if positive else ''))
    return tuple(a)


class ShotSampler:
    def __init__(self, *, mixture=None, speed_range=(.35, .65),
                 launch_y_range=(.65, 1.15), max_attempts=300):
        self.mixture = dict({'direct': 1.} if mixture is None else mixture)
        weights = np.asarray(list(self.mixture.values()), dtype=float)
        if (set(self.mixture)-set(SHOT_TYPES) or not np.isfinite(weights).all()
                or np.any(weights < 0) or weights.sum() <= 0):
            raise ValueError('Invalid shot mixture')
        self.weights = weights/weights.sum()
        self.speed_range = interval(speed_range, 'speed_range', positive=True)
        self.launch_y_range = interval(launch_y_range, 'launch_y_range', positive=True)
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

    def trace(self, position, velocity, *, defense_y, seconds, minimum_crossing_speed=None):
        """Count collision onsets (not solver contact frames) before crossing the line."""
        self.physics.reset(puck_position=position, puck_velocity=velocity)
        if any(c.dist <= 0 and self.puck in (c.geom1, c.geom2)
               for c in self.physics.data.contact):
            return None  # Reject a proposal starting embedded in a boundary.
        previous, hits = set(), []
        dt = self.physics.model.opt.timestep
        for _ in range(int(np.ceil(seconds/dt))):
            mujoco.mj_step(self.physics.model, self.physics.data)
            s = {'puck_x': float(self.physics.data.qpos[self.physics._qpos['puck_x']]),
                 'puck_y': float(self.physics.data.qpos[self.physics._qpos['puck_y']]),
                 'time': float(self.physics.data.time)}
            active = set()
            for c in self.physics.data.contact:
                if c.dist <= 0 and self.puck in (c.geom1, c.geom2):
                    other = c.geom2 if c.geom1 == self.puck else c.geom1
                    name = self.names[other]
                    # Adjacent corner segments are one collision region.
                    if name.startswith(('corner_', 'nub_')):
                        active.add('corner')
                    elif name.startswith('rail_'):
                        active.add(name)
            hits.extend(sorted(active-previous))
            previous = active
            if s['puck_y'] <= defense_y:
                if minimum_crossing_speed is not None:
                    vx = self.physics.data.qvel[self.physics._dof['puck_x']]
                    vy = self.physics.data.qvel[self.physics._dof['puck_y']]
                    if np.hypot(vx, vy) < minimum_crossing_speed:
                        return None
                category = ('corner' if 'corner' in hits else
                            'direct' if not hits else
                            'left_bank' if hits == ['rail_left_straight'] else
                            'right_bank' if hits == ['rail_right_straight'] else
                            'multi_bank' if len(hits) >= 2 and
                            set(hits) <= {'rail_left_straight', 'rail_right_straight'} else 'other')
                return {'shot_type': category, 'wall_hits': hits,
                        'crossing_x': s['puck_x'], 'arrival_seconds': s['time'],
                        'arrival_speed': float(np.hypot(
                            self.physics.data.qvel[self.physics._dof['puck_x']],
                            self.physics.data.qvel[self.physics._dof['puck_y']]))}
        return None

    def sample(self, rng, *, defense_y, x_limits, seconds, shot_type=None, speed=None,
               accept_position=None, minimum_crossing_speed=None):
        category = shot_type or rng.choice(list(self.mixture), p=self.weights)
        if category not in SHOT_TYPES:
            raise ValueError(f'Unknown shot_type: {category}')
        if speed is not None and not self.speed_range[0] <= speed <= self.speed_range[1]:
            raise ValueError('Shot speed is outside the configured range')
        lo_y, hi_y = self.launch_y_range
        if not defense_y+.07 < lo_y <= hi_y < self.length-self.radius:
            raise ValueError('launch_y_range must be inside table and ahead of defense line')
        for _ in range(self.max_attempts):
            x = rng.uniform(self.radius+.01, self.width-self.radius-.01)
            y = rng.uniform(lo_y, hi_y)
            if accept_position is not None and not accept_position((x, y)):
                continue
            target = rng.uniform(*x_limits)
            left, right = self.radius, self.width-self.radius
            if category == 'left_bank':
                target = 2*left-target
            elif category == 'right_bank':
                target = 2*right-target
            elif category == 'multi_bank':
                target += rng.choice([-1., 1.])*rng.uniform(5., 12.)*(right-left)
            elif category == 'corner':
                # Aim at lower corner/insert, above the nominal defense line.
                target = left if x < self.width/2 else right
            direction = np.array([target-x, defense_y-y])
            if category == 'corner':
                direction[1] = rng.uniform(.07, .13)-y
            direction /= np.linalg.norm(direction)
            velocity = direction*(rng.uniform(*self.speed_range) if speed is None else speed)
            result = self.trace((x, y), velocity, defense_y=defense_y, seconds=seconds,
                                minimum_crossing_speed=minimum_crossing_speed)
            if (result and result['shot_type'] == category
                    and x_limits[0] <= result['crossing_x'] <= x_limits[1]):
                return (x, y), tuple(velocity), result
        raise ValueError(f'Could not sample {category} within {self.max_attempts} attempts; '
                         'widen speed/launch ranges or increase shot_seconds. '
                         'Corner shots need a defense line below the corner region.')

    def close(self):
        self.physics.close()

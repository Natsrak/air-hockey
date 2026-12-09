"""Load physical controller parameters independently of any RL artifact."""
import json
import math

from .planner import Planner, Play, Table


class Deterministic:
    is_2d = velocity_mode = True
    timed_mode = False  # Deadlines are supplied separately from XY and terminal velocity.

    def __init__(self, path, rink, execute):
        """Load and validate the deterministic controller's table and motion settings."""
        settings = json.loads(path.read_text())

        def number(key):
            """Return a settings value, requiring a finite number."""
            value = settings[key]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f'{key} must be finite')
            return value

        # Refuse to drive the real gantry until the geometry has been checked
        if execute and settings.get('geometry_verified') is not True:
            raise ValueError('Confirm the physical deterministic geometry in ' + str(path))
        radius = number('puck_radius_mm') / 1000
        goal_left, goal_right = settings['goal_opening_mm']
        self.table = Table(rink['width_mm']/1000, rink['length_mm']/1000, radius,
                           number('mallet_radius_mm')/1000,
                           (goal_left/1000 + radius, goal_right/1000 - radius),
                           number('rail_keepout_mm')/1000, tuple(settings['rail_restitution']),
                           number('mallet_restitution'), number('drag_m_s2'),
                           tuple(settings['shot_speeds_m_s']))
        workspace = settings['workspace_mm']
        m = self.meta = dict(interface='deterministic_v1', action_size=4,
                             contact_radius=self.table.contact_radius,
                             defense_y=number('defense_y_mm')/1000,
                             control_period=number('control_period_s'),
                             episode_seconds=number('episode_seconds'),
                             max_speed=number('max_speed_m_s'),
                             max_acceleration=number('max_acceleration_m_s2'),
                             max_acceleration_x=number('max_acceleration_x_m_s2'),
                             max_acceleration_y=number('max_acceleration_y_m_s2'))
        # Convert the workspace to meters and keep the mallet inside the rink
        for axis, size in (('x', self.table.width), ('y', self.table.length)):
            lo, hi = (workspace[axis + end]/1000 for end in ('min', 'max'))
            if not self.table.mallet_radius <= lo < hi <= size - self.table.mallet_radius:
                raise ValueError('Deterministic workspace must keep the mallet inside the rink')
            m[axis + '_min'], m[axis + '_max'] = lo, hi
        # Defense line inside the workspace, sane control period, positive limits
        if (not m['y_min'] <= m['defense_y'] <= m['y_max']
                or not .02 <= m['control_period'] <= .10 or m['episode_seconds'] <= 0
                or min(m[k] for k in m if k.startswith('max_')) <= 0):
            raise ValueError('Invalid deterministic motion or timing settings')
        self.mid = (m['x_min'] + m['x_max']) / 2

    def play(self, execution, selector=None):
        """Build a Play whose planner uses the execution's bounds and motion limits."""
        bounds = tuple((execution[axis + '_min'], execution[axis + '_max']) for axis in ('x', 'y'))
        accel = tuple(execution[key] for key in
                      ('max_acceleration', 'max_acceleration_x', 'max_acceleration_y'))
        return Play(Planner(self.table, bounds, execution['max_speed'], accel,
                            execution['control_period'], selector=selector))

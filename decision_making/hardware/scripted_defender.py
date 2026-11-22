"""Match opponent decision rule and calibrated near-end adapter. Distances in meters."""
import numpy as np


def defender_target(puck, velocity, mallet, park, bounds, width, length, center_x,
                    puck_radius, mallet_radius, previous_mode):
    """Decide in the far-end frame. Bounds contain [min, max] for each axis."""
    puck = np.asarray(puck, dtype=float)
    target = np.array(park, dtype=float)
    if puck[1] < length / 2:
        mode = 'recover'
    elif velocity[1] > .1:
        mode = 'defend'
        t = max(0., (target[1] - puck[1]) / velocity[1])
        span = width - puck_radius - puck_radius
        z = (puck[0] + velocity[0] * t - puck_radius) % (2 * span)
        target[0] = puck_radius + (z if z <= span else 2 * span - z)
    else:
        direction = np.array([center_x, 0.]) - puck
        direction /= max(np.linalg.norm(direction), 1e-9)
        behind = puck - direction * (puck_radius + mallet_radius + .01)
        if previous_mode == 'strike' or np.linalg.norm(mallet - behind) < .025:
            mode = 'strike'
            target = puck + direction * .12
        else:
            mode = 'approach'
            target = behind
    return np.clip(target, bounds[:, 0], bounds[:, 1]), mode


def mirror(xy, length):
    return [xy[0], length - xy[1]]


class ScriptedDefender:
    is_2d = True

    def __init__(self, table):
        self.length = table['length_mm'] / 1000.
        self.width = table['width_mm'] / 1000.
        self.mid = self.width / 2
        self.park = [self.mid, .133445]
        # Far-end actuator ctrlranges and collision radii from air_hockey.xml.
        self.bounds = np.array([[.0367, .6197], [.7157, 1.3213]])
        self.meta = dict(interface='scripted_defender', park_x=self.mid, x_min=self.bounds[0, 0],
                         x_max=self.bounds[0, 1], y_min=self.length-self.bounds[1, 1],
                         y_max=self.length-self.bounds[1, 0], defense_y=self.park[1],
                         max_speed=.375, max_acceleration=1.75, max_acceleration_x=1.75,
                         max_acceleration_y=1.75, control_period=.020)
        self.mode = 'defend'

    def decide(self, puck, mallet):
        target, self.mode = defender_target(
            mirror(puck, self.length), (puck[2], -puck[3]), mirror(mallet, self.length),
            mirror(self.park, self.length), self.bounds, self.width, self.length, self.mid,
            .0275, .0367, self.mode)
        return mirror(target, self.length)


def installed_motion_limits(config, execution):
    for name, field, scale in [('max_speed', 'v_mm_ms', 1.),
                               ('max_acceleration', 'a_mm_ms2', 1000.),
                               ('max_acceleration_x', 'ax_mm_ms2', 1000.),
                               ('max_acceleration_y', 'ay_mm_ms2', 1000.)]:
        value = config[field] * scale
        if not np.isfinite(value) or value <= 0:
            raise ValueError('Invalid installed limit ' + field)
        execution[name] = min(execution[name], value)


def verify_landmarks(mapped_mm, measurements):
    landmarks = measurements['landmarks_mm']
    length = measurements['table']['length_mm']
    names = ['defensive_upper', 'defensive_lower', 'offensive_upper', 'offensive_lower', 'center']
    for xy, name in zip(mapped_mm, names):
        delta = np.subtract(mirror(xy, length), landmarks[name])
        if not np.linalg.norm(delta) <= (10. if name == 'center' else .1):
            raise ValueError('Calibrated reflection disagrees with ' + name)

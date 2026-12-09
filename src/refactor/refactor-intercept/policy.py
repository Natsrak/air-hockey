"""NumPy-only interception policy and observation contract; Python 3.6 compatible."""
import json
import math
import numpy as np
from observations import encode_observation


class Policy:
    GOAL_POSITION_INTERFACES = ('match_2d_v4', 'return_2d_v4')
    POSITION_2D_INTERFACES = ('interception_2d_v3',) + GOAL_POSITION_INTERFACES

    def __init__(self, path):
        """Load an exported .npz policy and validate its interface, weights and geometry."""
        with np.load(str(path), allow_pickle=False) as data:
            self.meta = json.loads(str(data['metadata'].item()))
            supported = self.POSITION_2D_INTERFACES + (
                'interception_1d_v3', 'interception_2d_velocity_v5', 'return_2d_velocity_v5',
                'match_2d_velocity_v5', 'interception_2d_velocity_time_v6',
                'return_2d_velocity_time_v6', 'match_2d_velocity_time_v6',
            )
            # Refuse artifacts this runtime cannot decode.
            if self.meta.get('format_version') != 1 or self.meta.get('interface') not in supported:
                raise ValueError(
                    f'Unsupported policy artifact {path} '
                    f'(format_version={self.meta.get("format_version")!r}, '
                    f'interface={self.meta.get("interface")!r})'
                )
            self.layers = [(data['w'+str(i)].copy(), data['b'+str(i)].copy())
                           for i in range(len(self.meta['hidden_sizes'])+1)]
        self.timed_mode = self.meta['interface'].endswith('_velocity_time_v6')
        if self.timed_mode:  # Timed policies also choose the arrival time.
            from actions import validate_arrival_time_range
            validate_arrival_time_range(self.meta['arrival_time_range_s'])
        self.velocity_mode = self.timed_mode or self.meta['interface'].endswith('_velocity_v5')
        self.is_2d = self.velocity_mode or self.meta['interface'] in self.POSITION_2D_INTERFACES
        if self.meta['interface'] == 'match_2d_v4':  # Older exports omit action_size.
            self.meta.setdefault('action_size', 2)
        self.observation_size = self.meta.get('observation_size', 8)
        # Check the observation layout matches the interface.
        if self.meta['interface'] == 'match_2d_v4' and self.observation_size not in (12, 16):
            raise ValueError('match_2d_v4 requires 12 or 16 observations')
        schema = self.meta.get('observation_schema', 'goal_v1' if self.observation_size == 12 else 'sensor_v1')
        if {'sensor_v1': 8, 'goal_v1': 12, 'opponent_position_v1': 16}.get(schema) != self.observation_size:  # Schema/size mismatch.
            raise ValueError('Invalid observation schema')
        if self.meta['interface'] == 'return_2d_v4' and (  # Return policy needs goal features.
                schema != 'goal_v1' or self.meta.get('action_size') != 2):
            raise ValueError('return_2d_v4 requires goal_v1 observations and two actions')
        sizes = [self.observation_size]+self.meta['hidden_sizes']+[5 if self.timed_mode else 4 if self.velocity_mode else 2 if self.is_2d else 1]
        # Every layer must have the expected shape and finite weights.
        for (w, b), ni, no in zip(self.layers, sizes, sizes[1:]):
            if w.shape != (no, ni) or b.shape != (no,) or not np.isfinite(w).all() or not np.isfinite(b).all():  # Corrupt layer.
                raise ValueError('Invalid actor weights')
        m = self.meta
        # Per-axis acceleration limits default to the shared limit.
        for key in ('max_acceleration_x', 'max_acceleration_y'):
            m.setdefault(key, m['max_acceleration'])
            if not math.isfinite(m[key]) or m[key] <= 0:  # Must be positive.
                raise ValueError('Invalid axis acceleration')
        values = [m[k] for k in ('x_min', 'x_max', 'max_speed', 'max_acceleration',
                                'defense_y', 'episode_seconds', 'control_period')]
        # Bounds must be ordered and limits positive.
        if not np.isfinite(values).all() or m['x_min'] >= m['x_max'] or min(values[2:]) <= 0:
            raise ValueError('Invalid policy geometry/timing')
        if self.is_2d:  # 2D policies also need valid Y bounds.
            extra = [m[k] for k in ('y_min', 'y_max', 'contact_radius')]
            if (not np.isfinite(extra).all() or m['y_min'] >= m['y_max']  # Defense line must lie inside Y.
                    or not m['y_min'] <= m['defense_y'] <= m['y_max']
                    or m['contact_radius'] <= 0):
                raise ValueError('Invalid XY geometry')
        self.mid = (m['x_min']+m['x_max'])/2
        self.half = (m['x_max']-m['x_min'])/2

    def predict(self, observation):
        """Run the tanh MLP actor on one observation and return its action."""
        x = np.asarray(observation, dtype=np.float32)
        if x.shape != (self.observation_size,) or not np.isfinite(x).all():  # Bad sensor input.
            raise ValueError('Expected {} finite observations'.format(self.observation_size))
        # Forward pass through each layer.
        for w, b in self.layers:
            x = np.tanh(np.dot(w, x)+b)
        return x.tolist() if self.is_2d else float(x[0])

    def target(self, action):
        """Convert a policy action into a mallet target in table metres."""
        # Decode according to the policy's action interface.
        if self.timed_mode:
            from actions import decode_timed_action
            return decode_timed_action(action, [[self.meta['x_min'], self.meta['x_max']],
                [self.meta['y_min'], self.meta['y_max']]], self.meta['max_speed'],
                self.meta['arrival_time_range_s']).tolist()
        if self.velocity_mode:  # Target plus arrival velocity.
            from actions import decode_action
            return decode_action(action, [[self.meta['x_min'], self.meta['x_max']],
                [self.meta['y_min'], self.meta['y_max']]], self.meta['max_speed']).tolist()
        if self.is_2d:  # Position-only 2D target.
            a = np.asarray(action, dtype=float)
            if a.shape != (2,) or not np.isfinite(a).all() or np.any(np.abs(a) > 1):  # Out-of-range action.
                raise ValueError('Expected two actions in [-1, 1]')
            low = np.array([self.meta['x_min'], self.meta['y_min']])
            high = np.array([self.meta['x_max'], self.meta['y_max']])
            return (low+(a+1)*.5*(high-low)).tolist()
        # 1D policy: action maps onto the X range only.
        if not math.isfinite(action) or not -1 <= action <= 1:
            raise ValueError('Action outside [-1, 1]')
        return self.mid+self.half*action

    def observation(self, puck, mallet, reference, elapsed, goal_features=(False, False, 0, 0), opponent=None):
        """Encode camera/telemetry only; legacy reference/time arguments are ignored."""
        result = encode_observation(puck, mallet, None if self.is_2d else self.meta, self.meta['defense_y'])
        if self.observation_size >= 12:  # Append goal events and score totals.
            from observations import encode_goal_features
            result = np.concatenate((result, encode_goal_features(*goal_features)))
        if self.observation_size == 16:  # Append the opponent mallet estimate.
            from observations import encode_opponent_features
            if opponent is None:  # This schema cannot run without it.
                raise ValueError('Opponent position, validity and age are required')
            result = np.concatenate((result, encode_opponent_features(*opponent)))
        return result


class PuckCoast:
    """Bridge short tracking gaps without treating predictions as measurements."""
    def __init__(self, seconds=.12):
        """Coast through tracking gaps up to this many seconds."""
        self.seconds = seconds
        self.last = None
        self.observed_at = None

    def update(self, timestamp, measured):
        """Return (puck state, age): the measurement, or a short extrapolation."""
        if measured is not None:  # Fresh measurement: store and pass through.
            self.last = np.asarray(measured, dtype=float).copy()
            self.observed_at = timestamp
            return self.last.copy(), 0.
        if self.last is None:  # Puck never seen yet.
            return None, None
        age = timestamp-self.observed_at
        if age <= 0 or age > self.seconds:  # Gap too long to coast.
            return None, age
        predicted = self.last.copy()
        predicted[:2] += predicted[2:]*age
        return predicted, age


class PuckTracker:
    """Short rolling velocity fit. Invalid/ambiguous observations clear history."""
    def __init__(self, window=.04, max_gap=.12):
        """Fit velocity over a window of seconds; reset after a longer gap."""
        self.samples = []
        self.window, self.max_gap = window, max_gap

    def update(self, timestamp, xy):
        """Add a puck position and return [x, y, vx, vy], or None until the fit is trusted."""
        if xy is None or not np.isfinite([timestamp]+list(xy)).all():  # Puck not seen.
            self.samples = []
            return None
        if self.samples:  # Check continuity with the previous sample.
            dt = timestamp-self.samples[-1][0]
            # A gap or a jump faster than 5 m/s breaks the track.
            if dt <= 0 or dt > self.max_gap or np.linalg.norm(np.asarray(xy)-self.samples[-1][1])/dt > 5:
                self.samples = []
                return None
        self.samples.append((timestamp, np.asarray(xy, dtype=float)))
        # Drop samples older than the fit window, keeping at least two.
        while len(self.samples) > 2 and timestamp-self.samples[0][0] > self.window:
            self.samples.pop(0)
        if len(self.samples) < 2:  # Need two samples for a velocity.
            return None
        ts = np.array([s[0]-timestamp for s in self.samples])
        points = np.array([s[1] for s in self.samples])
        centered = ts-ts.mean()
        velocity = np.dot(centered, points-points.mean(axis=0))/np.dot(centered, centered)
        residual = points-(points.mean(axis=0)+centered[:, None]*velocity)
        # A poor straight-line fit (e.g. a bounce) restarts from the latest sample.
        if np.max(np.linalg.norm(residual, axis=1)) > .008:
            self.samples = [self.samples[-1]]
            return None
        return np.concatenate((points[-1], velocity))

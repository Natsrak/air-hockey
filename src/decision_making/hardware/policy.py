# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""NumPy-only interception policy and observation contract; Python 3.6 compatible."""
import json
import math
import numpy as np
from decision_making.hardware.observations import encode_observation


XY_MATCH_INTERFACE = 'match_2d_v4'
XY_GOAL_INTERFACES = ('return_2d_v4', XY_MATCH_INTERFACE)


class Policy:
    def __init__(self, path):
        """Load an exported .npz actor and validate its metadata and weights."""
        with np.load(str(path), allow_pickle=False) as data:
            self.meta = json.loads(str(data['metadata'].item()))
            # Only accept known artifact formats and interfaces
            if self.meta.get('format_version') != 1 or self.meta.get('interface') not in (*XY_GOAL_INTERFACES, 'interception_1d_v3', 'interception_2d_v3', 'interception_2d_velocity_v5', 'return_2d_velocity_v5', 'match_2d_velocity_v5', 'interception_2d_velocity_time_v6', 'return_2d_velocity_time_v6', 'match_2d_velocity_time_v6'):
                raise ValueError('Unsupported policy artifact')
            self.layers = [(data['w'+str(i)].copy(), data['b'+str(i)].copy())
                           for i in range(len(self.meta['hidden_sizes'])+1)]
        self.timed_mode = self.meta['interface'].endswith('_velocity_time_v6')
        # Timed policies carry an arrival-time range to check
        if self.timed_mode:
            from decision_making.hardware.actions import validate_arrival_time_range
            validate_arrival_time_range(self.meta['arrival_time_range_s'])
        self.velocity_mode = self.timed_mode or self.meta['interface'].endswith('_velocity_v5')
        self.is_2d = self.velocity_mode or self.meta['interface'] in ('interception_2d_v3', *XY_GOAL_INTERFACES)
        self.observation_size = self.meta.get('observation_size', 8)
        schema = self.meta.get('observation_schema', 'goal_v1' if self.observation_size == 12 else 'sensor_v1')
        # Observation schema must agree with input size; goal-aware XY needs goal_v1
        if {'sensor_v1': 8, 'goal_v1': 12, 'opponent_position_v1': 16}.get(schema) != self.observation_size:
            raise ValueError('Invalid observation schema')
        if self.meta['interface'] in XY_GOAL_INTERFACES and (schema != 'goal_v1' or self.meta.get('action_size') != 2):
            raise ValueError('Goal-aware XY policies require goal_v1 observations and two actions')
        sizes = [self.observation_size]+self.meta['hidden_sizes']+[5 if self.timed_mode else 4 if self.velocity_mode else 2 if self.is_2d else 1]
        # Each layer's weights must match the expected sizes and be finite
        for (w, b), ni, no in zip(self.layers, sizes, sizes[1:]):
            if w.shape != (no, ni) or b.shape != (no,) or not np.isfinite(w).all() or not np.isfinite(b).all():
                raise ValueError('Invalid actor weights')
        m = self.meta
        # Per-axis acceleration limits default to the shared one
        for key in ('max_acceleration_x', 'max_acceleration_y'):
            m.setdefault(key, m['max_acceleration'])
            if not math.isfinite(m[key]) or m[key] <= 0:  # must be positive
                raise ValueError('Invalid axis acceleration')
        values = [m[k] for k in ('x_min', 'x_max', 'max_speed', 'max_acceleration',
                                'defense_y', 'episode_seconds', 'control_period')]
        # X range must be ordered; speeds, accelerations and timing positive
        if not np.isfinite(values).all() or m['x_min'] >= m['x_max'] or min(values[2:]) <= 0:
            raise ValueError('Invalid policy geometry/timing')
        # 2D policies also need a valid Y range containing the defense line
        if self.is_2d:
            extra = [m[k] for k in ('y_min', 'y_max', 'contact_radius')]
            if (not np.isfinite(extra).all() or m['y_min'] >= m['y_max']
                    or not m['y_min'] <= m['defense_y'] <= m['y_max']
                    or m['contact_radius'] <= 0):
                raise ValueError('Invalid XY geometry')
        self.mid = (m['x_min']+m['x_max'])/2
        self.half = (m['x_max']-m['x_min'])/2

    def predict(self, observation):
        """Run the actor MLP on one observation and return the raw [-1, 1] action."""
        x = np.asarray(observation, dtype=np.float32)
        # Reject wrong-sized or non-finite inputs
        if x.shape != (self.observation_size,) or not np.isfinite(x).all():
            raise ValueError('Expected {} finite observations'.format(self.observation_size))
        # Dense layers, each followed by tanh (output layer included)
        for w, b in self.layers:
            x = np.tanh(np.dot(w, x)+b)
        return x.tolist() if self.is_2d else float(x[0])

    def target(self, action):
        """Scale a raw action to a table-frame target in meters, by policy type."""
        # Timed, velocity, plain XY, or 1D X-only action layouts
        if self.timed_mode:
            from decision_making.hardware.actions import decode_timed_action
            return decode_timed_action(action, [[self.meta['x_min'], self.meta['x_max']],
                [self.meta['y_min'], self.meta['y_max']]], self.meta['max_speed'],
                self.meta['arrival_time_range_s']).tolist()
        if self.velocity_mode:
            from decision_making.hardware.actions import decode_action
            return decode_action(action, [[self.meta['x_min'], self.meta['x_max']],
                [self.meta['y_min'], self.meta['y_max']]], self.meta['max_speed']).tolist()
        if self.is_2d:
            a = np.asarray(action, dtype=float)
            # Must be two finite values in [-1, 1]
            if a.shape != (2,) or not np.isfinite(a).all() or np.any(np.abs(a) > 1):
                raise ValueError('Expected two actions in [-1, 1]')
            low = np.array([self.meta['x_min'], self.meta['y_min']])
            high = np.array([self.meta['x_max'], self.meta['y_max']])
            return (low+(a+1)*.5*(high-low)).tolist()
        # 1D: the single action must be finite and in [-1, 1]
        if not math.isfinite(action) or not -1 <= action <= 1:
            raise ValueError('Action outside [-1, 1]')
        return self.mid+self.half*action

    def observation(self, puck, mallet, reference, elapsed, goal_features=(False, False, 0, 0), opponent=None):
        """Encode camera/telemetry only; legacy reference/time arguments are ignored."""
        result = encode_observation(puck, mallet, None if self.is_2d else self.meta, self.meta['defense_y'])
        # Goal-aware schemas append goal events and scores
        if self.observation_size >= 12:
            from decision_making.hardware.observations import encode_goal_features
            result = np.concatenate((result, encode_goal_features(*goal_features)))
        # Opponent-aware schema also appends the opponent's position
        if self.observation_size == 16:
            from decision_making.hardware.observations import encode_opponent_features
            if opponent is None:  # required for this schema
                raise ValueError('Opponent position, validity and age are required')
            result = np.concatenate((result, encode_opponent_features(*opponent)))
        return result


class Reference:
    """Host approximation of the accepted cubic, anchored to send time.

    ACCEPTED duration includes firmware handoff delay. This is intentionally an
    approximation; firmware does not transmit the exact polynomial/start time.
    """
    def __init__(self, x):
        """Start at rest at position x (m)."""
        self.target, self.started, self.duration = float(x), 0., 0.
        self.c = (float(x), 0., 0., 0.)
        self.arrival_velocity = self.brake_seconds = 0.

    def state(self, now):
        """Return (position, velocity, target, time remaining) at time now."""
        t = max(0., now-self.started)
        remaining = max(0., self.duration-t)
        # After arrival: brake linearly from the arrival velocity, then hold
        if remaining == 0:
            b = min(max(0., t-self.duration), self.brake_seconds)
            if self.brake_seconds > 0:  # arrived moving: integrate the brake phase
                return (self.target+self.arrival_velocity*(b-b*b/(2*self.brake_seconds)),
                        self.arrival_velocity*(1-b/self.brake_seconds), self.target, 0.)
            return self.target, 0., self.target, 0.
        a, b, c, d = self.c
        return a+t*(b+t*(c+t*d)), b+t*(2*c+3*t*d), self.target, remaining

    def accept(self, target, sent_at, duration, velocity=0., brake_seconds=0.):
        """Replace the cubic with one from the current state to the new target."""
        # Need finite values and a positive duration
        if not np.isfinite([target, sent_at, duration]).all() or duration <= 0:
            raise ValueError('Invalid accepted move duration')
        x, v = self.state(sent_at)[:2]
        delta = target-x
        self.c = (x, v, (3*delta-(2*v+velocity)*duration)/duration**2,
                  (-2*delta+(v+velocity)*duration)/duration**3)
        self.target, self.started, self.duration = target, sent_at, duration
        self.arrival_velocity, self.brake_seconds = velocity, brake_seconds


class PuckCoast:
    """Bridge short tracking gaps without treating predictions as measurements."""
    def __init__(self, seconds=.12):
        """Coast for at most `seconds` after the last measurement."""
        self.seconds = seconds
        self.last = None
        self.observed_at = None

    def update(self, timestamp, measured):
        """Return (puck state, age): the measurement, or a constant-velocity guess."""
        # Fresh measurement: store it and pass it through
        if measured is not None:
            self.last = np.asarray(measured, dtype=float).copy()
            self.observed_at = timestamp
            return self.last.copy(), 0.
        if self.last is None:  # never seen the puck
            return None, None
        age = timestamp-self.observed_at
        # Give up once the gap exceeds the coast window
        if age <= 0 or age > self.seconds:
            return None, age
        predicted = self.last.copy()
        predicted[:2] += predicted[2:]*age
        return predicted, age


class PuckTracker:
    """Short rolling velocity fit. Invalid/ambiguous observations clear history."""
    def __init__(self, window=.04, max_gap=.12):
        """Fit over a `window`-second history; reset after gaps over `max_gap` s."""
        self.samples = []
        self.window, self.max_gap = window, max_gap

    def update(self, timestamp, xy):
        """Add a camera sample and return [x, y, vx, vy], or None if unreliable."""
        # Missing or non-finite sample clears the history
        if xy is None or not np.isfinite([timestamp]+list(xy)).all():
            self.samples = []
            return None
        # Reset on time gaps or implausible jumps (over 5 m/s)
        if self.samples:
            dt = timestamp-self.samples[-1][0]
            if dt <= 0 or dt > self.max_gap or np.linalg.norm(np.asarray(xy)-self.samples[-1][1])/dt > 5:
                self.samples = []
                return None
        self.samples.append((timestamp, np.asarray(xy, dtype=float)))
        # Drop samples older than the window, keeping at least two
        while len(self.samples) > 2 and timestamp-self.samples[0][0] > self.window:
            self.samples.pop(0)
        if len(self.samples) < 2:  # need two samples for a velocity
            return None
        ts = np.array([s[0]-timestamp for s in self.samples])
        points = np.array([s[1] for s in self.samples])
        centered = ts-ts.mean()
        velocity = np.dot(centered, points-points.mean(axis=0))/np.dot(centered, centered)
        residual = points-(points.mean(axis=0)+centered[:, None]*velocity)
        # Off-line points (over 8 mm) mean a bounce or bad detection: keep only the latest
        if np.max(np.linalg.norm(residual, axis=1)) > .008:
            self.samples = [self.samples[-1]]
            return None
        return np.concatenate((points[-1], velocity))

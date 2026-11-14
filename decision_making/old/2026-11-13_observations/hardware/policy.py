"""NumPy-only 1D policy and observation contract; Python 3.6 compatible."""
import json
import math
import numpy as np


class Policy:
    def __init__(self, path):
        with np.load(str(path), allow_pickle=False) as data:
            self.meta = json.loads(str(data['metadata'].item()))
            if self.meta.get('format_version') != 1 or self.meta.get('interface') != 'interception_1d_v1':
                raise ValueError('Unsupported policy artifact')
            self.layers = [(data['w'+str(i)].copy(), data['b'+str(i)].copy())
                           for i in range(len(self.meta['hidden_sizes'])+1)]
        sizes = [13]+self.meta['hidden_sizes']+[1]
        for (w, b), ni, no in zip(self.layers, sizes, sizes[1:]):
            if w.shape != (no, ni) or b.shape != (no,) or not np.isfinite(w).all() or not np.isfinite(b).all():
                raise ValueError('Invalid actor weights')
        m = self.meta
        values = [m[k] for k in ('x_min', 'x_max', 'max_speed', 'max_acceleration',
                                'defense_y', 'episode_seconds', 'control_period')]
        if not np.isfinite(values).all() or m['x_min'] >= m['x_max'] or min(values[2:]) <= 0:
            raise ValueError('Invalid policy geometry/timing')
        self.mid = (m['x_min']+m['x_max'])/2
        self.half = (m['x_max']-m['x_min'])/2

    def predict(self, observation):
        x = np.asarray(observation, dtype=np.float32)
        if x.shape != (13,) or not np.isfinite(x).all():
            raise ValueError('Expected 13 finite observations')
        for w, b in self.layers:
            x = np.tanh(np.dot(w, x)+b)
        return float(x[0])

    def target(self, action):
        if not math.isfinite(action) or not -1 <= action <= 1:
            raise ValueError('Action outside [-1, 1]')
        return self.mid+self.half*action

    def observation(self, puck, mallet, reference, elapsed):
        """SI units: puck/mallet=(x,y,vx,vy), reference=(x,v,target,remaining)."""
        px, py, pvx, pvy = puck
        mx, my, mvx, mvy = mallet
        rx, rv, target, remaining = reference
        m, mid, half = self.meta, self.mid, self.half
        speed, y = m['max_speed'], m['defense_y']
        out = np.array([(px-mid)/half, (py-y)/1.358, pvx/speed, pvy/speed,
                        (mx-mid)/half, (my-y)/1.358, mvx/speed, mvy/speed,
                        (rx-mid)/half, rv/speed, (target-mid)/half, remaining/5.,
                        elapsed/m['episode_seconds']], dtype=np.float32)
        if not np.isfinite(out).all() or elapsed < 0 or remaining < 0:
            raise ValueError('Invalid physical observation')
        return out


class Reference:
    """Host approximation of the accepted cubic, anchored to send time.

    ACCEPTED duration includes firmware handoff delay. This is intentionally an
    approximation; firmware does not transmit the exact polynomial/start time.
    """
    def __init__(self, x):
        self.target, self.started, self.duration = float(x), 0., 0.
        self.c = (float(x), 0., 0., 0.)

    def state(self, now):
        t = max(0., now-self.started)
        remaining = max(0., self.duration-t)
        if remaining == 0:
            return self.target, 0., self.target, 0.
        a, b, c, d = self.c
        return a+t*(b+t*(c+t*d)), b+t*(2*c+3*t*d), self.target, remaining

    def accept(self, target, sent_at, duration):
        if not np.isfinite([target, sent_at, duration]).all() or duration <= 0:
            raise ValueError('Invalid accepted move duration')
        x, v = self.state(sent_at)[:2]
        delta = target-x
        self.c = (x, v, (3*delta-2*v*duration)/duration**2,
                  (-2*delta+v*duration)/duration**3)
        self.target, self.started, self.duration = target, sent_at, duration


class PuckTracker:
    """Short rolling velocity fit. Invalid/ambiguous observations clear history."""
    def __init__(self, window=.04, max_gap=.12):
        self.samples = []
        self.window, self.max_gap = window, max_gap

    def update(self, timestamp, xy):
        if xy is None or not np.isfinite([timestamp]+list(xy)).all():
            self.samples = []
            return None
        if self.samples:
            dt = timestamp-self.samples[-1][0]
            if dt <= 0 or dt > self.max_gap or np.linalg.norm(np.asarray(xy)-self.samples[-1][1])/dt > 5:
                self.samples = []
                return None
        self.samples.append((timestamp, np.asarray(xy, dtype=float)))
        while len(self.samples) > 2 and timestamp-self.samples[0][0] > self.window:
            self.samples.pop(0)
        if len(self.samples) < 2:
            return None
        ts = np.array([s[0]-timestamp for s in self.samples])
        points = np.array([s[1] for s in self.samples])
        centered = ts-ts.mean()
        velocity = np.dot(centered, points-points.mean(axis=0))/np.dot(centered, centered)
        residual = points-(points.mean(axis=0)+centered[:, None]*velocity)
        if np.max(np.linalg.norm(residual, axis=1)) > .008:
            self.samples = [self.samples[-1]]
            return None
        return np.concatenate((points[-1], velocity))

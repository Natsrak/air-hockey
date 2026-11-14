"""NumPy-only sensor observation contract, usable on the Jetson (Python 3.6)."""
import numpy as np


def encode_observation(puck, mallet, limits=None, defense_y=0.):
    """puck: camera x,y and fitted vx,vy; mallet: telemetry x,y,planned vx,vy.

    SI units in the calibrated table frame. Only the 1D policy uses scaling.
    Callers must reject missing/stale sensor samples before invoking a policy.
    """
    out = np.asarray(tuple(puck) + tuple(mallet), dtype=np.float32)
    if out.shape != (8,) or not np.isfinite(out).all():
        raise ValueError('Expected eight finite sensor values')
    if limits is not None:
        mid = (limits['x_min'] + limits['x_max']) / 2
        half = (limits['x_max'] - limits['x_min']) / 2
        out[[0, 4]] = (out[[0, 4]] - mid) / half
        out[[1, 5]] = (out[[1, 5]] - defense_y) / 1.358
        out[[2, 3, 6, 7]] /= limits['max_speed']
    return out


class PositionHistory:
    """Ideal visible camera samples; causal two-frame velocity, no simulator qvel.

    Reset has no velocity history, so emits zero velocity. Repeated reads at
    the same timestamp are idempotent. This does not model occlusion or latency.
    """
    def __init__(self):
        self.previous = None
        self.value = None

    def observe(self, timestamp, position):
        position = np.asarray(position, dtype=float)
        if self.previous is None or timestamp < self.previous[0]:
            velocity = np.zeros(2)
        elif timestamp == self.previous[0]:
            return self.value.copy()
        else:
            velocity = (position-self.previous[1])/(timestamp-self.previous[0])
        self.previous = (timestamp, position.copy())
        self.value = np.concatenate((position, velocity))
        return self.value.copy()

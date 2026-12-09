"""NumPy-only sensor observation contract, usable on the Jetson (Python 3.6)."""
import numpy as np


def encode_observation(puck, mallet, limits=None, defense_y=0.):
    """puck: camera x,y and fitted vx,vy; mallet: telemetry x,y,planned vx,vy.

    SI units in the calibrated table frame. Only the 1D policy uses scaling.
    Callers must reject missing/stale sensor samples before invoking a policy.
    """
    out = np.asarray(tuple(puck) + tuple(mallet), dtype=np.float32)
    # Never feed NaN or missing sensor values to a policy.
    if out.shape != (8,) or not np.isfinite(out).all():
        raise ValueError('Expected eight finite sensor values')
    # Normalize positions and speeds for the 1D policy.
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
        """Start with no samples, so the first velocity is zero."""
        self.previous = None
        self.value = None

    def observe(self, timestamp, position):
        """Record a puck sample and return [x, y, vx, vy]."""
        position = np.asarray(position, dtype=float)
        # First or out-of-order sample: zero velocity; repeat: cached value.
        if self.previous is None or timestamp < self.previous[0]:
            velocity = np.zeros(2)
        elif timestamp == self.previous[0]:
            return self.value.copy()
        else:
            velocity = (position-self.previous[1])/(timestamp-self.previous[0])
        self.previous = (timestamp, position.copy())
        self.value = np.concatenate((position, velocity))
        return self.value.copy()


GOAL_FIELDS = ('goal_scored', 'goal_conceded',
               'goals_scored_total', 'goals_conceded_total')


def encode_goal_features(goal_scored, goal_conceded, goals_scored_total,
                         goals_conceded_total):
    """Robot-perspective events for the latest step and host-maintained scores.

    The caller supplies distinct detected goal events; no hardware protocol or
    simulator state is required. Scores are unscaled nonnegative integer counts.
    """
    values = np.asarray([goal_scored, goal_conceded,
                         goals_scored_total, goals_conceded_total], dtype=float)
    # At most one 0/1 event per step; totals are whole and cover the events.
    if (not np.isfinite(values).all() or not np.isin(values[:2], [0, 1]).all()
            or values[:2].sum() > 1 or (values[2:] < values[:2]).any()
            or (values[2:] != np.floor(values[2:])).any()
            or (values[2:] > np.finfo(np.float32).max).any()):
        raise ValueError('Invalid goal events or score counters')
    return values.astype(np.float32)


def encode_opponent_features(position, valid, age_s):
    """Camera-frame estimate in table SI coordinates; caller retains last position."""
    values = np.asarray([*position, valid, age_s], dtype=float)
    # Validity is 0/1 and age is within 0-1 s.
    if (values.shape != (4,) or not np.isfinite(values).all()
            or values[2] not in (0, 1) or not 0 <= values[3] <= 1):
        raise ValueError('Invalid opponent position, validity or age')
    return values.astype(np.float32)

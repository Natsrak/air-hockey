"""Shared SI position/arrival-velocity action contract."""
import numpy as np


def decode_action(action, bounds, max_speed):
    """Map a [-1, 1] policy action to a mallet target position and arrival velocity."""
    a = np.asarray(action, dtype=float)
    # Reject malformed policy output before it becomes a MOVE.
    if a.shape != (4,) or not np.isfinite(a).all():
        raise ValueError('Expected four finite actions [x,y,vx,vy]')
    a = np.clip(a, -1., 1.)
    b = np.asarray(bounds)
    p = b[:,0] + (a[:2]+1)*.5*(b[:,1]-b[:,0])
    v = a[2:]*max_speed
    peak = max(abs(v.sum()), abs(v[0]-v[1]))
    # Scale velocity so neither CoreXY motor exceeds max speed.
    if peak > max_speed:
        v *= max_speed/peak
    return np.concatenate((p,v))


def validate_arrival_time_range(value):
    """Check and return the [min, max] arrival time range in seconds."""
    bounds = np.asarray(value, dtype=float)
    # Range must be ordered, positive and at most 5 s.
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 < bounds[0] < bounds[1] <= 5.:
        raise ValueError('arrival_time_range_s must satisfy 0 < minimum < maximum <= 5')
    return bounds.tolist()


def decode_timed_action(action, bounds, max_speed, arrival_time_range_s):
    """Decode a five-value action: target, arrival velocity and arrival time."""
    a = np.asarray(action, dtype=float)
    # Reject malformed policy output before it becomes a MOVE.
    if a.shape != (5,) or not np.isfinite(a).all():
        raise ValueError('Expected five finite actions [x,y,vx,vy,t]')
    lo, hi = validate_arrival_time_range(arrival_time_range_s)
    duration = lo + (np.clip(a[4], -1., 1.)+1)*.5*(hi-lo)
    return np.concatenate((decode_action(a[:4], bounds, max_speed), [duration]))

"""Shared SI position/arrival-velocity action contract."""
import numpy as np


def decode_action(action, bounds, max_speed):
    a = np.asarray(action, dtype=float)
    if a.shape != (4,) or not np.isfinite(a).all():
        raise ValueError('Expected four finite actions [x,y,vx,vy]')
    a = np.clip(a, -1., 1.)
    b = np.asarray(bounds)
    p = b[:,0] + (a[:2]+1)*.5*(b[:,1]-b[:,0])
    v = a[2:]*max_speed
    peak = max(abs(v.sum()), abs(v[0]-v[1]))
    if peak > max_speed:
        v *= max_speed/peak
    return np.concatenate((p,v))

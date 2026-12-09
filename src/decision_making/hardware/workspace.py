# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Check and clamp a policy's trained workspace against the firmware's travel limits.

These helpers came from the November single-shot Jetson runner (run_policy.py),
which the live runtime in src/refactor replaced. They stay because the NumPy
policy contract is still validated with them. Python 3.6 compatible (Jetson).

AI attribution: moved out of run_policy.py unchanged by Claude Code (Dec 2026).
"""
import numpy as np


def verify_workspace(meta, workspace):
    """Raise unless the firmware workspace (mm) covers the policy's trained bounds (m)."""
    # 2D policies also need their trained Y range inside firmware travel
    if (meta.get('interface') == 'interception_2d_v3' or meta.get('action_size') in (4, 5)):
        if workspace['ymin'] > meta['y_min']*1000+.1 or workspace['ymax'] < meta['y_max']*1000-.1:
            raise ValueError('Firmware workspace does not contain trained XY bounds')
    # Every policy needs its full X range and defense line reachable
    if (workspace['xmin'] > meta['x_min']*1000+.1
            or workspace['xmax'] < meta['x_max']*1000-.1
            or not workspace['ymin'] <= meta['defense_y']*1000 <= workspace['ymax']):
        raise ValueError('Firmware workspace does not contain the trained defensive segment')


def runtime_limits(meta, workspace, clamp=False):
    """Keep model metadata intact; constrain only execution to the intersection."""
    # Without clamping, the firmware must already cover the trained workspace
    if not clamp:
        verify_workspace(meta, workspace)
        return dict(meta)
    # Clamping only makes sense for 2D policies
    if meta.get('interface') != 'interception_2d_v3' and meta.get('action_size') not in (4, 5):
        raise ValueError('Workspace clamping requires a 2D policy')
    result = dict(meta)
    # Intersect trained and firmware ranges per axis (mm to m)
    for axis in ('x', 'y'):
        lo, hi = float(workspace[axis+'min'])/1000, float(workspace[axis+'max'])/1000
        if not np.isfinite([lo, hi]).all() or lo >= hi:  # malformed firmware limits
            raise ValueError('Invalid firmware workspace')
        result[axis+'_min'] = max(meta[axis+'_min'], lo)
        result[axis+'_max'] = min(meta[axis+'_max'], hi)
        if result[axis+'_min'] >= result[axis+'_max']:  # empty intersection
            raise ValueError('Model and firmware workspaces do not overlap')
    center = ((meta['x_min']+meta['x_max'])/2, meta['defense_y'])
    # The policy's parking point (center of the defense line) must stay reachable
    if not (result['x_min'] <= center[0] <= result['x_max']
            and result['y_min'] <= center[1] <= result['y_max']):
        raise ValueError('Policy parking position outside execution workspace')
    return result


def constrain_target(target, limits):
    """Clip a target's XY into the execution limits, leaving any velocity/time intact."""
    value = np.asarray(target, dtype=float)
    # Accept 2-, 4- or 5-value finite targets only
    if value.shape not in ((2,), (4,), (5,)) or not np.isfinite(value).all():
        raise ValueError('Expected finite XY target')
    result = value.copy()
    result[:2] = np.clip(value[:2], [limits['x_min'], limits['y_min']], [limits['x_max'], limits['y_max']])
    return result.tolist()

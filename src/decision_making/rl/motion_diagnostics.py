# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Read-only command classification; acceptance remains the planner's decision."""
import numpy as np


def command_reason(motion, target, accepted):
    """Label why the planner accepted or rejected a mallet target."""
    # Accepted commands need no diagnosis.
    if accepted:
        return 'accepted'
    request = np.asarray(target, dtype=float)
    # Only position, position+velocity, or +arrival time are valid.
    if request.shape not in ((2,), (4,), (5,)) or not np.isfinite(request).all():
        return 'invalid_request'
    position = request[:2]
    # Target outside the mallet's reachable workspace.
    if np.any(position < motion.bounds[:, 0]) or np.any(position > motion.bounds[:, 1]):
        return 'target_outside_workspace'
    # With a goal velocity, check the braking stop point and duration.
    if len(request) >= 4:
        velocity = request[2:4]
        lim = motion.limits
        duration = max(abs(velocity.sum()) / lim.max_acceleration,
                       abs(velocity[0]-velocity[1]) / lim.max_acceleration,
                       abs(velocity[0]) / lim.max_acceleration_x,
                       abs(velocity[1]) / lim.max_acceleration_y)
        endpoint = position + velocity * duration / 2
        # Braking after arrival would leave the workspace.
        if np.any(endpoint < motion.bounds[:, 0]) or np.any(endpoint > motion.bounds[:, 1]):
            return 'brake_outside_workspace'
        # Arrival time under 1 ms is not plannable.
        if len(request) == 5 and request[4] < .001:
            return 'invalid_duration'
    # This labels failure of the actual planner search, not a mathematical
    # assertion that no continuous-duration solution exists.
    return 'planner_no_solution'

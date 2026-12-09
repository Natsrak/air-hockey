# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Shared training-only rejected-policy-command cost (simulated seconds)."""
import functools
import numpy as np


def validate_rate(rate):
    """Return the rejection penalty rate as a nonnegative float."""
    # Reject non-numeric, infinite or negative rates.
    if type(rate) not in (int, float) or not np.isfinite(rate) or rate < 0:
        raise ValueError('rejection_penalty_per_second must be finite and nonnegative')
    return float(rate)


def rejection_cost(rate, accepted, duration, *, policy_requested=True):
    """Return the negative reward for time spent on a rejected policy command."""
    return -rate * duration if policy_requested and not accepted else 0.


def account_step(step):
    """Wrap single-paddle steps; autonomous recovery commands are never charged.

    _command captures only the first request, before continuous recovery can
    issue centering. Time comes from physics, including shortened final steps.
    """
    @functools.wraps(step)
    def wrapped(self, action):
        """Run the step, then add the rejection cost and command diagnostics."""
        started = float(self.physics.data.time)
        self._policy_request = None
        self._capture_policy_request = self.mode != 'recover'
        try:
            observation, reward, terminated, truncated, info = step(self, action)
        finally:
            self._capture_policy_request = False
        request = self._policy_request
        accepted, reason = request if request is not None else (True, 'autonomous')
        duration = float(self.physics.data.time)-started
        cost = rejection_cost(self.rejection_penalty_per_second, accepted, duration,
                              policy_requested=request is not None)
        # Accumulate rejected time for envs that report it.
        if 'rejected_seconds' in info and not accepted:
            self.rejected_seconds += duration
            info['rejected_seconds'] = self.rejected_seconds
        self.task_reward_total += reward
        self.rejection_penalty_total += cost
        info.update(self._movement_info())
        info.update(task_reward=reward, rejection_penalty=cost,
                    policy_command_accepted=accepted if request is not None else None,
                    command_reason=reason)
        return observation, reward + cost, terminated, truncated, info
    return wrapped

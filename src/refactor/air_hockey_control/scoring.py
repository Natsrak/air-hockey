"""Attribute timestamped Jetson scoreboard events to a single physical feed."""
from importlib import import_module
import math
from typing import NamedTuple


class ScoreEvent(NamedTuple):
    monotonic_s: float
    kind: str  # connected, disconnected, reset, robot_goal, opponent_goal


def open_source(spec):
    """Create a score source from a 'module:factory' spec and check its interface."""
    module, separator, factory = spec.partition(':')
    if not separator or not module or not factory:
        raise ValueError('Score source must be module:factory')
    source = getattr(import_module(module), factory)()
    # The source must offer poll() and close()
    if not callable(getattr(source, 'poll', None)) or not callable(getattr(source, 'close', None)):
        raise ValueError('Score source must provide poll() and close()')
    return source


class ScoreTrials:
    def __init__(self, source, emit, follow_s=2.5):
        """Track trials against a score source; follow_s waits for late goals."""
        self.source = source
        self.emit = emit
        self.follow_s = follow_s
        self.connected = False
        self.active = None
        self.last_stamp = -math.inf

    def tick(self, now):
        """Apply new score events and finish the trial once its follow window ends."""
        # Drop the source on any error and invalidate the open trial
        if self.source is not None:
            try:
                for event in self.source.poll():  # events since the last tick
                    self._event(event, now)
            except Exception as error:
                self.connected = False
                if self.active:  # its score can no longer be trusted
                    self.active['valid'] = False
                self.emit(event='score_source_error', reason=str(error))
                source, self.source = self.source, None
                try:
                    source.close()
                except Exception as error:
                    self.emit(event='score_source_error', reason=str(error))
        # Close a released trial after its follow window
        if self.active and self.active['end'] is not None and now >= self.active['end']:
            self.finish()

    def _event(self, event, now):
        """Update connection state or record a goal against the active trial."""
        stamp, kind = event.monotonic_s, event.kind
        # Timestamps must be finite, ordered and not in the future
        if not math.isfinite(stamp) or not self.last_stamp <= stamp <= now:
            raise ValueError('Score events must use ordered host-monotonic timestamps')
        self.last_stamp = stamp
        # Link events change connection state; goals count toward the trial
        if kind in ('connected', 'disconnected', 'reset'):
            previously_connected = self.connected
            if kind != 'reset':  # a reset leaves the link state as is
                self.connected = kind == 'connected'
            # Any link change or reset mid-trial makes its score unreliable
            if self.active and (kind != 'connected' or not previously_connected):
                self.active['valid'] = False
        elif kind in ('robot_goal', 'opponent_goal'):
            trial = self.active
            # Count only goals seen while connected inside the trial window
            if (trial and self.connected and stamp >= trial['start']
                    and (trial['end'] is None or stamp <= trial['end'])):
                trial['goals'].append(kind)
        else:
            raise ValueError(f'Unknown scoreboard event {kind!r}')

    def start(self, stamp):
        """Open a new trial at stamp, discarding any unfinished one."""
        if self.active:  # an unfinished trial is unmeasured
            self.finish(valid=False)
        self.active = dict(start=stamp, end=None, valid=self.connected, goals=[])

    def release(self, now, valid=True):
        """End the trial now, or after the follow window if a goal may still come."""
        if self.active:  # nothing to release without a trial
            self.active['valid'] &= valid
            self.active['end'] = now + self.follow_s if valid and self.source is not None else now

    def finish(self, valid=True):
        """Close the trial and emit its outcome; more than one goal is unmeasured."""
        if self.active:  # nothing to report without a trial
            trial, self.active = self.active, None
            measured = valid and trial['valid'] and len(trial['goals']) <= 1
            outcome = (('goal_scored' if trial['goals'][0] == 'robot_goal' else 'goal_conceded')
                       if measured and trial['goals'] else 'no_goal' if measured else 'unmeasured')
            self.emit(event='trial_score', outcome=outcome, measured=measured)

    def close(self):
        """Abandon the open trial and close the score source."""
        try:
            self.finish(valid=False)
        finally:
            if self.source is not None:  # may already be dropped after an error
                self.source.close()

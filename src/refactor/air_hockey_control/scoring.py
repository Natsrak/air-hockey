"""Attribute timestamped Jetson scoreboard events to a single physical feed."""
from importlib import import_module
import math
from typing import NamedTuple


class ScoreEvent(NamedTuple):
    monotonic_s: float
    kind: str  # connected, disconnected, reset, robot_goal, opponent_goal


def open_source(spec):
    module, separator, factory = spec.partition(':')
    if not separator or not module or not factory:
        raise ValueError('Score source must be module:factory')
    source = getattr(import_module(module), factory)()
    if not callable(getattr(source, 'poll', None)) or not callable(getattr(source, 'close', None)):
        raise ValueError('Score source must provide poll() and close()')
    return source


class ScoreTrials:
    def __init__(self, source, emit, follow_s=2.5):
        self.source = source
        self.emit = emit
        self.follow_s = follow_s
        self.connected = False
        self.active = None
        self.last_stamp = -math.inf

    def tick(self, now):
        if self.source is not None:
            try:
                for event in self.source.poll():
                    self._event(event, now)
            except Exception as error:
                self.connected = False
                if self.active:
                    self.active['valid'] = False
                self.emit(event='score_source_error', reason=str(error))
                source, self.source = self.source, None
                try:
                    source.close()
                except Exception as error:
                    self.emit(event='score_source_error', reason=str(error))
        if self.active and self.active['end'] is not None and now >= self.active['end']:
            self.finish()

    def _event(self, event, now):
        stamp, kind = event.monotonic_s, event.kind
        if not math.isfinite(stamp) or not self.last_stamp <= stamp <= now:
            raise ValueError('Score events must use ordered host-monotonic timestamps')
        self.last_stamp = stamp
        if kind in ('connected', 'disconnected', 'reset'):
            previously_connected = self.connected
            if kind != 'reset':
                self.connected = kind == 'connected'
            if self.active and (kind != 'connected' or not previously_connected):
                self.active['valid'] = False
        elif kind in ('robot_goal', 'opponent_goal'):
            trial = self.active
            if (trial and self.connected and stamp >= trial['start']
                    and (trial['end'] is None or stamp <= trial['end'])):
                trial['goals'].append(kind)
        else:
            raise ValueError(f'Unknown scoreboard event {kind!r}')

    def start(self, stamp):
        if self.active:
            self.finish(valid=False)
        self.active = dict(start=stamp, end=None, valid=self.connected, goals=[])

    def release(self, now, valid=True):
        if self.active:
            self.active['valid'] &= valid
            self.active['end'] = now + self.follow_s if valid and self.source is not None else now

    def finish(self, valid=True):
        if self.active:
            trial, self.active = self.active, None
            measured = valid and trial['valid'] and len(trial['goals']) <= 1
            outcome = (('goal_scored' if trial['goals'][0] == 'robot_goal' else 'goal_conceded')
                       if measured and trial['goals'] else 'no_goal' if measured else 'unmeasured')
            self.emit(event='trial_score', outcome=outcome, measured=measured)

    def close(self):
        try:
            self.finish(valid=False)
        finally:
            if self.source is not None:
                self.source.close()

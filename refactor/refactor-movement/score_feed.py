"""Scoreboard wire messages and the Jetson's append-only score journal."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


class ScoreFeed:
    """Keep the latest sequence from this Pico connection, including on resync."""
    def __init__(self):
        self.sequence = None

    def receive(self, message, snapshot=False):
        if not isinstance(message, dict) or message.get('version') != 1:
            return None
        sequence, stamp = message.get('seq'), message.get('t_ms')
        if not all(type(value) is int and 0 <= value < 2**32 for value in (sequence, stamp)):
            return None
        if not snapshot and self.sequence is not None:
            advance = (sequence - self.sequence) % 2**32
            if advance == 0 or advance >= 2**31:
                return None
        kind, state = message.get('kind'), message.get('state')
        if kind not in ('snapshot', 'goal', 'win', 'reset', 'power_unknown', 'power_off',
                        'awaiting_reset', 'button_fault') or state not in (
                            'uncalibrated', 'boot', 'power_pulse', 'reset_pulse',
                            'playing', 'won', 'offline', 'fault'):
            return None
        robot, opponent, side = message.get('robot'), message.get('opponent'), message.get('side')
        known = all(type(value) is int and 0 <= value <= 9 for value in (robot, opponent))
        if not known and (robot is not None or opponent is not None or kind in ('goal', 'win', 'reset')):
            return None
        if kind in ('goal', 'win') and side not in ('robot', 'opponent'):
            return None
        fields = dict(event='scoreboard', kind=kind, state=state, robot=robot, opponent=opponent,
                      seq=sequence, pico_ms=stamp)
        if kind in ('goal', 'win'):
            fields['side'] = side
        self.sequence = sequence
        return fields


class ScoreJournal:
    def __init__(self, path=None):
        self.path = path if path is not None else Path.home() / '.local/state/ece459/scoreboard.jsonl'
        self.failed = False

    def append(self, fields):
        entry = dict(event='scoreboard', received_utc=datetime.now(timezone.utc).isoformat(), **fields)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open('a', encoding='utf-8') as output:
                output.write(json.dumps(entry, allow_nan=False) + '\n')
        except OSError as error:
            if not self.failed:
                print(f'Scoreboard log unavailable: {error}', file=sys.stderr, flush=True)
            self.failed = True
        else:
            self.failed = False

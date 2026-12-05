"""Scoreboard wire messages and the Jetson's append-only score journal."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


def valid_totals(robot, opponent):
    return (all(type(value) is int and 0 <= value <= 9 for value in (robot, opponent))
            and (robot, opponent) != (9, 9))


def winning_side(score):
    if score and score['state'] == 'won':
        if score['robot'] == 9:
            return 'robot'
        if score['opponent'] == 9:
            return 'opponent'
    return None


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
                        'awaiting_reset', 'awaiting_restore', 'restored', 'button_fault') or state not in (
                            'uncalibrated', 'boot', 'power_pulse', 'reset_pulse',
                            'awaiting_restore', 'awaiting_reset', 'playing', 'won', 'offline', 'fault'):
            return None
        robot, opponent, side = message.get('robot'), message.get('opponent'), message.get('side')
        known = valid_totals(robot, opponent)
        if not known and (robot is not None or opponent is not None
                          or kind in ('goal', 'win', 'reset', 'restored') or state in ('playing', 'won')):
            return None
        if kind in ('goal', 'win') and side not in ('robot', 'opponent'):
            return None
        fields = dict(event='scoreboard', kind=kind, state=state, robot=robot, opponent=opponent,
                      seq=sequence, pico_ms=stamp)
        if kind in ('goal', 'win'):
            fields['side'] = side
        if message.get('power') in ('on', 'off', 'unknown'):
            fields['power'] = message['power']
        self.sequence = sequence
        return fields


class ScoreJournal:
    def __init__(self, path=None):
        self.path = path if path is not None else Path.home() / '.local/state/ece459/scoreboard.jsonl'
        self.failed = False

    def latest_totals(self):
        totals = None
        try:
            with self.path.open(encoding='utf-8') as source:
                for line in source:
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(entry, dict) or entry.get('event') != 'scoreboard':
                        continue
                    if (entry.get('kind') in ('power_off', 'awaiting_reset', 'reset_requested')
                            or entry.get('state') == 'awaiting_reset' or entry.get('power') == 'off'):
                        totals = None
                    elif entry.get('state') != 'reset_pulse':
                        pair = entry.get('robot'), entry.get('opponent')
                        if valid_totals(*pair):
                            totals = pair
        except OSError as error:
            if not isinstance(error, FileNotFoundError):
                print(f'Scoreboard log unavailable: {error}', file=sys.stderr, flush=True)
        return totals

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
            return False
        else:
            self.failed = False
            return True

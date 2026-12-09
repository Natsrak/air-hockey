"""Scoreboard wire messages and the Jetson's append-only score journal."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


def valid_totals(robot, opponent):
    """Return True for a reachable 0-9 score pair (never 9-9)."""
    return (all(type(value) is int and 0 <= value <= 9 for value in (robot, opponent))
            and (robot, opponent) != (9, 9))


def winning_side(score):
    """Return 'robot' or 'opponent' for a won game, else None."""
    if score and score['state'] == 'won':  # only a finished game has a winner
        if score['robot'] == 9:  # first to 9 wins
            return 'robot'
        if score['opponent'] == 9:
            return 'opponent'
    return None


class ScoreFeed:
    """Keep the latest sequence from this Pico connection, including on resync."""
    def __init__(self):
        """Start with no sequence seen."""
        self.sequence = None

    def receive(self, message, snapshot=False):
        """Validate a scoreboard message and return journal fields, or None to drop it."""
        if not isinstance(message, dict) or message.get('version') != 1:  # unknown protocol version
            return None
        sequence, stamp = message.get('seq'), message.get('t_ms')
        if not all(type(value) is int and 0 <= value < 2**32 for value in (sequence, stamp)):  # bad uint32
            return None
        # Events must advance the wrapping sequence; snapshots resync it
        if not snapshot and self.sequence is not None:
            advance = (sequence - self.sequence) % 2**32
            if advance == 0 or advance >= 2**31:  # duplicate or older event
                return None
        kind, state = message.get('kind'), message.get('state')
        # Reject unknown event kinds or scoreboard states
        if kind not in ('snapshot', 'goal', 'win', 'reset', 'power_unknown', 'power_off',
                        'awaiting_reset', 'awaiting_restore', 'restored', 'button_fault') or state not in (
                            'uncalibrated', 'boot', 'power_pulse', 'reset_pulse',
                            'awaiting_restore', 'awaiting_reset', 'playing', 'won', 'offline', 'fault'):
            return None
        robot, opponent, side = message.get('robot'), message.get('opponent'), message.get('side')
        known = valid_totals(robot, opponent)
        # Unknown totals are only allowed as nulls outside play
        if not known and (robot is not None or opponent is not None
                          or kind in ('goal', 'win', 'reset', 'restored') or state in ('playing', 'won')):
            return None
        if kind in ('goal', 'win') and side not in ('robot', 'opponent'):  # scoring needs a side
            return None
        fields = dict(event='scoreboard', kind=kind, state=state, robot=robot, opponent=opponent,
                      seq=sequence, pico_ms=stamp)
        if kind in ('goal', 'win'):  # record who scored
            fields['side'] = side
        if message.get('power') in ('on', 'off', 'unknown'):  # optional power reading
            fields['power'] = message['power']
        self.sequence = sequence
        return fields


class ScoreJournal:
    """Append-only JSONL log of scoreboard events on the Jetson."""
    def __init__(self, path=None):
        """Use the given path or ~/.local/state/ece459/scoreboard.jsonl."""
        self.path = path if path is not None else Path.home() / '.local/state/ece459/scoreboard.jsonl'
        self.failed = False

    def latest_totals(self):
        """Return the last known (robot, opponent) score, or None if reset or unknown."""
        totals = None
        try:
            with self.path.open(encoding='utf-8') as source:
                for line in source:  # replay the journal in order
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(entry, dict) or entry.get('event') != 'scoreboard':  # not a score entry
                        continue
                    # Power-off or reset clears the score; other entries update it
                    if (entry.get('kind') in ('power_off', 'awaiting_reset', 'reset_requested')
                            or entry.get('state') == 'awaiting_reset' or entry.get('power') == 'off'):
                        totals = None
                    elif entry.get('state') != 'reset_pulse':
                        pair = entry.get('robot'), entry.get('opponent')
                        if valid_totals(*pair):  # skip entries without a known score
                            totals = pair
        except OSError as error:
            if not isinstance(error, FileNotFoundError):  # a missing journal is normal
                print(f'Scoreboard log unavailable: {error}', file=sys.stderr, flush=True)
        return totals

    def append(self, fields):
        """Append one timestamped entry; return False if the write failed."""
        entry = dict(event='scoreboard', received_utc=datetime.now(timezone.utc).isoformat(), **fields)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open('a', encoding='utf-8') as output:
                output.write(json.dumps(entry, allow_nan=False) + '\n')
        except OSError as error:
            if not self.failed:  # warn once per failure streak
                print(f'Scoreboard log unavailable: {error}', file=sys.stderr, flush=True)
            self.failed = True
            return False
        else:
            self.failed = False
            return True

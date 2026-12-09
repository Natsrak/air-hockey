# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Compare model decisions, dispatched MOVE packets, and committed Pico plans."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import struct
import sys


CSV_FIELDS = """
decision_id shot_id connection_generation move_id outcome reason completion trace_error raw_action move_packet
model_x_mm model_y_mm model_vx_mm_s model_vy_mm_s model_duration_ms
wire_x_mm wire_y_mm wire_vx_mm_s wire_vy_mm_s wire_duration_ms
scheduled_x_mm scheduled_y_mm scheduled_vx_mm_s scheduled_vy_mm_s stop_x_mm stop_y_mm
queue_delay_ms pico_handoff_ms pico_receipt_to_arrival_ms braking_ms
model_target_error_mm wire_target_error_mm model_velocity_error_mm_s model_duration_error_ms
""".split()

LIMIT_TRIP_FIELDS = """
monotonic_s video_segment connection_generation switch switch_mask move_id decision_id
mallet_x_mm mallet_y_mm mallet_age_ms target_x_mm target_y_mm planned_peak_y_mm
""".split()


def trip_switch(event, names):
    """Name the limit switch(es) behind a trip, from the GPIO bitmask if present."""
    mask = event.get('switch_mask')
    if type(mask) is int and mask > 0:  # one bit per GPIO pin
        return ', '.join(names.get(pin, f'GPIO {pin}') for pin in range(mask.bit_length()) if mask & (1 << pin))
    return event.get('switch') or 'unknown switch'


def limit_switch_names(events):
    """Map GPIO pin to switch name from the logged firmware config."""
    return {switch['gpio']: switch['name']
            for event in events if event.get('event') == 'firmware_config'
            for switch in (event.get('switches') or {}).get('switches', ())}


class Record:
    """Field equality and repr for plain records. The Jetson runs Python 3.6, which predates dataclasses."""

    def __eq__(self, other):
        """Compare records of the same type field by field."""
        return type(self) is type(other) and vars(self) == vars(other)

    def __repr__(self):
        """Show the class name and every field."""
        fields = ', '.join('{}={!r}'.format(key, value) for key, value in vars(self).items())
        return '{}({})'.format(type(self).__name__, fields)


class Plan(Record):
    def __init__(self, rx_us, start_us, pieces):
        """Store the Pico receive/start times (us) and the cubic pieces."""
        self.rx_us = rx_us
        self.start_us = start_us
        self.pieces = pieces

    @classmethod
    def decode(cls, trace):
        """Parse and validate the Pico's committed trajectory from an ACCEPTED reply."""
        # Validate version, timestamps and piece count
        if not isinstance(trace, dict) or trace.get('version') != 1:
            raise ValueError('missing or unsupported trajectory version')
        rx, start = trace.get('rx_us'), trace.get('start_us')
        if type(rx) is not int or type(start) is not int or not 0 <= rx <= start:
            raise ValueError('invalid Pico receive or handoff timestamp')
        encoded = trace.get('pieces')
        if not isinstance(encoded, list) or len(encoded) not in (2, 3):
            raise ValueError('expected an approach, optional brake, and hold')
        pieces = []
        # Each piece is 10 big-endian floats: t0, t1, then a, b, c, d for x and y
        for item in encoded:
            if not isinstance(item, str) or len(item) != 80:
                raise ValueError('expected 80 hex digits per piece')
            data = bytes.fromhex(item)
            if len(data) != 40:  # guard against odd hex parsing
                raise ValueError('expected 80 hex digits per piece')
            piece = struct.unpack('>10f', data)
            if not all(map(math.isfinite, piece)) or piece[0] >= piece[1]:  # finite with t0 < t1
                raise ValueError('invalid trajectory piece')
            if piece[0] != (pieces[-1][1] if pieces else 0):  # pieces must chain end to start
                raise ValueError('discontinuous piece times')
            pieces.append(piece)
        if any(pieces[-1][4:]):  # final hold must be constant position
            raise ValueError('invalid hold coefficients')
        return cls(rx, start, pieces)

    @property
    def handoff_s(self):
        """Delay from Pico receipt to trajectory start, in seconds."""
        return (self.start_us - self.rx_us) / 1e6

    @property
    def arrival_s(self):
        """Arrival time after start: end of the approach piece."""
        return self.pieces[0][1]

    @property
    def stop_s(self):
        """Time after start when the mallet comes to rest (start of the hold)."""
        return self.pieces[-1][0]

    def evaluate(self, elapsed_s):
        """Return position in mm and velocity in mm/s at time since handoff."""
        piece = next((p for p in self.pieces[:-1] if elapsed_s < p[1]), self.pieces[-1])
        t0, _, ax, ay, bx, by, cx, cy, dx, dy = piece
        t = max(0., elapsed_s - t0)
        position = (ax + t*(bx + t*(cx + t*dx)), ay + t*(by + t*(cy + t*dy)))
        velocity = (bx + t*(2*cx + 3*t*dx), by + t*(2*cy + 3*t*dy))
        return position, velocity

    def peak_y_mm(self):
        """Return the largest Y the plan reaches, checking each piece's endpoints and extrema."""
        peak = self.pieces[-1][3]
        # Candidate times per piece: endpoints plus where dy/dt = 0
        for start, end, _, y, _, vy, _, cy, _, dy in self.pieces[:-1]:
            duration = end - start
            times = [0., duration]
            # Cubic: roots of the quadratic velocity (numerically stable form)
            if dy:
                discriminant = cy**2 - 3*dy*vy
                if discriminant >= 0:  # real roots only
                    root = math.sqrt(discriminant)
                    numerator = -cy - math.copysign(root, cy)
                    times.append(numerator / (3*dy))
                    if numerator:  # second root via Vieta's formula
                        times.append(vy / numerator)
            elif cy:  # quadratic: single vertex
                times.append(-vy / (2*cy))
            peak = max(peak, *(y + t*(vy + t*(cy + t*dy)) for t in times if 0 <= t <= duration))
        return peak


class Comparison(Record):
    def __init__(self, decision, dispatch=None, skip_reason=None, reply=None, completion='unknown',
                 plan=None, trace_error=None):
        """Hold one decision with its dispatch, Pico reply and decoded plan."""
        self.decision = decision
        self.dispatch = dispatch
        self.skip_reason = skip_reason
        self.reply = reply
        self.completion = completion
        self.plan = plan
        self.trace_error = trace_error

    @property
    def outcome(self):
        """Classify how far the decision got: reply, dispatch, or skip."""
        if self.reply is not None:  # Pico answered
            return 'accepted' if self.reply['status'] == 'ACCEPTED' else 'rejected'
        if self.dispatch is not None:  # sent (or tried) but no reply
            return 'dispatch_failed' if self.dispatch['event'] == 'trajectory_dispatch_failed' else 'no_reply'
        return 'skipped' if self.skip_reason else 'no_dispatch_record'

    def row(self):
        """Build the CSV row comparing model, wire and scheduled targets (mm, ms)."""
        decision = self.decision
        packet = self.dispatch['packet'] if self.dispatch else {}
        model_xy = scaled_pair(decision['model_xy_m'], 1000)
        model_velocity = scaled_pair(decision['model_velocity_m_s'], 1000)
        model_duration = decision['model_duration_s']
        wire_xy = (packet.get('x_mm'), packet.get('y_mm'))
        wire_velocity = (None, None)
        if packet:  # speed/heading on the wire back to vx, vy in mm/s
            speed, angle = packet['v_mm_ms'] * 1000, packet.get('angle_rad', 0.)
            wire_velocity = (speed * math.cos(angle), speed * math.sin(angle))
        scheduled_xy, scheduled_velocity, stop_xy = (None, None), (None, None), (None, None)
        arrival_ms = handoff_ms = brake_ms = None
        if self.plan:  # sample the Pico's plan at arrival and at the stop
            scheduled_xy, scheduled_velocity = self.plan.evaluate(self.plan.arrival_s)
            stop_xy, _ = self.plan.evaluate(self.plan.stop_s)
            handoff_ms = self.plan.handoff_s * 1000
            arrival_ms = (self.plan.handoff_s + self.plan.arrival_s) * 1000
            brake_ms = (self.plan.stop_s - self.plan.arrival_s) * 1000
        return dict(
            decision_id=decision['decision_id'], shot_id=decision.get('shot_id'),
            connection_generation=self.dispatch['connection_generation'] if self.dispatch else None,
            move_id=self.dispatch['move_id'] if self.dispatch else None,
            outcome=self.outcome, reason=self.reply.get('reason') if self.reply else self.skip_reason,
            completion=self.completion if self.outcome == 'accepted' else None,
            trace_error=self.trace_error,
            raw_action=json.dumps(decision['action']),
            move_packet=json.dumps(packet, separators=(',', ':')) if packet else None,
            model_x_mm=model_xy[0], model_y_mm=model_xy[1],
            model_vx_mm_s=model_velocity[0], model_vy_mm_s=model_velocity[1],
            model_duration_ms=model_duration * 1000 if model_duration is not None else None,
            wire_x_mm=wire_xy[0], wire_y_mm=wire_xy[1],
            wire_vx_mm_s=wire_velocity[0], wire_vy_mm_s=wire_velocity[1],
            wire_duration_ms=packet.get('t_ms'),
            scheduled_x_mm=scheduled_xy[0], scheduled_y_mm=scheduled_xy[1],
            scheduled_vx_mm_s=scheduled_velocity[0], scheduled_vy_mm_s=scheduled_velocity[1],
            stop_x_mm=stop_xy[0], stop_y_mm=stop_xy[1],
            queue_delay_ms=(self.dispatch['monotonic_s'] - decision['queue_requested_monotonic_s']) * 1000
            if self.dispatch else None,
            pico_handoff_ms=handoff_ms, pico_receipt_to_arrival_ms=arrival_ms, braking_ms=brake_ms,
            model_target_error_mm=distance(model_xy, scheduled_xy),
            wire_target_error_mm=distance(wire_xy, scheduled_xy),
            model_velocity_error_mm_s=distance(model_velocity, scheduled_velocity),
            model_duration_error_ms=arrival_ms - model_duration * 1000
            if arrival_ms is not None and model_duration is not None else None,
        )


def scaled_pair(pair, scale):
    """Scale an (x, y) pair, e.g. m to mm; None becomes (None, None)."""
    return tuple(value * scale for value in pair) if pair is not None else (None, None)


def distance(a, b):
    """Euclidean distance between two points, or None if either is unknown."""
    if None not in (*a, *b):  # both points fully known
        return math.hypot(a[0]-b[0], a[1]-b[1])
    return None


def read_events(path):
    """Yield event objects from a JSONL capture, tolerating a truncated last line."""
    with path.open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                if not line.endswith('\n'):  # capture cut off mid-write
                    print(f'Ignoring incomplete final line {number}', file=sys.stderr)
                    break
                raise ValueError(f'Invalid JSON on line {number}: {error.msg}') from error
            if not isinstance(event, dict):  # every line must be an object
                raise ValueError(f'Expected an event object on line {number}')
            yield event


def compare(path, events=None):
    """Join decisions, MOVE dispatches and Pico replies into one Comparison per decision."""
    decisions, moves, replies = {}, {}, []
    version = None
    # First pass: index decisions and dispatches; collect replies for later
    for event in read_events(path) if events is None else events:
        name = event.get('event')
        if name == 'trajectory_trace_started':  # capture header carries the trace version
            version = event.get('version')
            continue
        decision_id = event.get('decision_id')
        if decision_id is None:  # unrelated event
            continue
        # Route by event type
        if name == 'decision':
            if decision_id in decisions:
                raise ValueError(f'Duplicate decision {decision_id}')
            decisions[decision_id] = Comparison(event, skip_reason=event.get('timing_skipped'))
        elif name == 'trajectory_skip':
            decisions[decision_id].skip_reason = event['reason']
        elif name in ('trajectory_dispatch', 'trajectory_dispatch_failed'):
            key = (event['connection_generation'], event['move_id'])
            comparison = decisions[decision_id]
            if key in moves or comparison.dispatch is not None:  # one dispatch per decision and MOVE
                raise ValueError(f'Duplicate dispatch for decision {decision_id} or MOVE {key}')
            moves[key] = comparison
            comparison.dispatch = event
        elif name == 'trajectory_reply':
            replies.append(event)

    if version != 1:  # only trace format 1 is understood
        raise ValueError('Expected a version 1 --trace-trajectories capture')
    # Second pass: attach each reply to its MOVE
    for event in replies:
        key = (event['connection_generation'], event['move_id'])
        comparison = moves.get(key)
        reply = event['reply']
        # Reply must match a dispatched MOVE and its decision
        if (comparison is None or comparison.decision['decision_id'] != event['decision_id']
                or reply.get('id') != event['move_id']):
            raise ValueError(f'Unmatched reply for MOVE {key}')
        status = reply['status']
        # Completion reply: only once, and only after acceptance
        if status in ('DONE', 'PREEMPTED'):
            if comparison.outcome != 'accepted' or comparison.completion != 'unknown':
                raise ValueError(f'Unexpected {status} for MOVE {key}')
            comparison.completion = status.lower()
            continue
        if comparison.reply is not None or status not in ('ACCEPTED', 'ERROR'):  # one ACCEPTED/ERROR per MOVE
            raise ValueError(f'Unexpected {status} for MOVE {key}')
        comparison.reply = reply
        # Accepted: decode the committed plan, recording why if it can't be
        if status == 'ACCEPTED':
            if 'trajectory' not in reply:
                comparison.trace_error = 'missing trajectory payload'
            else:
                try:
                    comparison.plan = Plan.decode(reply['trajectory'])
                except ValueError as error:
                    comparison.trace_error = str(error)
    return list(decisions.values())


def write_limit_trips(output_dir, events, comparisons):
    """Write limit_trips.csv, linking each limit-switch trip to the MOVE that caused it."""
    trips = [event for event in events if event.get('event') == 'trajectory_limit_trip']
    if not trips:  # no file when nothing tripped
        return
    names = limit_switch_names(events)
    moves = {(item.dispatch['connection_generation'], item.dispatch['move_id']): item
             for item in comparisons if item.dispatch}
    with (output_dir / 'limit_trips.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=LIMIT_TRIP_FIELDS)
        writer.writeheader()
        # One row per trip, with the MOVE's target and planned peak Y if known
        for trip in trips:
            row = {key: trip.get(key) for key in LIMIT_TRIP_FIELDS}
            row['switch'] = trip_switch(trip, names)
            item = moves.get((trip.get('connection_generation'), trip.get('move_id')))
            if item is not None:  # trip happened during a logged MOVE
                packet = item.dispatch['packet']
                row.update(decision_id=item.decision['decision_id'],
                           target_x_mm=packet.get('x_mm'), target_y_mm=packet.get('y_mm'),
                           planned_peak_y_mm=item.plan.peak_y_mm() if item.plan else None)
            writer.writerow(row)


def plot(comparison, path):
    """Plot one decision's scheduled path and targets in XY and against time."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    row, plan = comparison.row(), comparison.plan
    figure = Figure(figsize=(12, 6), layout='constrained')
    FigureCanvasAgg(figure)
    figure.suptitle(f"Decision {row['decision_id']} · MOVE {row['move_id']} · {comparison.completion}")
    grid = figure.add_gridspec(2, 2)
    xy = figure.add_subplot(grid[:, 0])
    x_axis = figure.add_subplot(grid[0, 1])
    y_axis = figure.add_subplot(grid[1, 1], sharex=x_axis)
    markers = (
        ('model', 'Model target', 'x', 'tab:orange', row['model_duration_ms']),
        ('wire', 'Sent target', '+', 'tab:green', row['wire_duration_ms'] or None),
        ('scheduled', 'Scheduled arrival', 'o', 'tab:blue', row['pico_receipt_to_arrival_ms']),
        ('stop', 'Braking stop', 's', 'tab:purple', (plan.handoff_s + plan.stop_s) * 1000),
    )
    # Draw the approach and braking phases, sampled at 201 points each
    for start, end, label, style in (
        (0., plan.arrival_s, 'Scheduled approach', '-'),
        (plan.arrival_s, plan.stop_s, 'Scheduled braking', '--'),
    ):
        if end <= start:  # no braking phase
            continue
        times = [start + index * (end-start)/200 for index in range(201)]
        x, y = zip(*(plan.evaluate(t)[0] for t in times))
        elapsed_ms = [(plan.handoff_s + t) * 1000 for t in times]
        xy.plot(x, y, color='tab:blue', linestyle=style, label=label)
        x_axis.plot(elapsed_ms, x, color='tab:blue', linestyle=style)
        y_axis.plot(elapsed_ms, y, color='tab:blue', linestyle=style)
    # Mark model, sent, scheduled and stop points on every panel
    for prefix, label, marker, color, time_ms in markers:
        x, y = row[f'{prefix}_x_mm'], row[f'{prefix}_y_mm']
        size = {'x': 10, '+': 12, 'o': 8, 's': 14}[marker]
        xy.plot(x, y, marker=marker, color=color, label=label, fillstyle='none',
                linestyle='none', markersize=size)
        for axis, position in ((x_axis, x), (y_axis, y)):
            if time_ms is None:  # untimed target: horizontal reference line
                axis.axhline(position, color=color, linestyle=':', alpha=.65)
            else:
                axis.plot(time_ms, position, marker=marker, color=color, fillstyle='none', markersize=size)
    xy.set(xlabel='X (mm)', ylabel='Y (mm)', aspect='equal')
    xy.legend(loc='best')
    x_axis.set(ylabel='X (mm)', xlim=(0, None))
    y_axis.set(xlabel='Time since Pico received MOVE (ms)', ylabel='Y (mm)')
    for axis in (xy, x_axis, y_axis):  # light grid on all panels
        axis.grid(alpha=.25)
    figure.savefig(path, dpi=150)


def main(argv=None):
    """Compare a capture, write decisions.csv, limit trips, plots and an optional video."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--plot-decision', type=int, action='append', metavar='ID')
    parser.add_argument('--video-capture', type=Path, metavar='DIR',
                        help='Export overlays.mp4 using the matching Jetson video capture')
    parser.add_argument('--video-speed', type=float, metavar='RATE',
                        help='Playback rate from 0 to 1, e.g. 0.25 for quarter speed (default 1)')
    args = parser.parse_args(argv)
    # --video-speed needs a video and a rate in (0, 1]
    if args.video_speed is not None and (not args.video_capture or not 0 < args.video_speed <= 1):
        parser.error('--video-speed requires --video-capture and a playback rate above 0 and at most 1')
    try:
        events = list(read_events(args.capture))
        comparisons = compare(args.capture, events)
        by_id = {item.decision['decision_id']: item for item in comparisons}
        # Plot the requested decisions, or else the first with a plan
        if args.plot_decision:
            selected = []
            for decision_id in dict.fromkeys(args.plot_decision):  # dedupe, keep order
                if decision_id not in by_id or by_id[decision_id].plan is None:  # needs a decoded plan
                    raise ValueError(f'Decision {decision_id} has no plottable scheduled trajectory')
                selected.append(by_id[decision_id])
        else:
            first = next((item for item in comparisons if item.plan is not None), None)
            selected = [first] if first else []

        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / 'decisions.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(item.row() for item in comparisons)
        write_limit_trips(args.output_dir, events, comparisons)
        for item in selected:  # one PNG per selected decision
            plot(item, args.output_dir / f"decision-{item.decision['decision_id']}.png")
        # Optional overlay video; import works as package or script
        if args.video_capture:
            if __package__:
                from .trajectory_video_overlay import render
            else:
                from trajectory_video_overlay import render

            missing_frames, gaps = render(args.video_capture, args.output_dir / 'overlays.mp4',
                                          args.video_speed or 1., events, comparisons)
            print(f'Wrote overlays.mp4 with {missing_frames} missing decision source frames and '
                  f'{gaps} gap frames')
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.exit(1, f'Cannot compare trajectories: {error}\n')

    counts = Counter(item.outcome for item in comparisons)
    summary = ', '.join(f'{count} {name.replace("_", " ")}' for name, count in sorted(counts.items()))
    missing = sum(item.trace_error is not None for item in comparisons)
    print(f'{len(comparisons)} decisions ({summary or "empty capture"}), '
          f'{missing} accepted without a usable trajectory, {len(selected)} plots')
    return 0


if __name__ == '__main__':  # run as a script
    raise SystemExit(main())

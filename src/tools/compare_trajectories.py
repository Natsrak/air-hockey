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
    mask = event.get('switch_mask')
    if type(mask) is int and mask > 0:
        return ', '.join(names.get(pin, f'GPIO {pin}') for pin in range(mask.bit_length()) if mask & (1 << pin))
    return event.get('switch') or 'unknown switch'


def limit_switch_names(events):
    return {switch['gpio']: switch['name']
            for event in events if event.get('event') == 'firmware_config'
            for switch in (event.get('switches') or {}).get('switches', ())}


class Record:
    """Field equality and repr for plain records. The Jetson runs Python 3.6, which predates dataclasses."""

    def __eq__(self, other):
        return type(self) is type(other) and vars(self) == vars(other)

    def __repr__(self):
        fields = ', '.join('{}={!r}'.format(key, value) for key, value in vars(self).items())
        return '{}({})'.format(type(self).__name__, fields)


class Plan(Record):
    def __init__(self, rx_us, start_us, pieces):
        self.rx_us = rx_us
        self.start_us = start_us
        self.pieces = pieces

    @classmethod
    def decode(cls, trace):
        if not isinstance(trace, dict) or trace.get('version') != 1:
            raise ValueError('missing or unsupported trajectory version')
        rx, start = trace.get('rx_us'), trace.get('start_us')
        if type(rx) is not int or type(start) is not int or not 0 <= rx <= start:
            raise ValueError('invalid Pico receive or handoff timestamp')
        encoded = trace.get('pieces')
        if not isinstance(encoded, list) or len(encoded) not in (2, 3):
            raise ValueError('expected an approach, optional brake, and hold')
        pieces = []
        for item in encoded:
            if not isinstance(item, str) or len(item) != 80:
                raise ValueError('expected 80 hex digits per piece')
            data = bytes.fromhex(item)
            if len(data) != 40:
                raise ValueError('expected 80 hex digits per piece')
            piece = struct.unpack('>10f', data)
            if not all(map(math.isfinite, piece)) or piece[0] >= piece[1]:
                raise ValueError('invalid trajectory piece')
            if piece[0] != (pieces[-1][1] if pieces else 0):
                raise ValueError('discontinuous piece times')
            pieces.append(piece)
        if any(pieces[-1][4:]):
            raise ValueError('invalid hold coefficients')
        return cls(rx, start, pieces)

    @property
    def handoff_s(self):
        return (self.start_us - self.rx_us) / 1e6

    @property
    def arrival_s(self):
        return self.pieces[0][1]

    @property
    def stop_s(self):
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
        peak = self.pieces[-1][3]
        for start, end, _, y, _, vy, _, cy, _, dy in self.pieces[:-1]:
            duration = end - start
            times = [0., duration]
            if dy:
                discriminant = cy**2 - 3*dy*vy
                if discriminant >= 0:
                    root = math.sqrt(discriminant)
                    numerator = -cy - math.copysign(root, cy)
                    times.append(numerator / (3*dy))
                    if numerator:
                        times.append(vy / numerator)
            elif cy:
                times.append(-vy / (2*cy))
            peak = max(peak, *(y + t*(vy + t*(cy + t*dy)) for t in times if 0 <= t <= duration))
        return peak


class Comparison(Record):
    def __init__(self, decision, dispatch=None, skip_reason=None, reply=None, completion='unknown',
                 plan=None, trace_error=None):
        self.decision = decision
        self.dispatch = dispatch
        self.skip_reason = skip_reason
        self.reply = reply
        self.completion = completion
        self.plan = plan
        self.trace_error = trace_error

    @property
    def outcome(self):
        if self.reply is not None:
            return 'accepted' if self.reply['status'] == 'ACCEPTED' else 'rejected'
        if self.dispatch is not None:
            return 'dispatch_failed' if self.dispatch['event'] == 'trajectory_dispatch_failed' else 'no_reply'
        return 'skipped' if self.skip_reason else 'no_dispatch_record'

    def row(self):
        decision = self.decision
        packet = self.dispatch['packet'] if self.dispatch else {}
        model_xy = scaled_pair(decision['model_xy_m'], 1000)
        model_velocity = scaled_pair(decision['model_velocity_m_s'], 1000)
        model_duration = decision['model_duration_s']
        wire_xy = (packet.get('x_mm'), packet.get('y_mm'))
        wire_velocity = (None, None)
        if packet:
            speed, angle = packet['v_mm_ms'] * 1000, packet.get('angle_rad', 0.)
            wire_velocity = (speed * math.cos(angle), speed * math.sin(angle))
        scheduled_xy, scheduled_velocity, stop_xy = (None, None), (None, None), (None, None)
        arrival_ms = handoff_ms = brake_ms = None
        if self.plan:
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
    return tuple(value * scale for value in pair) if pair is not None else (None, None)


def distance(a, b):
    if None not in (*a, *b):
        return math.hypot(a[0]-b[0], a[1]-b[1])
    return None


def read_events(path):
    with path.open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                if not line.endswith('\n'):
                    print(f'Ignoring incomplete final line {number}', file=sys.stderr)
                    break
                raise ValueError(f'Invalid JSON on line {number}: {error.msg}') from error
            if not isinstance(event, dict):
                raise ValueError(f'Expected an event object on line {number}')
            yield event


def compare(path, events=None):
    decisions, moves, replies = {}, {}, []
    version = None
    for event in read_events(path) if events is None else events:
        name = event.get('event')
        if name == 'trajectory_trace_started':
            version = event.get('version')
            continue
        decision_id = event.get('decision_id')
        if decision_id is None:
            continue
        if name == 'decision':
            if decision_id in decisions:
                raise ValueError(f'Duplicate decision {decision_id}')
            decisions[decision_id] = Comparison(event, skip_reason=event.get('timing_skipped'))
        elif name == 'trajectory_skip':
            decisions[decision_id].skip_reason = event['reason']
        elif name in ('trajectory_dispatch', 'trajectory_dispatch_failed'):
            key = (event['connection_generation'], event['move_id'])
            comparison = decisions[decision_id]
            if key in moves or comparison.dispatch is not None:
                raise ValueError(f'Duplicate dispatch for decision {decision_id} or MOVE {key}')
            moves[key] = comparison
            comparison.dispatch = event
        elif name == 'trajectory_reply':
            replies.append(event)

    if version != 1:
        raise ValueError('Expected a version 1 --trace-trajectories capture')
    for event in replies:
        key = (event['connection_generation'], event['move_id'])
        comparison = moves.get(key)
        reply = event['reply']
        if (comparison is None or comparison.decision['decision_id'] != event['decision_id']
                or reply.get('id') != event['move_id']):
            raise ValueError(f'Unmatched reply for MOVE {key}')
        status = reply['status']
        if status in ('DONE', 'PREEMPTED'):
            if comparison.outcome != 'accepted' or comparison.completion != 'unknown':
                raise ValueError(f'Unexpected {status} for MOVE {key}')
            comparison.completion = status.lower()
            continue
        if comparison.reply is not None or status not in ('ACCEPTED', 'ERROR'):
            raise ValueError(f'Unexpected {status} for MOVE {key}')
        comparison.reply = reply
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
    trips = [event for event in events if event.get('event') == 'trajectory_limit_trip']
    if not trips:
        return
    names = limit_switch_names(events)
    moves = {(item.dispatch['connection_generation'], item.dispatch['move_id']): item
             for item in comparisons if item.dispatch}
    with (output_dir / 'limit_trips.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=LIMIT_TRIP_FIELDS)
        writer.writeheader()
        for trip in trips:
            row = {key: trip.get(key) for key in LIMIT_TRIP_FIELDS}
            row['switch'] = trip_switch(trip, names)
            item = moves.get((trip.get('connection_generation'), trip.get('move_id')))
            if item is not None:
                packet = item.dispatch['packet']
                row.update(decision_id=item.decision['decision_id'],
                           target_x_mm=packet.get('x_mm'), target_y_mm=packet.get('y_mm'),
                           planned_peak_y_mm=item.plan.peak_y_mm() if item.plan else None)
            writer.writerow(row)


def plot(comparison, path):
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
    for start, end, label, style in (
        (0., plan.arrival_s, 'Scheduled approach', '-'),
        (plan.arrival_s, plan.stop_s, 'Scheduled braking', '--'),
    ):
        if end <= start:
            continue
        times = [start + index * (end-start)/200 for index in range(201)]
        x, y = zip(*(plan.evaluate(t)[0] for t in times))
        elapsed_ms = [(plan.handoff_s + t) * 1000 for t in times]
        xy.plot(x, y, color='tab:blue', linestyle=style, label=label)
        x_axis.plot(elapsed_ms, x, color='tab:blue', linestyle=style)
        y_axis.plot(elapsed_ms, y, color='tab:blue', linestyle=style)
    for prefix, label, marker, color, time_ms in markers:
        x, y = row[f'{prefix}_x_mm'], row[f'{prefix}_y_mm']
        size = {'x': 10, '+': 12, 'o': 8, 's': 14}[marker]
        xy.plot(x, y, marker=marker, color=color, label=label, fillstyle='none',
                linestyle='none', markersize=size)
        for axis, position in ((x_axis, x), (y_axis, y)):
            if time_ms is None:
                axis.axhline(position, color=color, linestyle=':', alpha=.65)
            else:
                axis.plot(time_ms, position, marker=marker, color=color, fillstyle='none', markersize=size)
    xy.set(xlabel='X (mm)', ylabel='Y (mm)', aspect='equal')
    xy.legend(loc='best')
    x_axis.set(ylabel='X (mm)', xlim=(0, None))
    y_axis.set(xlabel='Time since Pico received MOVE (ms)', ylabel='Y (mm)')
    for axis in (xy, x_axis, y_axis):
        axis.grid(alpha=.25)
    figure.savefig(path, dpi=150)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--plot-decision', type=int, action='append', metavar='ID')
    parser.add_argument('--video-capture', type=Path, metavar='DIR',
                        help='Export overlays.mp4 using the matching Jetson video capture')
    parser.add_argument('--video-speed', type=float, metavar='RATE',
                        help='Playback rate from 0 to 1, e.g. 0.25 for quarter speed (default 1)')
    args = parser.parse_args(argv)
    if args.video_speed is not None and (not args.video_capture or not 0 < args.video_speed <= 1):
        parser.error('--video-speed requires --video-capture and a playback rate above 0 and at most 1')
    try:
        events = list(read_events(args.capture))
        comparisons = compare(args.capture, events)
        by_id = {item.decision['decision_id']: item for item in comparisons}
        if args.plot_decision:
            selected = []
            for decision_id in dict.fromkeys(args.plot_decision):
                if decision_id not in by_id or by_id[decision_id].plan is None:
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
        for item in selected:
            plot(item, args.output_dir / f"decision-{item.decision['decision_id']}.png")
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


if __name__ == '__main__':
    raise SystemExit(main())

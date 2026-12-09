# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Project trajectory comparisons onto the corresponding raw rink frames."""
from bisect import bisect_right
from collections import defaultdict, namedtuple
import csv
from functools import lru_cache
import json
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np

if __package__:  # imported as part of tools vs run as a script
    from .compare_trajectories import limit_switch_names, trip_switch
else:
    from compare_trajectories import limit_switch_names, trip_switch


MODEL = (0, 171, 255)
WIRE = (97, 245, 91)
APPROACH = (255, 231, 48)
BRAKE = (232, 140, 245)
PANEL_HEIGHT = 88
FONT = cv2.FONT_HERSHEY_SIMPLEX
LEGEND = (('Model', MODEL), ('Sent', WIRE), ('Scheduled', APPROACH), ('Braking', BRAKE))


# An immutable frame index row. A namedtuple because the Jetson's Python 3.6 has no dataclasses.
Frame = namedtuple('Frame', 'segment number received_s offset nbytes')


def read_index(directory):
    """Read and validate frames.csv, the byte index into frames.mjpg."""
    frames = []
    with (directory / 'frames.csv').open(newline='', encoding='utf-8') as stream:
        if stream.readline().strip() != 'segment,frame,monotonic_s,offset,nbytes':  # header must match exactly
            raise ValueError('Invalid video frame index header')
        # Parse rows; each must move forward in segment, time, offset and frame number
        for line_number, line in enumerate(stream, 2):
            if not line.endswith('\n'):
                break  # A recording can end midway through its final index row.
            try:
                segment, number, received, offset, nbytes = next(csv.reader((line,)))
                frame = Frame(int(segment), int(number), float(received), int(offset), int(nbytes))
            except ValueError as error:
                raise ValueError(f'Invalid video frame index at line {line_number}') from error
            previous = frames[-1] if frames else None
            # Reject out-of-range values or rows that go backwards or overlap
            if (frame.segment < 1 or frame.number < 1 or not math.isfinite(frame.received_s)
                    or frame.offset < 0 or frame.nbytes < 2
                    or (previous and (frame.segment < previous.segment
                        or frame.received_s <= previous.received_s
                        or frame.offset < previous.offset + previous.nbytes
                        or (frame.segment == previous.segment and frame.number <= previous.number)))):
                raise ValueError(f'Invalid video frame index at line {line_number}')
            frames.append(frame)
    if not frames:  # empty recording
        raise ValueError('The video capture contains no indexed frames')
    return frames


def align(directory, events, comparisons, frames, capture_id, *, sampled=False):
    """Map each segment's frames to the decision being shown, plus per-segment calibrations."""
    raw_bytes = (directory / 'frames.mjpg').stat().st_size
    source_frames = {(frame.segment, frame.number) for frame in frames
                     if frame.offset + frame.nbytes <= raw_bytes}
    by_decision = {item.decision['decision_id']: item for item in comparisons}
    changes = defaultdict(dict)
    calibrations = {}
    missing = 0
    # The video must come from the same session as the trajectory log
    if not capture_id or not any(event.get('event') == 'trajectory_video_started'
                                and event.get('capture_id') == capture_id for event in events):
        raise ValueError(f'{directory} does not belong to this trajectory log')
    # Collect calibrations and the frames where the displayed decision changes
    for event in events:
        kind = event.get('event')
        segment = event.get('video_segment')
        if segment is None:  # not tied to the video
            continue
        # New segment: invert its pixel-to-table homography for table-to-pixel drawing
        if kind == 'trajectory_video_segment':
            matrix = np.asarray(event['pixel_to_table_mm'], dtype=float)
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all():  # must be a finite 3x3
                raise ValueError(f'Invalid video calibration in segment {segment}')
            try:
                calibrations[segment] = np.linalg.inv(matrix)
            except np.linalg.LinAlgError as error:
                raise ValueError(f'Singular video calibration in segment {segment}') from error
        elif kind in ('decision', 'trial_complete', 'trial_lost'):
            frame = event['video_frame']
            decision = None
            if kind == 'decision':  # trial end events clear the overlay (None)
                # Sampled archives use the decision's source sequence to draw on the next saved frame.
                if sampled or (segment, frame) in source_frames:
                    decision = by_decision[event['decision_id']]
                else:
                    missing += 1
            changes[segment][frame] = decision
    if any(frame.segment not in calibrations for frame in frames):  # every segment needs a calibration
        raise ValueError('Missing calibration for a recorded video segment')
    return calibrations, {segment: sorted(changes[segment].items()) for segment in changes}, missing


def playback(frames, fps, *, sampled=False):
    """Keep every indexed frame and pad gaps on the fixed-rate output timeline."""
    previous = frames[0]
    start = previous.received_s
    last_tick = 0
    yield previous
    for frame in frames[1:]:  # place each frame on the output tick nearest its timestamp
        # Sampled archives: missing ticks are gaps (None)
        if sampled:
            tick = math.floor((frame.received_s - start) * fps + 1e-7)
            for _ in range(last_tick + 1, tick):
                yield None
            yield frame
            last_tick = tick
            continue
        tick = max(last_tick + 1, round((frame.received_s - start) * fps))
        contiguous = (frame.segment == previous.segment and frame.number == previous.number + 1
                      and frame.received_s - previous.received_s <= 1.5 / fps)
        # Fill skipped ticks: repeat the last frame across jitter, else mark a gap
        for _ in range(last_tick + 1, tick):
            yield previous if contiguous else None
        yield frame
        previous, last_tick = frame, tick


def recovery_timeline(events):
    """Per segment, list (time, banner) entries; a None banner marks recovery ending."""
    names = limit_switch_names(events)
    by_segment = defaultdict(list)
    # Walk limit trips and recovery events in time order
    for event in sorted((event for event in events if event.get('video_segment') is not None
                         and event['event'] in ('trajectory_limit_trip', 'trajectory_video_recovery')),
                        key=lambda event: event['monotonic_s']):
        timeline = by_segment[event['video_segment']]
        # Banner text by cause: limit trip, motion recovery, camera recovery, or resumed (None)
        if event['event'] == 'trajectory_limit_trip':
            title = f"Limit recovery | {trip_switch(event, names)}"
            if event.get('move_id') is not None:  # name the MOVE that tripped it
                title += f" | MOVE {event['move_id']}"
        elif event['phase'] == 'motion':
            if timeline and timeline[-1][1]:
                continue  # Keep the specific limit trip already shown.
            title = 'Motion recovery'
        else:
            title = 'Camera recovery' if event['phase'] == 'camera' else None
        timeline.append((event['monotonic_s'], title))
    return by_segment


def project(matrix, points):
    """Map table points (mm) to integer pixels with a homography; None if unprojectable."""
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    if np.any(np.abs(homogeneous[:, 2]) < 1e-9):  # point at infinity
        return None
    pixels = homogeneous[:, :2] / homogeneous[:, 2, None]
    if not np.isfinite(pixels).all() or np.any(np.abs(pixels) > 1_000_000):  # too far off-frame to draw
        return None
    return np.rint(pixels).astype(np.int32)


def geometry(comparison, matrix, row=None):
    """Return pixel paths (approach, braking) and target markers for one decision."""
    if row is None:  # callers may pass a precomputed row
        row = comparison.row()
    markers = []
    # One marker per target that has a position and projects on screen
    for prefix, color, shape in (
        ('model', MODEL, cv2.MARKER_TILTED_CROSS), ('wire', WIRE, cv2.MARKER_CROSS),
        ('scheduled', APPROACH, cv2.MARKER_DIAMOND), ('stop', BRAKE, cv2.MARKER_SQUARE),
    ):
        x, y = row[f'{prefix}_x_mm'], row[f'{prefix}_y_mm']
        if x is not None and y is not None:
            pixels = project(matrix, [(x, y)])
            if pixels is not None:
                markers.append((pixels[0], color, shape))
    paths = []
    plan = comparison.plan
    # Sample the Pico's planned approach and braking curves
    if plan is not None:
        for start, end, color in ((0., plan.arrival_s, APPROACH), (plan.arrival_s, plan.stop_s, BRAKE)):
            if end > start:  # skip empty phases
                pixels = project(matrix, [plan.evaluate(t)[0] for t in np.linspace(start, end, 65)])
                if pixels is not None:
                    paths.append((pixels, color))
    return paths, markers


def panel_layout(width, model_name):
    """Lay out the caption panel: font scale, legend positions and policy label."""
    scale = max(.30, min(.60, width / 1600))
    legend = []
    x = 10
    for text, color in LEGEND:  # legend entries left to right
        legend.append((text, x, color))
        x += cv2.getTextSize(text, FONT, scale, 1)[0][0] + 18

    model_label = None
    panel_height = PANEL_HEIGHT
    # Show the policy name after the legend, or on its own row if it won't fit
    if model_name:
        text = f'Policy: {model_name}'
        text_width = cv2.getTextSize(text, FONT, scale, 1)[0][0]
        if x + text_width <= width - 10:
            model_label = (text, x, 72, scale)
        else:
            # Give the name its own row when the legend leaves too little room.
            panel_height += 24
            name_scale = scale * min(1., max(1, width - 22) / text_width)
            model_label = (text, 10, 96, name_scale)
    return scale, legend, model_label, panel_height


def draw(image, layout, frame_label, decision_label=None, overlay=None):
    """Add the caption panel to a frame and draw any decision overlay on it."""
    scale, legend, model_label, panel_height = layout
    frame_height = image.shape[0]
    output = cv2.copyMakeBorder(image, 0, panel_height, 0, 0, cv2.BORDER_CONSTANT)

    def label(text, x, y, color=(235, 235, 235), font_scale=scale):
        """Write text in the panel below the frame."""
        cv2.putText(output, text, (x, frame_height + y), FONT, font_scale, color, 1, cv2.LINE_AA)

    label(frame_label, 10, 20)
    if model_label:  # policy name, if known
        text, x, y, name_scale = model_label
        label(text, x, y, font_scale=name_scale)
    if decision_label is None:  # plain frame, no decision shown
        return output
    # Banner only (recovery status), shrunk to fit the width
    if overlay is None:
        width = cv2.getTextSize(decision_label, FONT, scale, 1)[0][0]
        title_scale = scale * min(1., max(1, image.shape[1] - 22) / width)
        label(decision_label, 10, 47, MODEL, title_scale)
        return output
    label(decision_label, 10, 47)
    paths, markers = overlay
    canvas = output[:frame_height]
    for pixels, color in paths:  # planned curves
        cv2.polylines(canvas, [pixels], False, color, 2, cv2.LINE_AA)
    for point, color, shape in markers:  # target markers, sized per shape
        size = {cv2.MARKER_TILTED_CROSS: 25, cv2.MARKER_CROSS: 21,
                cv2.MARKER_DIAMOND: 15, cv2.MARKER_SQUARE: 9}[shape]
        cv2.drawMarker(canvas, tuple(point), color, shape, size, 2, cv2.LINE_AA)
    for text, x, color in legend:  # color key
        label(text, x, 72, color)
    return output


def render(directory, output, speed, events, comparisons):
    """Write an MP4 of the capture with decision overlays; return (missing frames, gap frames)."""
    with (directory / 'metadata.json').open(encoding='utf-8') as stream:
        metadata = json.load(stream)
    if metadata.get('version') not in (1, 2):  # 2 = sampled archive
        raise ValueError('Unsupported video capture version')
    sampled = metadata['version'] == 2
    width, height, fps = (metadata[key] for key in ('width', 'height', 'fps'))
    # Sizes must be integers of at least 2 and fps finite and positive
    if (any(type(size) is not int or size < 2 for size in (width, height))
            or type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0):
        raise ValueError('Invalid video capture dimensions or frame rate')
    frames = read_index(directory)
    calibrations, changes, missing = align(directory, events, comparisons, frames, metadata['capture_id'],
                                           sampled=sampled)
    indices = {segment: [key for key, _ in entries] for segment, entries in changes.items()}
    recovery = recovery_timeline(events)
    recovery_times = {segment: [stamp for stamp, _ in entries] for segment, entries in recovery.items()}
    decisions = {item.decision['decision_id']: item for item in comparisons}
    model = next((event['model'] for event in events if event.get('event') == 'ready'
                  and isinstance(event.get('model'), str) and event['model']), '')
    layout = panel_layout(width, Path(model).name)
    blank = np.zeros((height, width, 3), np.uint8)
    gap = draw(blank, layout, 'Recording gap')

    @lru_cache(maxsize=1)
    def drawing_for(segment, decision_id):
        """Build (cached) the title and overlay geometry for one decision."""
        item = decisions[decision_id]
        row = item.row()
        detail = row['reason'] or row['trace_error']
        title = f"Decision {decision_id} replay  |  {row['outcome'].replace('_', ' ')}"
        if row['completion'] in ('done', 'preempted'):  # append how the MOVE ended
            title += f" / {row['completion']}"
        if detail:  # rejection reason or trace error
            title += f" ({detail.replace('_', ' ')})"
        return title, geometry(item, calibrations[segment], row)

    @lru_cache(maxsize=1)
    def draw_frame(frame):
        """Decode and annotate one frame; return (image, whether the frame was usable)."""
        video.seek(frame.offset)
        payload = video.read(frame.nbytes)
        if len(payload) != frame.nbytes:  # truncated recording
            return gap, False
        image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (height, width):  # corrupt JPEG
            return gap, False
        frame_label = (f'Segment {frame.segment}  |  frame {frame.number}  |  '
                       f'{frame.received_s - frames[0].received_s:.3f} s')
        recovery_index = bisect_right(recovery_times.get(frame.segment, ()), frame.received_s) - 1
        resumed_at = None
        # During a recovery, show its banner instead of a decision
        if recovery_index >= 0:
            resumed_at, status = recovery[frame.segment][recovery_index]
            if status is not None:
                return draw(image, layout, frame_label, status), True
        index = bisect_right(indices.get(frame.segment, ()), frame.number) - 1
        item = changes[frame.segment][index][1] if index >= 0 else None
        # No current decision, or it predates the last recovery: plain frame
        if item is None or (resumed_at is not None and item.decision['monotonic_s'] < resumed_at):
            return draw(image, layout, frame_label), True
        title, overlay = drawing_for(frame.segment, item.decision['decision_id'])
        return draw(image, layout, frame_label, title, overlay), True

    with tempfile.NamedTemporaryFile(dir=output.parent, suffix='.mp4', delete=False) as stream:
        temporary = Path(stream.name)
    valid = gaps = 0
    try:
        # Use even output dimensions for the MP4 encoder without cropping the image.
        encoded_width = width + width % 2
        encoded_height = gap.shape[0] + height % 2
        with (directory / 'frames.mjpg').open('rb') as video:
            writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*'mp4v'), fps * speed,
                                     (encoded_width, encoded_height))
            try:
                if not writer.isOpened():  # codec unavailable
                    raise ValueError('OpenCV could not open the MP4 video writer')
                # Encode every output tick, counting usable frames and gaps
                for frame in playback(frames, fps, sampled=sampled):
                    rendered, usable = draw_frame(frame) if frame is not None else (gap, False)
                    valid += usable
                    gaps += not usable
                    if width % 2 or height % 2:  # pad odd dimensions to even
                        rendered = cv2.copyMakeBorder(rendered, 0, height % 2, 0, width % 2,
                                                      cv2.BORDER_CONSTANT)
                    writer.write(rendered)
            finally:
                writer.release()
        if not valid:  # nothing but gaps
            raise ValueError('The video capture contains no decodable frames')
        check = cv2.VideoCapture(str(temporary))
        try:
            if not check.read()[0]:  # read back one frame to prove it plays
                raise ValueError('OpenCV did not produce a playable MP4')
        finally:
            check.release()
        temporary.replace(output)
    except cv2.error as error:
        raise ValueError(f'OpenCV video export failed: {error}') from error
    finally:
        if temporary.exists():  # remove the temp file on failure
            temporary.unlink()
    return missing, gaps

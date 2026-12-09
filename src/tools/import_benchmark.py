# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Download a Jetson benchmark and export a QuickTime video and PPO episodes."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

import cv2
import numpy as np

if __package__:  # imported as tools.import_benchmark vs run as a script
    from . import compare_trajectories as comparison
    from . import trajectory_video_overlay as overlay
else:
    import compare_trajectories as comparison
    import trajectory_video_overlay as overlay

REPO = Path(__file__).resolve().parents[1]  # src/
ROOT = REPO.parent                            # repository root (videos/, build/)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "refactor/refactor-vision"))
import vision

CAPTURE_NAME = re.compile(r"trajectory-capture\.[A-Za-z0-9_-]+")
HOST = re.compile(r"(?:[A-Za-z0-9_.-]+@)?[A-Za-z0-9][A-Za-z0-9_.-]*")
DEFAULT_VIDEO_SPEED = .25
REPORT = "benchmark-report"


def read_capture(capture, *, require_manifest=False):
    """Load a capture's video metadata, events and frame index, checking they agree."""
    video = capture / "rink-video"
    meta = json.loads((video / "metadata.json").read_text())
    events = list(comparison.read_events(capture / "trajectory.jsonl"))
    frames = overlay.read_index(video)
    cursor = 0
    # Frame records must tile frames.mjpg with no gaps
    for frame in frames:
        if frame.offset != cursor:
            raise ValueError("Noncontiguous camera packet index")
        cursor += frame.nbytes
    # The index, capture ID and controller log must all describe the same capture
    if cursor != (video / "frames.mjpg").stat().st_size:
        raise ValueError("Camera index does not cover the recorded packets")
    if not re.fullmatch(r"[0-9a-f]{32}", meta["capture_id"]):
        raise ValueError("Invalid camera capture ID")
    if not any(e["event"] == "trajectory_video_started" and e["capture_id"] == meta["capture_id"] for e in events):
        raise ValueError("Camera and controller capture IDs differ")
    manifest = capture / "complete.json"
    # The completion manifest, if present or required, must match
    if manifest.exists() or require_manifest:
        info = json.loads(manifest.read_text())
        if (info["version"] != 1 or info["capture_id"] != meta["capture_id"]
                or info["written_frames"] != len(frames)):
            raise ValueError("Capture does not match the completed manifest")
    return video, meta, events, frames


def download(host, name, target, remote_root="benchmark-captures"):
    """Copy a completed capture from the Jetson (newest if unnamed) and validate it."""
    # Validate inputs before they reach a remote shell command
    if not HOST.fullmatch(host):
        raise ValueError("Use an SSH host or user@host")
    if not re.fullmatch(r"[A-Za-z0-9_./-]+", remote_root) or ".." in Path(remote_root).parts:
        raise ValueError("Use a simple remote capture directory path")
    # No name given: pick the most recently completed capture
    if name is None:
        directory = shlex.quote(remote_root) if remote_root.startswith("/") else '"$HOME"/' + shlex.quote(remote_root)
        command = ("find -H " + directory + " -mindepth 2 -maxdepth 2 -name complete.json "
                   "-type f -printf '%T@ %h\\n'")
        listing = subprocess.check_output(["ssh", host, command], text=True)
        entries = []
        # Each line is "<mtime> <capture dir>"
        for line in listing.splitlines():
            stamp, folder = line.split(" ", 1)
            candidate = Path(folder).name
            if CAPTURE_NAME.fullmatch(candidate):  # ignore unrelated folders
                entries.append((float(stamp), candidate))
        if not entries:  # nothing finished on the Jetson
            raise ValueError("No completed Jetson benchmark captures found")
        _, name = max(entries)
    if not CAPTURE_NAME.fullmatch(name):  # reject unsafe or unexpected names
        raise ValueError("Expected a trajectory-capture.<id> directory name")
    capture = target / name
    # Already downloaded: reuse it if valid
    if capture.exists():
        try:
            read_capture(capture, require_manifest=True)
        except (OSError, ValueError, KeyError) as error:
            raise ValueError(f"Existing local copy is invalid. Move it aside and retry: {capture}") from error
        return capture
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".benchmark-download-", dir=target) as folder:
        staging = Path(folder)
        subprocess.run(["scp", "-r", f"{host}:{remote_root.rstrip('/')}/{name}", str(staging)], check=True)
        read_capture(staging / name, require_manifest=True)
        try:
            (staging / name).rename(capture)
        except OSError:
            if not capture.is_dir():  # a concurrent import may have won the rename
                raise
            read_capture(capture, require_manifest=True)
    return capture


def track_puck(video, meta, events, frames):
    """Detect the puck in each recorded frame and group positions (m) by segment and recovery phase."""
    ready = next(e for e in events if e["event"] == "ready")
    settings = vision.detector_settings(ready["vision_settings"]["hsv"], 2)
    width = ready["vision_settings"]["table"]["width_mm"] / 1000
    length = ready["vision_settings"]["table"]["length_mm"] / 1000
    calibrations = {e["video_segment"]: vision.tracking_matrix(e["pixel_to_table_mm"], 2)
                    for e in events if e["event"] == "trajectory_video_segment"}
    recovery = overlay.recovery_timeline(events)
    recovery_times = {segment: [stamp for stamp, _ in phases] for segment, phases in recovery.items()}
    tracks = defaultdict(list)
    with (video / "frames.mjpg").open("rb") as source:
        # Decode each frame at half resolution and run the live detector
        for frame in frames:
            phase = bisect_right(recovery_times.get(frame.segment, ()), frame.received_s) - 1
            if phase >= 0 and recovery[frame.segment][phase][1] is not None:  # skip frames during recovery
                continue
            source.seek(frame.offset)
            image = cv2.imdecode(np.frombuffer(source.read(frame.nbytes), np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
            if image is None or image.shape[:2] != (meta["height"] // 2, meta["width"] // 2):  # corrupt frame
                continue
            circles, _ = vision.analyze_color(image, settings)
            if not circles:  # no puck seen
                continue
            points = vision.project(calibrations[frame.segment], [circle[0] for circle in circles]) / 1000
            plausible = [point for point in points if 0 <= point[0] <= width and -.10 <= point[1] <= length]
            if len(plausible) == 1:  # keep only unambiguous detections on the table
                tracks[frame.segment, phase].append((frame, plausible[0]))
    return ready, tracks


def incoming_track(track, end, width, radius, max_interval):
    """Walk back from the goal through the incoming flight, including rail bounces."""
    start = end
    last_velocity = None
    # Step back one frame at a time while the motion stays a plausible incoming shot
    while start:
        later, xy = track[start]
        earlier, previous = track[start - 1]
        dt = later.received_s - earlier.received_s
        velocity = (xy - previous) / dt
        if dt > max_interval or velocity[1] > -.20 or np.linalg.norm(velocity) > 12:  # gap, not incoming, or implausibly fast
            break
        rail = min(xy[0], width - xy[0], previous[0], width - previous[0]) < radius + .04
        if last_velocity is not None and np.linalg.norm(last_velocity - velocity) > 1.6 and not rail:  # sudden change away from a rail: a hit
            break
        last_velocity = velocity
        start -= 1
    return track[start:end + 1]


def motion_samples(events):
    """Collect timestamped mallet state per video segment, falling back to legacy RL logs."""
    samples, legacy = defaultdict(list), defaultdict(list)
    for e in events:
        segment, stamp = e.get("video_segment"), e.get("monotonic_s")
        if segment is None or stamp is None:  # not tied to the video
            continue
        # Prefer mallet telemetry; else the mallet part of a decision's observation
        if e["event"] == "trajectory_mallet_state":
            samples[segment].append((stamp, e["mallet"]))
        elif e["event"] == "decision" and "observation" in e and len(e["observation"]) >= 8:
            # Legacy RL logs use puck XY/VXY then mallet XY/VXY in SI.
            legacy[segment].append((stamp, e["observation"][4:8]))
    for segment, fallback in legacy.items():  # use legacy samples only where telemetry is missing
        if segment not in samples:
            samples[segment] = fallback
    return samples


def mallet_at(samples, frame, events):
    """Estimate mallet position and velocity (m, m/s) at a frame's time, or None."""
    nearby = samples[frame.segment]
    # Extrapolate from the nearest sample within 55 ms
    if nearby:
        stamp, state = min(nearby, key=lambda sample: abs(sample[0] - frame.received_s))
        if abs(stamp - frame.received_s) <= .055:
            dt = frame.received_s - stamp
            return [state[0] + dt * state[2], state[1] + dt * state[3]], list(state[2:])
    has_moved = any(e["event"] == "trajectory_dispatch"
                    and e.get("monotonic_s", float("-inf")) <= frame.received_s for e in events)
    # Before the first MOVE the mallet is still at its parked position
    if not has_moved:
        parked = next((e["state"] for e in events if e["event"] == "parked"), None)
        if parked is not None:
            return [parked["x_mm"] / 1000, parked["y_mm"] / 1000], [0., 0.]
    return None


def flight_landmarks(path, width, radius):
    """Find side-rail bounces: X direction reversals near either rail."""
    bounces = []
    for i in range(1, len(path) - 1):  # each interior point
        frame, xy = path[i]
        before = xy[0] - path[i - 1][1][0]
        after = path[i + 1][1][0] - xy[0]
        # Reversal near the low-X or high-X rail
        if before < -.001 and after > .001 and xy[0] < radius + .04:
            bounces.append((frame, xy, "low_x"))
        elif before > .001 and after < -.001 and xy[0] > width - radius - .04:
            bounces.append((frame, xy, "high_x"))
    return bounces


def check_flight(physics, position, velocity, anchor, path, bounces, radius, width):
    """Simulate the fitted puck and check it matches the observed end point, time and bounces."""
    # Disable the simulated mallet for comparison against pre-contact puck flight.
    physics.reset(puck_position=tuple(position), puck_velocity=tuple(velocity))
    end_frame, end_xy = path[-1]
    expected_time = end_frame.received_s - anchor.received_s
    actual_bounces = []
    state = physics.get_state()
    # Step until just past the observed end time
    for _ in range(round((expected_time + .041) / physics.model.opt.timestep)):
        prior = state
        state = physics.step()
        # Record simulated rail bounces (X velocity flips near a rail)
        if prior["puck_vx"] < 0 < state["puck_vx"] and state["puck_x"] < radius + .025:
            actual_bounces.append("low_x")
        elif prior["puck_vx"] > 0 > state["puck_vx"] and state["puck_x"] > width - radius - .025:
            actual_bounces.append("high_x")
        # On crossing the observed end Y: within 30 mm, 30 ms and same bounces
        if prior["puck_y"] > end_xy[1] >= state["puck_y"]:
            return (abs(state["puck_x"] - end_xy[0]) <= .030 and abs(state["time"] - expected_time) <= .030
                    and actual_bounces == [side for _, _, side in bounces])
    return False


def reconstruct(physics, path, samples, events, width, radius, fit_frames, flight_frames):
    """Fit the shot's initial puck state and verify it in simulation; return (episode, failure reason)."""
    if len(path) < flight_frames:  # not enough track to fit and validate
        return None, "Too few consecutive puck measurements"
    bounces = flight_landmarks(path, width, radius)
    # Fit the earliest clean window on the post-strike, pre-bounce leg.
    has_mallet = tried_replay = False
    for index in range(min(8, len(path) - flight_frames + 2)):
        window = path[index:index + fit_frames]
        anchor = window[0][0]
        if bounces and window[-1][0].number >= bounces[0][0].number:  # window reaches the first bounce
            break
        times = np.array([frame.received_s - anchor.received_s for frame, _ in window])
        positions = np.array([xy for _, xy in window])
        velocity, position = np.polyfit(times, positions, 1)
        if np.max(np.linalg.norm(positions - position - times[:, None] * velocity, axis=1)) > .007:  # not a straight line within 7 mm
            continue
        if not (radius < position[0] < width - radius and velocity[1] < -.20):  # must start on the table, moving toward the robot
            continue
        mallet = mallet_at(samples, anchor, events)
        if mallet is None:  # need the robot's state at the anchor frame
            continue
        has_mallet = True
        # Use the last part of the open flight, before a possible robot or goal-rim contact.
        # Stop before any close approach to synchronized robot telemetry.
        prefix = []
        clearance = radius + float(physics.model.geom("mallet_geom").size[0]) + .012
        for frame, xy in path[index:]:
            state = mallet_at(samples, frame, events)
            if state and np.linalg.norm(xy - state[0]) <= clearance:  # too close to the mallet
                break
            if xy[1] <= radius:  # reached the goal end
                break
            prefix.append((frame, xy))
        if len(prefix) < flight_frames - 2 or prefix[0][1][1] - prefix[-1][1][1] < .12:  # need enough frames and 120 mm of travel
            continue
        expected = [bounce for bounce in bounces if bounce[0].number <= prefix[-1][0].number]
        tried_replay = True
        if not check_flight(physics, position, velocity, anchor, prefix, expected, radius, width):  # simulation disagrees
            continue
        return dict(puck_position=position.tolist(), puck_velocity=velocity.tolist(),
                    mallet_position=mallet[0], mallet_velocity=mallet[1],
                    anchor_frame=anchor.number,
                    landmarks=[dict(kind=side, frame=frame.number, position=xy.tolist(),
                                    time_s=frame.received_s - anchor.received_s)
                               for frame, xy, side in expected] + [
                        dict(kind="validation", frame=prefix[-1][0].number, position=prefix[-1][1].tolist(),
                             time_s=prefix[-1][0].received_s - anchor.received_s)]), None
    # Report the furthest point reached
    if tried_replay:
        return None, "Pre-bounce fit did not match the simulated bounce and approach within 30 mm and 30 ms"
    if has_mallet:
        return None, "Too little unobstructed puck flight before robot contact"
    return None, "No clean pre-bounce fit with synchronized robot position and velocity"


def review_capture(video, meta, events, frames, labels, video_speed):
    """Find conceded shots, confirm them as goals, and rebuild confirmed ones as training episodes."""
    from decision_making.physics.air_hockey_physics import AirHockeyPhysics

    cv2.setNumThreads(1)
    ready, tracks = track_puck(video, meta, events, frames)
    physics = AirHockeyPhysics()
    geom = physics.model.geom("mallet_geom")
    geom.contype[:] = geom.conaffinity[:] = 0
    width = ready["vision_settings"]["table"]["width_mm"] / 1000
    radius = float(physics.model.geom("puck_geom").size[0])
    low, high = physics.goal_puck_center_bounds("rail_end_neg")
    sampled = meta["version"] == 2
    max_interval = max(.034, 1.5 / meta["fps"]) if sampled else .034
    crossing_interval = max(.025, max_interval) if sampled else .025
    fit_frames = max(3, min(6, math.ceil(.05 * meta["fps"]))) if sampled else 6
    flight_frames = max(fit_frames + 1, min(10, math.ceil(.09 * meta["fps"]) + 1)) if sampled else 10
    timestamps = {(f.segment, f.number): index / (meta["fps"] * video_speed)
                  for index, f in enumerate(overlay.playback(frames, meta["fps"], sampled=meta["version"] == 2))
                  if f is not None}
    samples = motion_samples(events)
    goals = [e for e in events if e["event"] == "scoreboard" and e.get("kind") == "goal"
             and e.get("side") == "opponent" and e.get("monotonic_s") is not None]
    candidates = []
    # Scan every track for fast crossings of the review line (y = 90 mm)
    for (segment, _), track in tracks.items():
        for i in range(1, len(track)):
            frame, xy = track[i]
            previous_frame, previous = track[i - 1]
            # Create one candidate per approach through the review line.
            dt = frame.received_s - previous_frame.received_s
            if not (dt <= max_interval and previous[1] > .09 >= xy[1] and (previous[1] - xy[1]) / dt > .35):
                continue
            path = incoming_track(track, i, width, radius, max_interval)
            if len(path) < min(5, fit_frames):  # too short to fit
                continue
            tail = [(f, p) for f, p in track[i + 1:i + 30]
                    if f.received_s - frame.received_s <= .20]
            candidates.append((segment, frame, path, tail))
    associations = defaultdict(list)
    unmatched_goals = []
    # Match each scoreboard goal to the one shot that crossed just before it
    for goal in goals:
        stamp = goal["monotonic_s"]
        matches = [j for j, (_, _, path, _) in enumerate(candidates)
                   if -.04 <= stamp - path[-1][0].received_s <= .40]
        if len(matches) == 1:  # unique match, else report it for review
            associations[matches[0]].append(goal)
        else:
            nearest = min(frames, key=lambda frame: abs(frame.received_s - stamp))
            unmatched_goals.append(dict(monotonic_s=stamp, sequence=goal.get("seq"),
                                        segment=nearest.segment, frame=nearest.number,
                                        mp4_s=timestamps[(nearest.segment, nearest.number)],
                                        reason="No unique tracked shot matches the scoreboard goal"))
    reports, episodes = [], []
    # Decide each candidate's status and reconstruct confirmed goals
    for j, (segment, frame, path, tail) in enumerate(candidates):
        anchor = path[0][0]
        last = tail[-1][0] if tail else frame
        key = f"{segment}:{frame.number}"
        visible_crossing = False
        # Look for the puck crossing the goal line between the goal posts
        for (first, p), (second, q) in zip(tail, tail[1:]):
            if (second.received_s - first.received_s <= crossing_interval and p[1] > -radius >= q[1]
                    and low <= p[0] <= high and low <= q[0] <= high
                    and np.linalg.norm(q - p) / (second.received_s - first.received_s) < 12):
                visible_crossing = True
                break
        label = labels.get(key)
        evidence = ("manual_review" if label == "goal" else "scoreboard_goal" if len(associations[j]) == 1
                    else "visible_crossing" if visible_crossing else None)
        if label == "reject":  # manual rejection overrides any evidence
            evidence = None
        status = "rejected" if label == "reject" else "confirmed" if evidence else "review"
        record = dict(id=key, segment=segment, start_frame=anchor.number, end_frame=last.number,
                      review_frame=frame.number, start_mp4_s=timestamps[(segment, anchor.number)],
                      end_mp4_s=timestamps[(segment, last.number)], status=status, evidence=evidence)
        if not evidence and status == "review":  # explain why it needs a label
            record["reason"] = "No unambiguous scoreboard goal or visible goal-line crossing"
        # Confirmed goals become training episodes when the flight reconstructs
        if evidence:
            shot, reason = reconstruct(physics, path, samples, events, width, radius, fit_frames, flight_frames)
            if shot:
                episodes.append(dict(version=1, capture_id=meta["capture_id"], model_sha256=ready.get("sha256"),
                                     **record, **shot))
            else:
                record.update(status="unreconstructable", reason=reason)
        reports.append(record)
    diagnostics = [{k: e[k] for k in ("event", "reason", "shot_id", "video_segment", "video_frame")
                    if k in e} for e in events if e["event"] in (
                        "trial_lost", "move_rejected", "motion_fault", "trial_aborted", "session_failed")]
    return dict(candidates=reports, diagnostics=diagnostics, unmatched_goals=unmatched_goals), episodes


def write_atomic(path, value):
    """Write text via a temporary file in the same folder, then rename it into place."""
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".benchmark-", delete=False) as out:
        temporary = Path(out.name)
        try:
            out.write(value)
            out.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def process(capture, benchmark_dir, open_video=False, *, video_speed=DEFAULT_VIDEO_SPEED):
    """Render the overlay video, review shots, and write review.json and episodes.jsonl."""
    if not 0 < video_speed <= 1:  # playback rate must be a slow-down or real time
        raise ValueError('Video speed must be above 0 and at most 1')
    video, meta, events, frames = read_capture(capture)
    report = capture / REPORT
    report.mkdir(exist_ok=True)
    labels_path = report / "labels.json"
    labels = json.loads(labels_path.read_text()) if labels_path.exists() else {}
    # Manual labels may only mark shots as goal or reject
    if not isinstance(labels, dict) or any(value not in ("goal", "reject") for value in labels.values()):
        raise ValueError('labels.json must map review IDs to "goal" or "reject"')
    comparisons = comparison.compare(capture / "trajectory.jsonl", events)
    comparison.write_limit_trips(report, events, comparisons)
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    identity = re.sub(r"[^A-Za-z0-9_-]", "_", capture.name.removeprefix("trajectory-capture."))
    mp4 = benchmark_dir / f"trajectory-benchmark-{identity}-{meta['capture_id'][:8]}.mp4"
    overlay.render(video, mp4, video_speed, events, comparisons)
    print(f"QuickTime video: {mp4}", flush=True)
    review, episodes = review_capture(video, meta, events, frames, labels, video_speed)
    unknown = set(labels) - {entry["id"] for entry in review["candidates"]}
    if unknown:  # labels must refer to detected shots
        raise ValueError(f"Unknown shot IDs in labels.json: {', '.join(sorted(unknown))}")
    review.update(capture_id=meta["capture_id"], video=str(mp4.resolve()), playback_rate=video_speed)
    write_atomic(report / "review.json", json.dumps(review, indent=2) + "\n")
    write_atomic(report / "episodes.jsonl", "".join(json.dumps(episode, allow_nan=False) + "\n" for episode in episodes))
    print(f"{len(review['candidates'])} candidates, {len(episodes)} training episodes: {report}")
    if open_video:  # macOS: open in QuickTime, or print the path if that fails
        player = Path("/System/Applications/QuickTime Player.app")
        try:
            subprocess.run(["open", "-a", str(player) if player.exists() else "QuickTime Player", str(mp4)],
                           check=True)
        except (OSError, subprocess.SubprocessError):
            print(f"Open this video in QuickTime Player: {mp4}", file=sys.stderr)
    return review, episodes


def main(argv=None):
    """Download (or use a local) capture and process it into videos/hardware_runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="jetson@192.168.55.1")
    parser.add_argument("--remote-root", default="benchmark-captures")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--capture", help="Import a specific completed capture from the Jetson")
    source.add_argument("--local", type=Path, help="Process an existing local capture directory")
    parser.add_argument("--video-speed", type=float, metavar="RATE", default=DEFAULT_VIDEO_SPEED,
                        help="Playback rate above 0 and at most 1 (default 0.25; use 1 for real time)")
    parser.add_argument("--open", action="store_true", help="Open the result in QuickTime Player")
    args = parser.parse_args(argv)
    if not 0 < args.video_speed <= 1:  # reject before any download
        parser.error('--video-speed must be above 0 and at most 1')
    try:
        capture = args.local.resolve() if args.local else download(
            args.host, args.capture, ROOT / "build/trajectory-captures", args.remote_root)
        process(capture, ROOT / "videos/hardware_runs", args.open, video_speed=args.video_speed)
    except (OSError, ValueError, KeyError, ImportError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Benchmark import failed: {error}\n")


if __name__ == "__main__":  # run as a script
    main()

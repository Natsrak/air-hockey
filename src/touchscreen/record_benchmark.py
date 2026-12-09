"""Record a trajectory benchmark on the Jetson."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from uuid import uuid4


DEFAULT_ROOT = Path.home() / "benchmark-captures"
DURATION = 30


def record(launcher, model, root, seconds):
    """Run a traced, video-recorded RL session; mark the capture complete; return exit code."""
    root.mkdir(parents=True, exist_ok=True)
    name = datetime.now(timezone.utc).strftime("trajectory-capture.%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]
    capture = root / name
    capture.mkdir(mode=0o700)
    print(json.dumps(dict(event="benchmark_started", capture=name)), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", CONTROLLER="rl", MODEL=str(model))
    command = ["bash", str(launcher), "--trigger-mode", "continuous", "--clamp-to-workspace",
               "--seconds", str(seconds), "--trace-trajectories", "--log", str(capture / "trajectory.jsonl"),
               "--record-video", str(capture / "rink-video")]
    child = None
    stop_requested = False

    def stop(signum, frame):
        """Signal handler: forward a stop to the running session as SIGINT."""
        nonlocal stop_requested
        stop_requested = True
        if child is not None and child.poll() is None:  # session still running
            child.send_signal(signal.SIGINT)

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        if stop_requested:  # stopped before launch
            return 130
        child = subprocess.Popen(command, cwd=str(launcher.parent), env=env, start_new_session=True)
        if stop_requested:  # stop arrived while launching
            stop(None, None)
        code = child.wait()
    finally:
        for sig, handler in previous.items():  # restore original handlers
            signal.signal(sig, handler)
    if code not in (0, 130):  # session failed (130 = interrupted)
        return code
    log = capture / "trajectory.jsonl"
    if not log.is_file():  # session never wrote its log
        return code or 1
    with log.open() as source:
        events = [json.loads(line) for line in source]
    status = next((e for e in reversed(events) if e["event"] == "trajectory_video_finished"), {})
    terminal = "interrupted" if code == 130 else "session_complete"
    if any(e["event"] in ("stop_failed", "session_failed") for e in events):  # logged failure
        return 1
    if not events or events[-1]["event"] != terminal:  # log ended unexpectedly
        return code or 1
    # Video incomplete: an early stop with no frames is fine, otherwise an error.
    if not status.get("written_frames") or status.get("pending_frames") or status.get("error"):
        if code == 130 and not status.get("written_frames") and not status.get("error"):
            return code
        raise ValueError("The camera recorder did not finish. Capture kept for diagnosis")
    meta = json.loads((capture / "rink-video" / "metadata.json").read_text())
    completion = dict(version=1, capture_id=meta["capture_id"], completed_at=datetime.now(timezone.utc).isoformat(),
                      stopped_early=code == 130, written_frames=status["written_frames"])
    pending = capture / ".complete.tmp"
    pending.write_text(json.dumps(completion) + "\n")
    pending.replace(capture / "complete.json")
    print(json.dumps(dict(event="benchmark_saved", capture=name)), flush=True)
    return 0


def main(argv=None):
    """Parse arguments and record one capture; report failures as a JSON event."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launcher", type=Path, required=True)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--seconds", type=float, default=DURATION)
    args = parser.parse_args(argv)
    if not math.isfinite(args.seconds) or args.seconds <= 0:  # reject bad durations
        parser.error("--seconds must be positive and finite")
    try:
        return record(args.launcher.resolve(), args.model.resolve(),
                      args.root.expanduser().resolve(), args.seconds)
    except (OSError, ValueError, KeyError) as error:
        print(json.dumps(dict(event="session_failed", reason=str(error))), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":  # run as a script
    sys.exit(main())

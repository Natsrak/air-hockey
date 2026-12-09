"""Preview or run one slow, fixed-Y goal-mouth sweep on an idle, homed Pico."""

import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "refactor-movement"))

import movement
from transport import LIMIT_RECOVERY_MODES

PEAK_SPEED_MM_S = 60


def read_workspace(client):
    """Read the Pico's soft-wall workspace in mm after checking its firmware safety features."""
    # Retry the read-only CONFIG query up to three times
    for attempt in range(3):
        try:
            config = movement.query(client, "CONFIG", "CONFIG")
            break
        except TimeoutError as error:
            if attempt == 2:  # out of retries
                raise RuntimeError(f"CONFIG failed after three read-only requests: {error}") from error
            print(f"CONFIG reply missed. Retrying read-only query ({attempt + 2}/3).", flush=True)
    # Require homing, the limit-switch interrupt and limit safety revision 2+
    if (config.get("firmware") != "gantry" or config.get("homing_enabled") is not True
            or config.get("limit_interrupt") is not True
            or config.get("limit_recovery") not in LIMIT_RECOVERY_MODES
            or config.get("limit_safety_revision", 0) < 2):
        raise RuntimeError("Expected the refactored gantry firmware with limit safety revision 2")
    workspace = {}
    # Each axis needs finite, ordered soft-wall bounds
    for axis in "xy":
        low, high = (config.get(f"{axis}_{edge}") for edge in ("min", "max"))
        if not all(type(value) in (int, float) and math.isfinite(value)  # bad bounds
                   for value in (low, high)) or high <= low:
            raise RuntimeError(f"Invalid Pico {axis.upper()} workspace: {low}, {high}")
        workspace.update({axis + "min": low, axis + "max": high})
    client.safety_verified = True
    return workspace


def move(client, workspace, start, target):
    """Send one rest-to-rest MOVE, wait for DONE, and check the Pico stopped within 0.5 mm."""
    distance = math.hypot(target[0] - start[0], target[1] - start[1])
    # The peak speed of a rest-to-rest cubic is 1.5 times its average speed.
    duration_ms = max(500, math.ceil(1500 * distance / PEAK_SPEED_MM_S))
    ident = client.next_id
    client.next_id += 1
    movement.send(client.ser, dict(id=ident, cmd="MOVE", x_mm=target[0], y_mm=target[1],
                                   t_ms=duration_ms, v_mm_ms=0))
    client.wait_for_status(ident, "ACCEPTED", client.query_timeout)
    client.wait_for_status(ident, "DONE", duration_ms / 1000 + client.query_timeout)
    state = movement.idle_state(client, workspace)
    actual = (state["x_mm"], state["y_mm"])
    # Fail if either axis missed the target by more than 0.5 mm
    if any(abs(value - expected) > .5 for value, expected in zip(actual, target)):
        raise RuntimeError(f"Pico ended at {actual} mm, expected {target} mm")
    return actual


def main():
    """Validate the sweep against the Pico workspace, then preview or run it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="auto", help="Pico serial path or auto")
    parser.add_argument("--y-mm", type=float, required=True, help="Measured safe sweep Y")
    parser.add_argument("--from-x-mm", type=float, default=250)
    parser.add_argument("--to-x-mm", type=float, default=410)
    parser.add_argument("--execute", action="store_true", help="Send MOVE commands after preflight")
    args = parser.parse_args()
    start = (args.from_x_mm, args.y_mm)
    end = (args.to_x_mm, args.y_mm)
    # Sweep needs finite coordinates and two distinct X endpoints
    if not all(math.isfinite(value) for value in (*start, args.to_x_mm)) or start == end:
        parser.error("Sweep coordinates must be finite and the X endpoints must differ")

    client = None
    motion_requested = False
    try:
        settings = movement.load_settings()
        settings["port"] = movement.pico_port() if args.port == "auto" else args.port
        if settings["port"] is None:  # auto-detect found no Pico
            raise RuntimeError("No gantry Pico found. Specify its USB serial path with --port.")
        client = movement.connect(settings)
        workspace = read_workspace(client)
        state = movement.idle_state(client, workspace)
        current = (state["x_mm"], state["y_mm"])
        # Both sweep endpoints must lie inside the Pico's soft walls
        for target in (start, end):
            for axis, value in zip("xy", target):  # check X and Y
                if not workspace[axis + "min"] <= value <= workspace[axis + "max"]:
                    raise ValueError(f"Target {target} is outside the reported Pico {axis.upper()} bounds")
        print(f"Pico {settings['port']} workspace (mm): {workspace}", flush=True)
        print(f"Plan (mm): {current} → {start} → {end}; peak {PEAK_SPEED_MM_S} mm/s", flush=True)
        if not args.execute:  # dry run: report the plan without moving
            print("Preview only. Add --execute to move.", flush=True)
            return 0

        motion_requested = True
        if current != start:  # stage at the sweep start first
            current = move(client, workspace, current, start)
        print(f"Staged at {current} mm. Starting X sweep.", flush=True)
        actual = move(client, workspace, current, end)
        motion_requested = False
        print(f"Sweep complete. Mallet stopped at {actual} mm.", flush=True)
        return 0
    except KeyboardInterrupt:
        print("Sweep interrupted.", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Sweep stopped: {error}", file=sys.stderr)
        return 1
    finally:
        # Stop any unfinished sweep, then close the port
        if client is not None:
            try:
                if motion_requested:  # a MOVE may still be running
                    movement.stop_game_motion(client)
            except (OSError, RuntimeError) as error:
                print(f"Could not confirm STOP: {error}", file=sys.stderr)
            finally:
                client.close()


if __name__ == "__main__":  # command-line entry point
    sys.exit(main())

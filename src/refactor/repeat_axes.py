"""Repeat back-and-forth moves or squares using the gantry JSON protocol."""

import argparse
from datetime import datetime
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "refactor-movement"))
sys.path.insert(0, str(ROOT / "refactor-homing"))

import homing
import movement


def log(message):
    """Print a message with a local timestamp."""
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"[{now}] {message}", flush=True)


def endpoints(state, workspace, axes, distance_mm):
    """Return the start and one stroke target per axis, in meters, inside the workspace."""
    start_mm = [state["x_mm"], state["y_mm"]]
    result = {}
    for axis in axes:  # one stroke target per axis
        index = "xy".index(axis)
        target = start_mm.copy()
        position = start_mm[index]
        # Stroke toward +, else toward -, else there is no room
        if position + distance_mm <= workspace[axis + "max"]:
            target[index] += distance_mm
        elif position - distance_mm >= workspace[axis + "min"]:
            target[index] -= distance_mm
        else:
            raise ValueError(f"{distance_mm:g} mm of {axis.upper()} travel is unavailable from {position:g} mm")
        result[axis] = [value / 1000 for value in target]
    return [value / 1000 for value in start_mm], result


def main():
    """Home if needed, then repeat the chosen strokes or squares until Ctrl+C."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="auto", help="Pico serial path or auto (default)")
    pattern = parser.add_mutually_exclusive_group()
    pattern.add_argument("--axis", choices=("x", "y", "both"), default="both")
    pattern.add_argument("--square", action="store_true", help="repeat four-leg squares")
    parser.add_argument("--mm", type=float, default=20, help="stroke or square side in mm (default 20)")
    args = parser.parse_args()
    if not math.isfinite(args.mm) or args.mm <= 0:  # stroke length must be usable
        parser.error("--mm must be finite and positive")

    client = None
    motion_started = False
    try:
        settings = movement.load_settings()
        settings["port"] = movement.pico_port() if args.port == "auto" else args.port
        if settings["port"] is None:  # auto found no Pico
            raise RuntimeError("No Pico USB serial device found")
        client = movement.connect(settings)
        log(f"Connected to {settings['port']}")
        movement.disable_stream(client)
        config, workspace = movement.configuration(client, settings)
        home_settings = homing.load_settings()
        homing.verify_config(config, home_settings)
        state = movement.query(client, "STATE", "state")
        if state.get("homed") is not True:  # home first, else require idle
            log("Homing")
            motion_started = True
            state = homing.home(client, workspace, home_settings)
        else:
            state = movement.idle_state(client, workspace)
        axes = "xy" if args.axis == "both" else args.axis
        start, targets = endpoints(state, workspace, axes, args.mm)
        if args.square:  # one four-leg route, else a stroke per axis
            opposite = [targets["x"][0], targets["y"][1]]
            routes = [("square", [targets["x"], opposite, targets["y"], start])]
        else:
            routes = [(axis.upper(), [targets[axis], start]) for axis in axes]

        name = "square" if args.square else args.axis.upper()
        log(f"Starting {args.mm:g} mm {name} repeat. Ctrl+C to stop.")
        cycle = 0
        motion_started = True
        while True:  # repeat until Ctrl+C or a fault
            cycle += 1
            for name, route in routes:  # each route in turn
                for target in route:  # each leg, checked on arrival
                    state = movement.move(client, target, workspace, settings["park_timeout_s"])
                log(f"Cycle {cycle} {name} complete; Pico uptime {state.get('t_ms')} ms")
    except KeyboardInterrupt:
        log("Stopped by operator")
        if motion_started:  # operator abort overrides recovery
            stop(client, force=True)
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        log(f"Test stopped: {error}")
        if motion_started:  # leave any firmware recovery running
            stop(client, force=False)
        return 1
    finally:
        if client is not None:  # connected before the failure
            client.close()


def stop(client, *, force):
    """Send STOP, logging rather than raising if it fails."""
    try:
        client.stop(force=force)
    except (OSError, RuntimeError) as error:
        log(f"Could not send STOP: {error}")


if __name__ == "__main__":  # command-line entry point
    sys.exit(main())

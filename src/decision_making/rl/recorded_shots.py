# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Load recorded benchmark states for seeded, single-shot defense drills."""
import argparse
import json
from pathlib import Path

import numpy as np


STATE_FIELDS = ("puck_position", "puck_velocity", "mallet_position", "mallet_velocity")


def read_episodes(paths):
    """Load confirmed recorded shots from JSONL files, keyed capture/shot ID."""
    episodes = {}
    # Merge shots from every dataset file.
    for path in paths:
        with Path(path).open() as source:
            for line_number, line in enumerate(source, 1):  # One JSON shot per line.
                try:
                    entry = json.loads(line)
                    # Validate each record; any failure names the file and line.
                    if entry["version"] != 1 or entry["status"] != "confirmed" or not entry["evidence"]:
                        raise ValueError("Expected a confirmed version 1 episode")
                    key = f"{entry['capture_id']}/{entry['id']}"
                    state = {field: np.asarray(entry[field], dtype=float) for field in STATE_FIELDS}
                    if any(pair.shape != (2,) or not np.isfinite(pair).all() for pair in state.values()):
                        raise ValueError("Expected finite XY state pairs")
                    if key in episodes:
                        raise ValueError(f"Duplicate episode {key}")
                    episodes[key] = state
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error
    # An empty dataset would make drills impossible.
    if not episodes:
        raise ValueError("The recorded-shot dataset has no confirmed episodes")
    return episodes


def evaluation_options(episodes, count):
    """Return reset options cycling through the shots in sorted order."""
    keys = tuple(sorted(episodes))
    return [dict(recorded_shot_id=keys[index % len(keys)]) for index in range(count)]


def main():
    """Replay one recorded shot and print the outcome as JSON."""
    from .train_ppo import load_config, make_env
    parser = argparse.ArgumentParser(description="Replay one recorded shot with the mallet holding its initial target")
    parser.add_argument("config", type=Path)
    parser.add_argument("--episode", help="capture ID and shot ID joined by a slash")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    env = make_env(load_config(args.config))
    try:
        # Replay needs a config with a recorded-shot dataset.
        if not env.recorded_shots:
            parser.error("This config has no recorded shots")
        options = {"recorded_shot_id": args.episode} if args.episode else None
        env.reset(seed=args.seed, options=options)
        done = False
        # Step with no new target until a goal or timeout.
        while not done:
            _, _, goal, timeout, info = env._step_target(None)
            done = goal or timeout
        print(json.dumps({key: info[key] for key in ("recorded_shot_id", "goals_conceded",
                                                    "goals_scored", "elapsed_seconds", "contacted")}))
    finally:
        env.close()


# Run as a script.
if __name__ == "__main__":
    main()

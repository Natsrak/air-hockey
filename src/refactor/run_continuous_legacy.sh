#!/usr/bin/env bash
# Edit these values on the Jetson, then run: bash run_continuous.sh
set -euo pipefail

CONTROLLER="${CONTROLLER:-rl}"
MODEL="${MODEL:-$HOME/models/xy_i05_seed202.npz}"
PORT="auto"  # Or set /dev/ttyACM1 or the Pico's /dev/serial/by-id/... path.
CAMERA="/dev/video0"
# Blank uses refactor-intercept/settings.json. Set either for a launcher override.
TRIGGER_MODE=""  # crossing, approach (no trigger crossing), or visible
TRIGGER_Y_MM=""
GOAL_DIRECTED_SPEED_M_S=""  # Blank uses JSON. Set 0.2 to aim at goal, or 0 to disable.
CAMERA_INTERCEPT_TIMING=""  # Blank uses JSON. Set true for the crossing-mode experiment.
SECONDS_TO_RUN="0"  # 0 runs until Ctrl+C.
CLAMP_TO_WORKSPACE="false"
PREVIEW="false"
PRINT_DECISIONS="false"
PADDLE_ONLY="true"  # Show paddle updates, READY, and faults. False restores routine output.

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Older Jetson installs may retain a settings block without newer variables.
: "${CONTROLLER:=rl}" "${MODEL:=$HOME/models/xy_i05_seed202.npz}"
: "${PORT=auto}" "${CAMERA=/dev/video0}" "${SECONDS_TO_RUN=0}"
: "${TRIGGER_MODE=}" "${TRIGGER_Y_MM=}" "${GOAL_DIRECTED_SPEED_M_S=}" "${CAMERA_INTERCEPT_TIMING=}"
: "${CLAMP_TO_WORKSPACE=false}" "${PREVIEW=false}" "${PRINT_DECISIONS=false}" "${PADDLE_ONLY=true}"

# Build the controller arguments: RL model or deterministic planner
case "$CONTROLLER" in
    rl)
        # Resolve a relative model path against this script's folder
        if [[ "$MODEL" != /* ]]; then
            MODEL="$root/$MODEL"
        fi
        selection=(--controller rl "$MODEL")
        ;;
    deterministic)
        selection=(--controller deterministic)
        # Optional planner config override
        if [[ -n "${DETERMINISTIC_CONFIG:-}" ]]; then
            selection+=(--deterministic-config "$DETERMINISTIC_CONFIG")
        fi
        ;;
    *) printf 'CONTROLLER must be rl or deterministic.\n' >&2; exit 2 ;;
esac

options=(--seconds "$SECONDS_TO_RUN"
    --port "$PORT" --source "$CAMERA")
# Pass only the overrides that are set; blank values defer to JSON
if [[ -n "$TRIGGER_MODE" ]]; then
    options+=(--trigger-mode "$TRIGGER_MODE")
fi
if [[ -n "$TRIGGER_Y_MM" ]]; then
    options+=(--trigger-y-mm "$TRIGGER_Y_MM")
fi
# Goal aiming applies only to the RL controller
if [[ "$CONTROLLER" == rl && -n "$GOAL_DIRECTED_SPEED_M_S" ]]; then
    options+=(--goal-directed-speed-m-s "$GOAL_DIRECTED_SPEED_M_S")
fi
# RL only: map the camera timing setting to its flag
if [[ "$CONTROLLER" == rl ]]; then
    case "$CAMERA_INTERCEPT_TIMING" in
        '') ;;
        true) options+=(--camera-intercept-timing) ;;
        false) options+=(--no-camera-intercept-timing) ;;
        *) printf 'Set CAMERA_INTERCEPT_TIMING to true, false, or blank.\n' >&2; exit 2 ;;
    esac
fi

# "validate" first: check JSON and model without opening devices
if [[ "${1:-}" == validate ]]; then
    options+=(--validate)
    shift
fi

# Add each boolean flag unless the command line already sets it
for setting in "$CLAMP_TO_WORKSPACE:clamp-to-workspace" "$PREVIEW:preview" \
    "$PRINT_DECISIONS:print-decisions" "$PADDLE_ONLY:paddle-only" true:execute true:continuous; do
    flag="${setting#*:}"
    # Skip this flag if the caller passed --flag or --no-flag
    for argument in "$@"; do
        if [[ "$argument" == "--$flag" || "$argument" == "--no-$flag" ]]; then
            continue 2
        fi
    done
    # true adds --flag, false adds --no-flag
    case "${setting%%:*}" in
        true) options+=("--$flag") ;;
        false) options+=("--no-$flag") ;;
        *) printf 'Set %s to true or false in the launcher.\n' "$flag" >&2; exit 2 ;;
    esac
done

exec python3 "$root/refactor-intercept/intercept.py" "${selection[@]}" "${options[@]}" "$@"

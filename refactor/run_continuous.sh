#!/usr/bin/env bash
# Edit these values on the Jetson, then run: bash run_continuous.sh
set -euo pipefail

MODEL="${MODEL:-$HOME/models/xy_i05_seed202.npz}"
PORT="auto"  # Or set /dev/ttyACM1 or the Pico's /dev/serial/by-id/... path.
CAMERA="/dev/video0"
# Blank uses refactor-intercept/settings.json. Set either for a launcher override.
TRIGGER_MODE=""  # crossing, approach (no trigger crossing), or visible
TRIGGER_Y_MM=""
SECONDS_TO_RUN="0"  # 0 runs until Ctrl+C.
CLAMP_TO_WORKSPACE="false"
PREVIEW="false"
PRINT_DECISIONS="false"
PADDLE_ONLY="true"  # Show paddle updates, READY, and faults. False restores routine output.

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$MODEL" != /* ]]; then
    MODEL="$root/$MODEL"
fi

options=(--execute --continuous --seconds "$SECONDS_TO_RUN"
    --port "$PORT" --source "$CAMERA")
if [[ -n "$TRIGGER_MODE" ]]; then
    options+=(--trigger-mode "$TRIGGER_MODE")
fi
if [[ -n "$TRIGGER_Y_MM" ]]; then
    options+=(--trigger-y-mm "$TRIGGER_Y_MM")
fi

case "${1:-}" in
    '') ;;
    validate) options+=(--validate) ;;
    *) printf 'Usage: bash %s [validate]\n' "$0" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    printf 'Usage: bash %s [validate]\n' "$0" >&2
    exit 2
fi

for setting in "$CLAMP_TO_WORKSPACE:clamp-to-workspace" "$PREVIEW:preview" \
    "$PRINT_DECISIONS:print-decisions" "$PADDLE_ONLY:paddle-only"; do
    flag="${setting#*:}"
    case "${setting%%:*}" in
        true) options+=("--$flag") ;;
        false) options+=("--no-$flag") ;;
        *) printf 'Set %s to true or false in the launcher.\n' "$flag" >&2; exit 2 ;;
    esac
done

exec python3 "$root/refactor-intercept/intercept.py" "$MODEL" "${options[@]}"

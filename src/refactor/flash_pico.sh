#!/usr/bin/env bash
set -euo pipefail

PORT="auto"  # For multiple Picos, use the gantry Pico's /dev/serial/by-id/ path.
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
image="$root/gantry.ino.uf2"

# The prebuilt firmware must sit beside this script
if [[ ! -r "$image" ]]; then
    printf 'Missing firmware image. Copy gantry.ino.uf2 beside this script.\n' >&2
    exit 1
fi

printf 'Stop the RL runner. Turn OFF motor power and leave Pico USB connected.\n'
# Flash only after the operator confirms the 36 V supply is off
if ! read -r -p 'Type yes to flash the Pico: ' answer || [[ "$answer" != yes ]]; then
    printf 'Flash cancelled.\n'
    exit 1
fi

exec python3 "$root/refactor-movement/movement.py" flash \
    --motor-power-off --port "$PORT" --uf2 "$image"

#!/usr/bin/env bash
set -euo pipefail
hardware_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$hardware_dir/../.." && pwd)"
if [[ $# -eq 0 || "$1" == --help || "$1" == -h ]]; then
    echo "Usage: bash $0 MODEL.npz [run_policy.py options]"
    echo "Bare model filenames are resolved under $hardware_dir/models and $hardware_dir/models/bad."
    if [[ $# -eq 0 ]]; then exit 2; else exit 0; fi
fi
model="$1"
shift
case "$model" in
    /*) ;;
    */*) model="$PWD/$model" ;;
    *)
        model="$hardware_dir/models/$model"
        if [[ ! -f "$model" ]]; then
            model="$hardware_dir/models/bad/${model##*/}"
        fi
        ;;
esac
if [[ "$model" != *.npz || ! -f "$model" ]]; then
    echo "Expected an existing exported .npz policy: $model" >&2
    exit 2
fi
exec python3 "$hardware_dir/run_policy.py" "$model" \
    --execute --continuous --seconds 0 --port /dev/ttyACM0 \
    --source /dev/video0 --config "$root/puckIntercept/jetson_camera.json" "$@"

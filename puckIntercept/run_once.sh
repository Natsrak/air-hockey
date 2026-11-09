#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 puckIntercept/intercept.py --execute --port /dev/ttyACM0 --source /dev/video0 --config puckIntercept/jetson_camera.json --seconds 120 "$@"

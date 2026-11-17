#!/usr/bin/env bash
# Run on the cluster after setup_hardware.sh ... --reuse-resources.
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
name="${repo##*/}"
automation_dir="${CAMPAIGN_AUTOMATION_DIR:-/usr/project/xtmp/kdb98/campaign_automation}"
email="${CAMPAIGN_EMAIL:-kdb98@duke.edu}"
root="$repo/decision_making/runs/${name}_campaign"
if [[ ! -f "$root/campaign.json" ]]; then
    echo "Prepare the campaign with setup_hardware.sh --reuse-resources first." >&2
    exit 1
fi
cd "$automation_dir"
exec python3 controller.py start --name "$name" --repo "$repo" --root "$root" --email "$email"

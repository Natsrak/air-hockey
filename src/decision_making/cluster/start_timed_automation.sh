#!/usr/bin/env bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
# Run on the cluster after setup_hardware.sh ... --reuse-resources.
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
name="${repo##*/}"
# Without explicit settings, read the automation directory and email from the cluster account
if [[ -z "${CAMPAIGN_AUTOMATION_DIR:-}" || -z "${CAMPAIGN_EMAIL:-}" ]]; then
    source "$repo/decision_making/cluster/cluster_account.sh"
    cluster_account "${NETID:-}" || exit $?
fi
automation_dir="${CAMPAIGN_AUTOMATION_DIR:-$cluster_scratch/campaign_automation}"
email="${CAMPAIGN_EMAIL:-$cluster_email}"
root="$repo/decision_making/runs/${name}_campaign"
# The campaign must already be prepared
if [[ ! -f "$root/campaign.json" ]]; then
    echo "Prepare the campaign with setup_hardware.sh --reuse-resources first." >&2
    exit 1
fi
# The automation controller must be installed
if [[ ! -f "$automation_dir/controller.py" ]]; then
    echo "Install controller.py in $automation_dir or set CAMPAIGN_AUTOMATION_DIR. See decision_making/cluster/README.md." >&2
    exit 1
fi
cd "$automation_dir"
exec python3 controller.py start --name "$name" --repo "$repo" --root "$root" --email "$email"

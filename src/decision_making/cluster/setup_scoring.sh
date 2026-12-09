#!/bin/bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
# Prepare a NEW remote checkout and all four workflows; never submits jobs.
set -euo pipefail
# Print the command-line usage and exit
usage() {
  echo 'Usage: bash decision_making/cluster/setup_scoring.sh {NETID|--|--netid NETID --} NEW_CHECKOUT ABSOLUTE_SOURCE_CAMPAIGN_ROOT' >&2
  exit 2
}
source "$(dirname "${BASH_SOURCE[0]}")/cluster_account.sh"
cluster_setup_args "$@" || usage
set -- "${cluster_args[@]}"
# Expect a safe checkout name and an absolute source campaign path
[[ $# == 2 && "$1" =~ ^[a-zA-Z0-9_-]+$ && "$2" =~ ^/[a-zA-Z0-9_./-]+$ ]] || usage
remote="$cluster_scratch/ECE459/$1"
source_campaign="$2"
host="$cluster_host"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# Create the checkout only if the source campaign exists and the directory is new
ssh "$host" "test -f '$source_campaign/campaign.json' && mkdir '$remote'"
bash "$repo/decision_making/cluster/upload.sh" "$host" "$remote"
ssh "$host" "mkdir -p '$remote/tools/campaign_automation'"
rsync -av --exclude='__pycache__' "$repo/tools/campaign_automation/" "$host:$remote/tools/campaign_automation/"
ssh "$host" "bash -s -- '$remote' '$source_campaign'" <<'REMOTE'
set -euo pipefail
cd "$1"
python3 -m venv .venv
.venv/bin/python -m pip install -r decision_making/cluster/requirements.txt
.venv/bin/python -m decision_making.cluster.scoring_campaigns generate \
  --source-root "$2" --output-dir "$PWD/decision_making/runs/scoring_comparison"
printf '\nPrepared all four campaigns. No jobs submitted.\n'
REMOTE

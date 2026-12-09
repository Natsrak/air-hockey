#!/bin/bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
# Run from the local repo: bash decision_making/cluster/setup_hardware.sh -- hardware_v1
set -euo pipefail

# Print the command-line usage to stderr
usage() { echo "Usage: bash decision_making/cluster/setup_hardware.sh {NETID|--|--netid NETID --} NEW_DIR [CONFIG_DIR [--reuse-resources]]" >&2; }
source "$(dirname "${BASH_SOURCE[0]}")/cluster_account.sh"
cluster_setup_args "$@" || { usage; exit 2; }
set -- "${cluster_args[@]}"
# Expect NEW_DIR plus an optional config directory and reuse flag
[[ $# -ge 1 && $# -le 3 ]] || { usage; exit 2; }
name="$1"
# Directory names are restricted so remote paths can be single-quoted safely
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]] || {
    echo 'NEW_DIR must contain only letters, digits, underscores, or hyphens.' >&2
    exit 2
}

cluster="$cluster_host"
remote="$cluster_scratch/ECE459/$name"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
config_dir="${2:-$root/decision_making/runs/hardware_config}"
setup_mode=legacy
# A config directory selects benchmark setup; --reuse-resources selects reuse
[[ $# -ge 2 ]] && setup_mode=benchmark
if [[ $# == 3 ]]; then
    [[ "$3" == --reuse-resources ]] || { usage; exit 2; }
    setup_mode=reuse
fi
campaign_name=hardware_campaign
# Reused resources get a campaign named after the checkout
[[ "$setup_mode" == reuse ]] && campaign_name="${name}_campaign"
# Require local ssh and rsync
for command in ssh rsync; do
    command -v "$command" >/dev/null || { echo "Missing command: $command" >&2; exit 1; }
done
# Require the sources that will be uploaded
for file in cluster/upload.sh cluster/requirements.txt cluster/campaign.py; do
    [[ -f "$root/decision_making/$file" ]] || { echo "Missing source: $file" >&2; exit 1; }
done
# Require every campaign and smoke-test config
for file in campaign.json interception.json return.json interception_smoke.json return_smoke.json; do
    [[ -f "$config_dir/$file" ]] || { echo "Missing configuration: $config_dir/$file" >&2; exit 1; }
done

# Atomic mkdir refuses existing directories, including concurrent setup attempts.
# Arguments are restricted above, so these single-quoted remote paths are safe.
echo "Creating new checkout: $cluster:$remote"
ssh "$cluster" "bash -s -- '$remote'" <<'REMOTE'
set -euo pipefail
command -v rsync >/dev/null || { echo 'Remote rsync is missing.' >&2; exit 1; }
python3 -c 'import sys, venv; assert sys.version_info >= (3, 10), "Python 3.10+ is required"' || {
    echo 'Load a suitable Python module for noninteractive SSH sessions, then retry.' >&2
    exit 1
}
mkdir -- "$1" || {
    echo "Cannot create $1. Destination must be new and its parent writable; nothing was overwritten." >&2
    exit 1
}
REMOTE

trap 'echo "Setup failed. Retained $cluster:$remote for inspection. Use a fresh NEW_DIR for another attempt; no jobs were submitted." >&2' ERR
bash "$root/decision_making/cluster/upload.sh" "$cluster" "$remote"
ssh "$cluster" "mkdir -p '$remote/decision_making/runs/hardware_config'"
rsync -av "$config_dir/" "$cluster:$remote/decision_making/runs/hardware_config/"

ssh "$cluster" "bash -s -- '$remote' '$setup_mode'" <<'REMOTE'
set -euo pipefail
cd "$1"
python3 -m venv .venv
export REPO_ROOT="$PWD"
export PYTHON="$PWD/.venv/bin/python"
"$PYTHON" -m pip install -r decision_making/cluster/requirements.txt
if [[ "$2" == benchmark ]]; then
    echo "Benchmark setup complete; campaign has not been frozen."
    exit 0
fi
if [[ "$2" == legacy ]]; then
"$PYTHON" - <<'PY'
import json
from pathlib import Path

path = Path('decision_making/runs/hardware_config/campaign.json')
config = json.loads(path.read_text())
config['slurm']['concurrency'] = 9
path.write_text(json.dumps(config, indent=2) + '\n')
print('Campaign SLURM settings:', json.dumps(config['slurm']))
PY
fi
campaign_root="$PWD/decision_making/runs/hardware_campaign"
if [[ "$2" == reuse ]]; then
    campaign_root="$PWD/decision_making/runs/${1##*/}_campaign"
fi
echo 'Preparing pilot (no jobs will be submitted):'
"$PYTHON" -m decision_making.cluster.campaign prepare \
    --config decision_making/runs/hardware_config/campaign.json \
    --root "$campaign_root" --stage pilot
REMOTE

# Benchmark setup prints benchmark instructions instead of pilot instructions
if [[ "$setup_mode" == benchmark ]]; then
cat <<EOF
Setup complete; no jobs submitted and campaign not frozen.
ssh $cluster
cd $remote
export PYTHON="\$PWD/.venv/bin/python"

Benchmark each allocation (1 is the serial reference):
for CPUS in 1 2 4 8; do
  sbatch --job-name=$name-bench-\$CPUS -p compsci --cpus-per-task=\$CPUS --mem=8G --time=02:00:00 \
    decision_making/cluster/benchmark_velocity.sbatch \$CPUS
 done

After ALL benchmarks finish:
"\$PYTHON" -m decision_making.cluster.benchmark_velocity \
  --config-dir decision_making/runs/hardware_config \
  --select decision_making/runs/velocity_benchmark_{1,2,4,8}/benchmark.json \
  --output decision_making/runs/xy_velocity_v1_selected.json
"\$PYTHON" -m decision_making.cluster.campaign prepare \
  --config decision_making/runs/xy_velocity_v1_selected.json \
  --root decision_making/runs/xy_velocity_v1_campaign --stage pilot

Run the printed sbatch command. For each stage use campaign status, collect,
then prepare the next stage with --root decision_making/runs/xy_velocity_v1_campaign.
Stages: pilot, interception-search, interception-confirm, parents, return-search,
return-confirm, pool, test, match-pilot, match-search, match-confirm, match-pool, match-test.
EOF
exit 0
fi

cat <<EOF

Setup complete. To submit the pilot, first open a cluster shell:

ssh $cluster
cd $remote
export REPO_ROOT="\$PWD"
export PYTHON="\$PWD/.venv/bin/python"
export CAMPAIGN_ROOT="\$PWD/decision_making/runs/$campaign_name"

Run the sbatch command printed above in that shell. Then monitor:

"\$PYTHON" -m decision_making.cluster.campaign status --root "\$CAMPAIGN_ROOT"

After both pilot tasks complete:

"\$PYTHON" -m decision_making.cluster.campaign collect --root "\$CAMPAIGN_ROOT" --stage pilot
"\$PYTHON" -m decision_making.cluster.campaign report --root "\$CAMPAIGN_ROOT"

For each subsequent stage, prepare, run its printed sbatch command, wait for
completion, then collect. Do not execute the collection command before completion:

STAGE=interception-search
"\$PYTHON" -m decision_making.cluster.campaign prepare --root "\$CAMPAIGN_ROOT" --stage "\$STAGE"
"\$PYTHON" -m decision_making.cluster.campaign status --root "\$CAMPAIGN_ROOT"
"\$PYTHON" -m decision_making.cluster.campaign collect --root "\$CAMPAIGN_ROOT" --stage "\$STAGE"
"\$PYTHON" -m decision_making.cluster.campaign report --root "\$CAMPAIGN_ROOT"

Stage order: interception-search, interception-confirm, parents, return-search,
return-confirm, pool, test; then, if matches are enabled: match-pilot, match-search,
match-confirm, match-pool, match-test. Inspect each report before continuing.

Keep this checkout unchanged through the final test. For another code revision,
run this setup script on your Mac with a new directory name.
EOF

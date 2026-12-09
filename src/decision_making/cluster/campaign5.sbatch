#!/bin/bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
#SBATCH --job-name=hockey-campaign5
#SBATCH --partition=compsci
#SBATCH --output=campaign5_%j.out
#SBATCH --error=campaign5_%j.err
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
set -euo pipefail
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
source decision_making/cluster/common.sh
stage=${1:?Specify cycle or defense}
case "$stage" in
    cycle|defense) ;;
    *) echo "Expected cycle or defense, got $stage" >&2; exit 2 ;;
esac
shift
srun "$PYTHON" -u -m decision_making.rl.train_campaign5 "$stage" --device "$DEVICE" "$@"

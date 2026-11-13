#!/bin/bash
#SBATCH --job-name=hockey-selfplay
#SBATCH --output=selfplay_%j.out
#SBATCH --error=selfplay_%j.err
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
set -euo pipefail
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
source decision_making/cluster/common.sh
# Explicit extension point, not an implementation of self-play.
: "${SELF_PLAY_MODULE:?Set SELF_PLAY_MODULE after implementing a two-policy trainer; see cluster/README.md}"
srun "$PYTHON" -u -m "$SELF_PLAY_MODULE" --device "$DEVICE" "$@"

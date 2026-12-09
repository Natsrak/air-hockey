#!/bin/bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
#SBATCH --job-name=hockey-selfplay
#SBATCH --partition=compsci
#SBATCH --output=selfplay_%A_%a.out
#SBATCH --error=selfplay_%A_%a.err
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=0-191
set -euo pipefail
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
source decision_making/cluster/common.sh
stage=${1:?Specify baseline, screen, continue, or final}
case "$stage" in
    baseline|screen|continue|final) ;;
    *) echo "Expected baseline, screen, continue, or final, got $stage" >&2; exit 2 ;;
esac
shift
srun "$PYTHON" -u -m decision_making.rl.train_self_play "$stage" --device "$DEVICE" "$@"

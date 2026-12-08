#!/bin/bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
#SBATCH --job-name=hockey-sweep
#SBATCH --output=sweep_%A_%a.out
#SBATCH --error=sweep_%A_%a.err
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --array=0
set -euo pipefail
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
source decision_making/cluster/common.sh
# Require server storage for arrays that may overlap across nodes.
if [[ "${SLURM_ARRAY_TASK_COUNT:-1}" -gt 1 && -z "${OPTUNA_STORAGE_URL:-}" ]]; then
    echo 'Array workers require OPTUNA_STORAGE_URL (PostgreSQL/MySQL). Use --array=0 for a journal worker.' >&2
    exit 2
fi
srun "$PYTHON" -u -m decision_making.cluster.sweep --device "$DEVICE" "$@"

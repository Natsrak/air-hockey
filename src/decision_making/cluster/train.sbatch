#!/bin/bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
#SBATCH --job-name=hockey-train
#SBATCH --output=train_%j.out
#SBATCH --error=train_%j.err
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
set -euo pipefail
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
source decision_making/cluster/common.sh
srun "$PYTHON" -u -m decision_making.rl.train_ppo --device "$DEVICE" "$@"

#!/bin/bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
#SBATCH --job-name=hockey-campaign
#SBATCH --partition=compsci
#SBATCH --output=campaign_%A_%a.out
#SBATCH --error=campaign_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --array=0
set -euo pipefail
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
source decision_making/cluster/common.sh
srun "$PYTHON" -u -m decision_making.cluster.campaign run-task "$@"

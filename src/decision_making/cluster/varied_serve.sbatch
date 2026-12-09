#!/bin/bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
#SBATCH --job-name=varied-serve
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH --output=varied-%x-%A_%a.log
set -euo pipefail
source decision_making/cluster/common.sh
exec "$PYTHON" -u -m decision_making.cluster.varied_serve "$@" "${SLURM_ARRAY_TASK_ID:-0}"

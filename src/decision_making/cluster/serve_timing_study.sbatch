#!/bin/bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
#SBATCH --job-name=serve-timing
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH --output=serve-%A_%a.log
set -euo pipefail
source decision_making/cluster/common.sh
exec "$PYTHON" -u -m decision_making.cluster.serve_timing_study "$@" "${SLURM_ARRAY_TASK_ID:-0}"

#!/bin/bash
#SBATCH --job-name=offset-serve
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH --output=offset-%A_%a.log
set -euo pipefail
source decision_making/cluster/common.sh
exec "$PYTHON" -u -m decision_making.cluster.offset_serve "$@" "${SLURM_ARRAY_TASK_ID:-0}"

#!/bin/bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
#SBATCH --job-name=velocity-benchmark
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
source decision_making/cluster/common.sh
"$PYTHON" -m decision_making.cluster.benchmark_velocity \
    --config-dir decision_making/runs/hardware_config \
    --cpus "$1" --output "decision_making/runs/velocity_benchmark_$1"

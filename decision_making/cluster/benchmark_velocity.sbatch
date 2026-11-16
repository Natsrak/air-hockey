#!/bin/bash
#SBATCH --job-name=velocity-benchmark
set -euo pipefail
source decision_making/cluster/common.sh
"$PYTHON" -m decision_making.cluster.benchmark_velocity \
    --config-dir decision_making/runs/hardware_config \
    --cpus "$1" --output "decision_making/runs/velocity_benchmark_$1"

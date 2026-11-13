#!/bin/bash
# Sourced after changing to the uploaded repository root.
set -euo pipefail
PYTHON="${PYTHON:-$PWD/.venv/bin/python}"
[[ -x "$PYTHON" ]] || { echo "Missing Python executable: $PYTHON" >&2; exit 2; }
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
DEVICE="${DEVICE:-cpu}"

#!/bin/bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
# Sourced after changing to the uploaded repository root.
set -euo pipefail
PYTHON="${PYTHON:-$PWD/.venv/bin/python}"
# Stop early if the repo's virtualenv Python is missing
[[ -x "$PYTHON" ]] || { echo "Missing Python executable: $PYTHON" >&2; exit 2; }
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
DEVICE="${DEVICE:-cpu}"

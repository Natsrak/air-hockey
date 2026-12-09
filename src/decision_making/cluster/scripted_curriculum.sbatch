#!/bin/bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
#SBATCH --partition=compsci
#SBATCH --job-name=hockey-scripted
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the isolated checkout}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
srun "${PYTHON:?Set PYTHON to the cluster runtime}" -u -m \
    "${SCRIPTED_CAMPAIGN_MODULE:-decision_making.rl.train_scripted}" "$@"

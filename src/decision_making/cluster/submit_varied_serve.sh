#!/bin/bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
# Run from the isolated repository snapshot with PYTHON pointing to the cluster runtime.
set -euo pipefail
source_root=$(realpath "$1")
output=$(realpath -m "$2")
mkdir "$output"
batch=decision_making/cluster/varied_serve.sbatch
# Baselines and training both start after prepare; the report waits for both
prep=$(sbatch --parsable --job-name=varied-prep "$batch" prepare "$output" "$source_root")
echo "$prep" > "$output/prepare.job"
baseline=$(sbatch --parsable --job-name=varied-base --kill-on-invalid-dep=yes --dependency="afterok:$prep" --array=0-2 "$batch" baseline "$output" "$source_root")
echo "$baseline" > "$output/baseline.job"
training=$(sbatch --parsable --job-name=varied-train --kill-on-invalid-dep=yes --dependency="afterok:$prep" --array=0-5 "$batch" train "$output" "$source_root")
echo "$training" > "$output/train.job"
report=$(sbatch --parsable --job-name=varied-report --kill-on-invalid-dep=yes --dependency="afterok:$baseline:$training" "$batch" report "$output" "$source_root")
echo "$report" > "$output/report.job"
echo "Prepare $prep, baselines $baseline, training $training, report $report"

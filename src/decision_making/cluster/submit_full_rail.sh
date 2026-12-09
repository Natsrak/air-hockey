#!/bin/bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
# Run calibration and a smoke test before dispatching the full training array.
set -euo pipefail
action=${1:?Expected pilot or train}
output=$(realpath -m "${2:?Specify the run output directory}")
export PYTHON=${PYTHON:?Set PYTHON to the cluster runtime}
export SCRIPTED_CAMPAIGN_MODULE=decision_making.rl.train_full_rail
batch=decision_making/cluster/scripted_curriculum.sbatch
ledger="$output/jobs.tsv"

# Submit one Slurm stage (optionally an array, optionally after a dependency) and log its job ID
submit() {
    local stage=$1 range=$2 dependency=$3
    shift 3
    local log_id=%j returned job
    local args=(--parsable --kill-on-invalid-dep=yes --job-name="full-rail-$stage")
    # Array jobs log per task
    if [[ -n $range ]]; then
        log_id=%A_%a
        args+=(--array="$range")
    fi
    # Start only after the dependency succeeds
    if [[ -n $dependency ]]; then
        args+=(--dependency="afterok:$dependency")
    fi
    args+=(--output="$output/logs/$stage-$log_id.out" --error="$output/logs/$stage-$log_id.err")
    returned=$(sbatch "${args[@]}" "$batch" "$stage" --output "$output" "$@")
    job=${returned%%;*}
    printf '%s\t%s\n' "$stage" "$job" >> "$ledger"
    printf '%s\n' "$job"
}

# pilot: calibrate, freeze and smoke-test, then queue the training dispatch; train: dispatch training once
case "$action" in
    pilot)
        inputs=$(realpath "${3:?Specify the campaign input directory}")
        mkdir "$output"
        mkdir "$output/logs"
        prepare=$(submit prepare '' '' --inputs "$inputs" --no-require-early-bank)
        catalog=$(submit catalog '0-71%16' "$prepare")
        freeze=$(submit freeze '' "$catalog")
        smoke=$(submit smoke '' "$freeze")
        export FULL_RAIL_RUN_OUTPUT="$output"
        returned=$(sbatch --parsable --kill-on-invalid-dep=yes --job-name=full-rail-dispatch \
            --partition=compsci --cpus-per-task=1 --mem=1G --time=00:10:00 \
            --dependency="afterok:$smoke" --chdir="$PWD" --export=ALL \
            --output="$output/logs/dispatch-%j.out" --error="$output/logs/dispatch-%j.err" \
            --wrap='bash decision_making/cluster/submit_full_rail.sh train "$FULL_RAIL_RUN_OUTPUT"')
        printf 'dispatch\t%s\n' "${returned%%;*}" >> "$ledger"
        cat "$ledger"
        ;;
    train)
        exec 9>"$output/dispatch.lock"
        flock -n 9
        "$PYTHON" - "$output" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
if not (json.loads((root / 'manifest.json').read_text())['pilot']['passed']
        and json.loads((root / 'smoke/report.json').read_text())['passed']):
    sys.exit('Full training requires passing calibration and smoke checks.')
PY
        # Refuse to dispatch training twice
        if awk '$1 == "train" {found = 1} END {exit !found}' "$ledger"; then
            printf '%s\n' "Training has already been dispatched for $output" >&2
            exit 1
        fi
        train=$(submit train 0-11 '')
        final=$(submit final 0-15 "$train")
        report=$(submit report '' "$final")
        printf 'Final report job %s\n' "$report"
        ;;
    *) printf '%s\n' 'Expected pilot or train' >&2; exit 2 ;;
esac

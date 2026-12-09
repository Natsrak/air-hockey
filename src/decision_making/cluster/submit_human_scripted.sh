#!/bin/bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
# Submit the pilot first. Submit training only after the frozen pilot passes.
set -euo pipefail
stage=${1:?Usage: submit_human_scripted.sh pilot OUTPUT INPUTS, dispatch OUTPUT, or train OUTPUT}
output=$(realpath -m "${2:?Specify the run output directory}")
export PYTHON=${PYTHON:?Set PYTHON to the cluster runtime}
export SCRIPTED_CAMPAIGN_MODULE=${SCRIPTED_CAMPAIGN_MODULE:-decision_making.rl.train_human_scripted}
batch=decision_making/cluster/scripted_curriculum.sbatch
ledger="$output/jobs.tsv"

# Submit one Slurm stage (optionally an array, optionally after dependencies) and log its job ID
submit() {
    local stage_name=$1 range=$2 dependencies=$3
    shift 3
    local log_id=%j
    local args=(--parsable --kill-on-invalid-dep=yes --job-name="human-$stage_name")
    # Array jobs log per task
    if [[ -n $range ]]; then
        log_id=%A_%a
        args+=(--array="$range")
    fi
    args+=(--output="$output/logs/$stage_name-$log_id.out" --error="$output/logs/$stage_name-$log_id.err")
    # Start only after every dependency succeeds
    if [[ -n $dependencies ]]; then
        args+=(--dependency="afterok:$dependencies")
    fi
    local returned job
    returned=$(sbatch "${args[@]}" "$batch" "$stage_name" --output "$output" "$@") || return
    job=${returned%%;*}
    printf '%s\t%s\n' "$stage_name" "$job" >> "$ledger"
    printf '%s\n' "$job"
}

# Queue the training chain to start after the pilot freeze job, at most once
dispatch() {
    local freeze returned job
    freeze=$(awk '$1 == "freeze" { print $2 }' "$ledger")
    : "${freeze:?No pilot freeze job is recorded}"
    # Refuse a second dispatch
    if awk '$1 == "dispatch" || $1 == "baseline" {found = 1} END {exit !found}' "$ledger"; then
        printf '%s\n' "A training dispatch is already recorded for $output" >&2
        return 1
    fi
    export HUMAN_RUN_OUTPUT="$output"
    returned=$(sbatch --parsable --kill-on-invalid-dep=yes --job-name=human-dispatch \
        --partition=compsci --cpus-per-task=8 --mem=1G --time=00:10:00 \
        --dependency="afterok:$freeze" --chdir="$PWD" --export=ALL \
        --output="$output/logs/dispatch-%j.out" --error="$output/logs/dispatch-%j.err" \
        --wrap='bash decision_making/cluster/submit_human_scripted.sh train "$HUMAN_RUN_OUTPUT"')
    job=${returned%%;*}
    printf '%s\t%s\n' dispatch "$job" >> "$ledger"
    printf 'Training dispatch job %s (after passing pilot job %s)\n' "$job" "$freeze"
}

# pilot submits the pilot then dispatch; dispatch queues training; train submits the training chain
case "$stage" in
    pilot)
        inputs=$(realpath "${3:?Specify the campaign input directory}")
        mkdir "$output"
        mkdir "$output/logs"
        prepare=$(submit prepare '' '' --inputs "$inputs")
        # Jonah's bank campaign has no pace stage and uses different array sizes
        if [[ $SCRIPTED_CAMPAIGN_MODULE == decision_making.rl.train_jonah_banks ]]; then
            catalog=$(submit catalog 0-11 "$prepare")
            feeds=$(submit feeds 0-31 "$prepare")
            freeze=$(submit freeze '' "$catalog:$feeds")
        else
            catalog=$(submit catalog 0-7 "$prepare")
            pace=$(submit pace 0-2 "$prepare")
            feeds=$(submit feeds 0-15 "$prepare")
            freeze=$(submit freeze '' "$catalog:$pace:$feeds")
        fi
        printf 'Pilot report job %s\n' "$freeze"
        dispatch
        ;;
    dispatch) dispatch ;;
    train)
        "$PYTHON" - "$output/manifest.json" <<'PY'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1])
if not path.is_file() or not json.loads(path.read_text())['pilot']['passed']:
    sys.exit('Training requires a passing human opponent pilot.')
PY
        # Refuse to submit the training chain twice
        if awk '$1 == "baseline" {found = 1} END {exit !found}' "$ledger"; then
            printf '%s\n' "The training chain has already been submitted for $output" >&2
            exit 1
        fi
        baseline=$(submit baseline 0-2 '')
        screen=$(submit screen 0-71 "$baseline")
        select=$(submit select '' "$screen")
        confirm=$(submit confirm 0-8 "$select")
        final=$(submit final 0-11 "$confirm")
        report=$(submit report '' "$final")
        printf 'Final report job %s\n' "$report"
        ;;
    *) printf '%s\n' "Expected pilot, dispatch, or train" >&2; exit 2 ;;
esac

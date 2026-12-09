#!/bin/bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
# Submit the matched Task 533 offense pilot from the isolated checkout.
set -euo pipefail
output=$(realpath -m "${1:?Specify a new run output directory}")
inputs=$(realpath "${2:?Specify the staged checkpoint and bank manifest directory}")
export PYTHON=${PYTHON:?Set PYTHON to the cluster runtime}
export SCRIPTED_CAMPAIGN_MODULE=${SCRIPTED_CAMPAIGN_MODULE:-decision_making.rl.train_task533_offense}
batch=decision_making/cluster/scripted_curriculum.sbatch
mkdir "$output"
mkdir "$output/logs"

# Submit one Slurm stage (optionally an array, optionally after a dependency) and log its job ID
submit() {
    local stage=$1 range=$2 dependency=$3
    shift 3
    local log_id=%j result job
    local args=(--parsable --kill-on-invalid-dep=yes --job-name="$job_prefix-$stage")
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
    result=$(sbatch "${args[@]}" "$batch" "$stage" --output "$output" "$@") || return
    job=${result%%;*}
    printf '%s\t%s\n' "$stage" "$job" >> "$output/jobs.tsv"
    printf '%s\n' "$job"
}

# Array sizes and job names for each supported campaign module
case "$SCRIPTED_CAMPAIGN_MODULE" in
    decision_making.rl.train_task533_offense) train_range=0-8; final_range=0-9; job_prefix=offense ;;
    decision_making.rl.train_task533_speed_caps) train_range=0-11; final_range=0-12; job_prefix=speed-cap ;;
    *) printf 'Unsupported campaign module %s\n' "$SCRIPTED_CAMPAIGN_MODULE" >&2; exit 2 ;;
esac
# Chain prepare, train, final and report
prepare=$(submit prepare '' '' --inputs "$inputs")
train=$(submit train "$train_range" "$prepare")
final=$(submit final "$final_range" "$train")
report=$(submit report '' "$final")
printf 'Final report job %s\n' "$report"

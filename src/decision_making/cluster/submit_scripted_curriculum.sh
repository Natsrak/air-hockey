#!/bin/bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
# Submit the full dependency chain from an isolated source snapshot.
set -euo pipefail
output=$(realpath -m "${1:?Usage: bash submit_scripted_curriculum.sh NEW_OUTPUT_DIRECTORY}")
export PYTHON=${PYTHON:?Set PYTHON to the cluster runtime}
mkdir -p "$(dirname "$output")"
mkdir "$output"
mkdir "$output/logs"
batch=decision_making/cluster/scripted_curriculum.sbatch
ledger="$output/jobs.tsv"

# Submit one Slurm stage (optionally an array, optionally after dependencies) and log its job ID
submit() {
    local stage=$1 range=$2 dependencies=$3
    local args=(--parsable --kill-on-invalid-dep=yes --job-name="scripted-$stage"
                --output="$output/logs/$stage-%j.out" --error="$output/logs/$stage-%j.err")
    # Array jobs log per task
    if [[ -n $range ]]; then
        args+=(--array="$range" --output="$output/logs/$stage-%A_%a.out"
              --error="$output/logs/$stage-%A_%a.err")
    fi
    # Start only after every dependency succeeds
    if [[ -n $dependencies ]]; then
        args+=(--dependency="afterok:$dependencies")
    fi
    local result job
    result=$(sbatch "${args[@]}" "$batch" "$stage" --output "$output") || return
    job=${result%%;*}
    printf '%s\t%s\n' "$stage" "$job" >> "$ledger"
    printf '%s\n' "$job"
}

# Chain every stage after the ones it depends on
prepare=$(submit prepare '' '')
pilot=$(submit pilot 0-7 "$prepare")
feeds=$(submit feeds 0-7 "$prepare")
freeze=$(submit freeze '' "$pilot:$feeds")
baseline=$(submit baseline 0-1 "$freeze")
screen=$(submit screen 0-47 "$baseline")
select=$(submit select '' "$screen")
confirm=$(submit confirm 0-5 "$select")
final=$(submit final 0-7 "$confirm")
report=$(submit report '' "$final")
printf 'Final report job %s, manifest of job IDs %s\n' "$report" "$ledger"

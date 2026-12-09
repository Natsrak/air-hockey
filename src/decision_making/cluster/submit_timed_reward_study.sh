#!/bin/bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
# Run from the isolated checkout after the 300-match diagnosis and prepare.
set -euo pipefail
root="${1:?Study directory required}"
test -f "$root/study.json"
mkdir -p "$root/jobs"
# Submit a stage array once, reusing its recorded job ID on reruns
submit() {
    local stage="$1" array="$2" dependency="${3:-}" jobfile="$root/jobs/$1"
    local args=(--parsable --array="$array" --kill-on-invalid-dep=yes)
    # Start only after the dependency succeeds
    if [[ -n "$dependency" ]]; then args+=(--dependency="afterok:$dependency"); fi
    # Submit only if no job ID is recorded yet
    if [[ ! -s "$jobfile" ]]; then
        sbatch "${args[@]}" decision_making/cluster/timed_reward_study.sbatch "$root" "$stage" > "$jobfile"
    fi
    cut -d';' -f1 "$jobfile"
}
# Chain the study stages
train_id=$(submit train 0-11)
screen_id=$(submit screen 0 "$train_id")
sweep_id=$(submit sweep 0-5 "$screen_id")
select_id=$(submit select 0 "$sweep_id")
transfer_id=$(submit transfer 0-5 "$select_id")
submit finish 0 "$transfer_id"

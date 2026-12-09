#!/bin/bash
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
# Run from the isolated evaluation checkout after the source report job finishes.
set -euo pipefail
source_root=$(realpath "$1")
output=$(realpath -m "$2")
report_job=$3
source decision_making/cluster/common.sh
# Require a successful source report before evaluating
test "$(sacct -XnP -j "$report_job" -o State,ExitCode)" = 'COMPLETED|0:0'
test -s "$source_root/report.md"
test -s "$source_root/decision.json"
head -n 7 "$source_root/report.md"
mkdir "$output"
# Record the hash of every parent and final checkpoint
"$PYTHON" - "$source_root" "$output" <<'PY'
from pathlib import Path
import sys
from decision_making.cluster.offset_serve import ARMS, SEEDS, STEPS, digest, load, write
source, output = map(Path, sys.argv[1:])
hashes = {}
for seed in SEEDS:
    m = load(source/'parents'/str(seed)/'manifest.json')
    sha = digest(Path(m['parent']))
    assert sha == m['sha256']
    hashes[f'parent-{seed}'] = sha
    for arm in ARMS:
        path, = (source/arm/str(seed)).glob(f'*/checkpoints/step_{STEPS[-1]:09d}.pt')
        hashes[f'{arm}-{seed}'] = digest(path)
write(output/'checkpoint_hashes.json', hashes)
PY
# Submit prepare, then the evaluation array, then the report, each after the last succeeds
batch=decision_making/cluster/offset_serve.sbatch
prep=$(sbatch --parsable "$batch" prepare "$source_root" "$output")
echo "$prep" > "$output/prepare.job"
evaluation=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="afterok:$prep" --array=0-9 "$batch" evaluate "$source_root" "$output")
echo "$evaluation" > "$output/evaluate.job"
report=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="afterok:$evaluation" "$batch" report "$source_root" "$output")
echo "$report" > "$output/report.job"
echo "Prepare $prep, evaluate $evaluation, report $report"

# Automated scoring comparison: A/B/C/D

Set `NETID` using the [Duke teammate quickstart](README.md#duke-teammate-quickstart) before running the cluster commands.

All four workflows may be registered before the source return checkpoint exists.
There is no later manual launch gate: the controller waits, imports verified
artifacts, and advances each workflow. Completion and actionable stops generate
email with total elapsed wall time since registration (including queue,
dependency, and paused time). Mail acceptance is recorded; check your inbox for
actual delivery. Register once, then do not manually submit its stages.

## Experiment

| Condition | Extra practice | Matches | Opponent inputs |
|---|---|---|---|
| A | Original return bonus, 1M steps | Fixed, 1M steps | None |
| B | Zero return bonus, 1M steps | Fixed, 1M steps | None |
| C | Shares B checkpoint per seed | Difficulty schedule, 1M steps | None |
| D | Shares B checkpoint per seed | Difficulty schedule, 1M steps | Position, valid, age |

Seeds 101/102/103: 18 training jobs, 18M transitions, plus evaluation.
A/B use the same highest-validation return parent after the source pool and test
are collected. No final-test scores select the parent. All final intermediate
actors are retained, even if weak. C/D wait only for B's `bridge-train`, not B's
matches. A/B intermediate evaluations use the same reward for reporting; inspect
goal rates and retained return ability rather than comparing training rewards.

Match speed and acceleration are 50% for the first 25% of transitions, 75% for
the next 25%, then 100%. Changes take effect at a new match, not a goal respawn.
Development and final evaluations always use full opponent strength.

D appends `[opponent_x, opponent_y, valid, age_seconds]` to the twelve existing
inputs. Position is in table-frame meters; gaps hold the last detection. Age is
capped at one second. Before any detection the placeholder is `[0,0,0,1]`.
The four new actor columns start at zero. The schema is `opponent_position_v1`,
independent of action interface versions. Opponent velocity is not exposed.
Provisional sensing uses 5 mm per-axis independent Gaussian noise, 10 mm
per-axis episode bias, and a 1% gap-start probability per visible decision;
gaps last 0.1–0.5 seconds. Serve teleports clear history. The shared encoder is
available for hardware integration; the live opponent tracker is not wired in.

## Prepare a new checkout (laptop)

Use a new checkout name on every source revision. The helper uploads code,
installs dependencies, freezes the four configs, and submits **no jobs**.
From `src/` in the local checkout (Windows: run from Git Bash or WSL):

```bash
source_root="/usr/project/xtmp/$NETID/ECE459/xy_velocity_v2/decision_making/runs/xy_velocity_v2_campaign"
bash decision_making/cluster/setup_scoring.sh -- scoring_comparison_v1 \
  "$source_root"
```

Source selection is explicit. The source campaign must already have its frozen
config, but its pool/checkpoints need not exist yet. Setup refuses existing
output directories. The new controller lives in the new checkout, leaving the
controller code used by older running workflows untouched.

## Register all four (cluster)

Log in. macOS:

```sh
ssh "$NETID@login.cs.duke.edu"
```

Windows (PowerShell):

```powershell
ssh "$env:NETID@login.cs.duke.edu"
```

On the cluster (Linux):

```bash
cd "/usr/project/xtmp/$NETID/ECE459/scoring_comparison_v1"
controller="$PWD/tools/campaign_automation/controller.py"
controller_home=/usr/project/xtmp/$NETID/campaign_automation
comparison="$PWD/decision_making/runs/scoring_comparison"
for condition in A B C D; do
  python3 "$controller" --home "$controller_home" start \
    --name "scoring_v1_$condition" --repo "$PWD" \
    --root "$comparison/$condition" --email "$NETID@duke.edu"
done
python3 "$controller" --home "$controller_home" test-email --name scoring_v1_A
```

The shared controller home makes producer status visible across registrations;
callbacks retain the new controller's absolute path. Do not register these roots
from another controller installation. No extra array concurrency throttle is
added. Pending Slurm jobs are normal. Waiting for artifacts uses one delayed
five-minute callback, with no continuously allocated CPU. On the cluster (Linux):

```bash
python3 "$controller" --home "$controller_home" status --name scoring_v1_D
python3 "$controller" --home "$controller_home" pause --name scoring_v1_D
python3 "$controller" --home "$controller_home" resume --name scoring_v1_D
```

A failure blocks only its campaign (and dependents requiring its missing
artifacts). There are no automatic retries or threshold relaxations. Already
frozen B scoring artifacts remain usable if B later fails during match training.
Resolve failures using the existing controller runbook, then resume. Pausing a
producer leaves dependents waiting quietly.

## Reports

Stages: A/B run `bridge-train`, `bridge-evaluation`, `experiment-match`,
`experiment-validation`, `experiment-test`; C/D start at `experiment-match`.
Every seed's final actor is frozen under its training stage's `export/`.
On the cluster (Linux), in the shell where `comparison` was set above:

```bash
.venv/bin/python -m decision_making.cluster.scoring_campaigns compare \
  --output-dir "$comparison"
```

`comparison.json` and `comparison.md` preserve all seeds and link learning
curves/provenance. Compare B−A, C−B, D−C separately. Validation and test reports
include clean, noisy, and stress variants; stress doubles position-error scales
and gap durations. A/B/C have no opponent inputs, so these sensing conditions
are intentionally equivalent for them. Full-strength opponents and scenario
seeds are shared. Bootstrap intervals concern episode variability, not variation
across the three training seeds. Sensor results remain provisional until calibrated.

Fresh suites begin at 70000 or above the source campaign's recorded ranges,
whichever is larger; development/validation/test are disjoint. Reserve these
ranges for this experiment. Final tests evaluate all frozen final actors without
reselecting a pool; later redesigns require fresh held-out seeds.

## Validation

From `src/` (same on macOS and Windows):

```sh
python -m pytest decision_making/tests/test_scoring_experiments.py -q
python -m unittest discover -s tools/campaign_automation -p 'test_*.py' -v
```

The scoring tests execute all 18 tiny training jobs and their evaluations.
Use `smoke_setup.py NEW_DIRECTORY` for isolated real Slurm/email checks; add
`--dependency-root UPSTREAM/runs/smoke` for dependency waiting or `--fail` for
an upstream failure. These fixtures never use production artifacts.

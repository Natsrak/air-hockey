# Learn feasible movement before match play

This is a new local-first experiment. It does not alter, resume, inspect or
submit work for `learning_followup_20261117_01` (array 13822236). Uploads need
explicit approval. Hardware motion and promotion into `hardware/models/` remain
operator actions.

## Physical and experimental contracts

All new presets use interface v5: normalized `[x,y,vx,vy]`, 4x128 actors,
CoreXY speed 1.5 m/s, motor and axis acceleration 7 m/s², the existing calibrated
workspace `[[.059864,.603076],[.060245,.634445]]` with .002 m margins, and the
existing action decoder, braking checks and trajectory search. There is no
fifth arrival-time action. These are simulation/control parameters, not new
measurements of hardware performance.

`rejection_penalty_per_second` is opt-in and defaults to zero. Every task uses
one shared cost function: `-rate * simulated_decision_seconds` for rejected
policy requests. The previous accepted trajectory continues. Automatic parking,
centering and scenario preparation do not incur a cost. Shortened final/contact/
goal decisions use their actual simulated duration. Single-paddle step records
include `task_reward`, `task_reward_total`, signed `rejection_penalty` and
`rejection_penalty_total`, acceptance and rejection reasons. Match records retain
the existing `goal_reward` fields as well. Evaluation compares original task
rewards with rate zero. Movement excludes resets/preparation; contacts count
rising edges, and stationary speed means less than .005 m/s.

The `.1/second` penalty, <=1% teacher rejected/unavailable commands, >=80%
interception, >=40% return, and >=10 percentage point improvement over stationary
hold are editable experimental defaults. Qualification uses 300 development
episodes per task on identical teacher/hold seeds and scenario schedules.
Incoming direct/bank shots include existing fast bands; return also includes
stationary/drifting possession and physically prepared recovery. Interception
recovery scenarios are unsupported by the existing environment and are excluded.
Metrics are simulation evidence only. A smoke report can never qualify a teacher.

The constrained teacher uses the student's observations (including causal camera
velocity, initially zero) and documented static geometry/control parameters.
Its prediction reflects side-wall bounces; possession uses approach/strike and
routes around nearby pucks. The exact planner is copied for feasibility checks;
planner state is available only to this feasibility oracle. This is a privileged
feasibility oracle, not extra sensory input to target selection. Previews never
advance physics or alter the live planner. If no task candidate passes, the
teacher executes a fallback, records the failure, and excludes that label.

## Prepare and start local jobs

From the repository root:

```sh
.venv/bin/python -m decision_making.cluster.feasible_comparison \
  --command create --output decision_making/runs/feasible_comparison_NEW
.venv/bin/python -m decision_making.cluster.feasible_comparison \
  --command qualify --output decision_making/runs/feasible_comparison_NEW --index 0
.venv/bin/python -m decision_making.cluster.feasible_comparison \
  --command qualify --output decision_making/runs/feasible_comparison_NEW --index 1
```

Creation writes immutable source fingerprints, seed reservations, configs and
reviewable Slurm scripts. It never submits jobs. Qualification exits nonzero on a
failed production gate. Improve and requalify the teacher in a fresh experiment
before imitating it; source changes invalidate qualifications and frozen jobs.
Seed reservations audit locally captured dashboard artifacts and prior local
reservation files; no cluster state is queried. Tasks share schedules intentionally.

After both teachers pass, `--command collect --index 0` and `--index 1` collect
1,000 episodes each. The `demonstrations/<task>/` directories contain compressed
observations, float32 normalized valid labels, episode IDs, JSON scenario labels,
boundary labels, split IDs and hashes of config, qualification, source and data.
Required direct/bank, stationary/drifting, boundary and return-recovery coverage
is checked. Missing coverage blocks supervision. Split 80/10/10 by episode; no
adjacent frames cross splits. Episodes with no feasible labels remain visible in
`collection.json`.

## Fixed comparison and gates

For `--command interception`, `return`, or `match`, `--index 0..11` selects A101,
A102, A103, B101, B102, B103, C101, C102, C103, D101, D102, D103:

| Condition | Supervision | Rejection cost per second |
| --- | --- | --- |
| A | none | 0 |
| B | none | .1 |
| C | qualified teacher | 0 |
| D | qualified teacher | .1 |

Every task/seed receives one million PPO transitions: twelve million per stage,
at most thirty-six million overall, with no search, reseeding or replacement.
The original one-million-step curriculum reference remains fixed even in smoke
checks. Raw Gaussian std starts at .1 and stays trainable. All paired conditions
share distributions, PPO settings, schedules and exploration settings. Existing
advancement gates stay unchanged: interception >=.8 success; return >=0 mean
original reward and <=.25 concessions per episode; match >=.5 wins. Selection
pool minimum sizes are not substituted for individual lineage qualification.

Supervised conditions minimize `MSE(tanh(actor(obs)), teacher_action)` with actor-
only Adam (3e-4), batches 256, <=50 epochs, patience five, restoring the best
validation weights. Two DAgger rounds visit learner states and each stores at
most 50,000 valid new labels per task/seed. Round episode schedules are disjoint
from demonstrations, teacher development and clone validation; split-held-out
frames are never added to training. The original validation set remains the
selection set. Diagnostic holdout loss is reported after training only.

Before PPO, 300 closed-loop clone episodes must have <=5% rejection and success
within five percentage points of the teacher evaluated on the same new schedule.
Failure is recorded and blocks that lineage. A failed `initialized.pt` is a
diagnostic artifact, not an approved PPO initialization. The driver checks the
report before starting PPO. Actor optimization never touches the critic or
log_std; saved PPO optimizer moments, counters and rollout buffer are fresh.
Return supervision fine-tunes the transferred interception actor. Match uses
ordinary transfer. Provenance follows subsequent transfers, PPO saves and NumPy
exports; inherited PPO transitions and supervised compute remain distinct.

Advancement uses fixed validation suites and each lineage's exact final actor.
`--command report` retains failed, missing and unadvanced seeds, paired metric
differences, and available final tests. Three-seed variation must not be confused
with episode uncertainty. Qualified actors can use `--command test --stage TASK
--index N`; failed/smoke lineages cannot consume test seeds, and hashes bind test
results to the validated actor. No final test runs automatically in the local
implementation check.

## Cluster execution after upload approval

Use a fresh isolated checkout and a fresh experiment created there. Generated
scripts require `FEASIBLE_REPO`, `FEASIBLE_EXPERIMENT`, and `FEASIBLE_PYTHON` to
point at that checkout, experiment and existing Python environment. Qualify is a
two-task array; only successful qualification should release the collection
array. Only successful collection should release the interception array, followed
by return and match arrays. Each job also enforces its own artifacts/gates.
Submission requires separate upload approval; the implementation includes no
automatic SSH, upload, cancellation or monitoring of existing jobs.

Supported downloaded actors continue through `model_bundle fetch/prepare` and
`hardware/export_policy.py` into ignored `hardware/testable_models/<bundle>/`,
including deterministic NumPy parity verification. Hardware promotion is manual.

## November 17 approved launch

After local verification (380 passed, one skipped; latest focused workflow suite
30 passed), the user approved upload and launch into the fresh checkout
`/usr/project/xtmp/kdb98/ECE459/feasible_learning_20261117_01`.
The experiment directory there is
`decision_making/runs/feasible_comparison_20261117_cluster_01`.

| Job group | Slurm ID |
| --- | --- |
| Teacher qualification | 13822688 |
| Demonstration collection | 13822689 |
| Interception comparison | 13822690 |
| Return comparison | 13822691 |
| Match comparison | 13822692 |
| Conditional final testing | 13822693 |
| Report | 13822694 |

Every group depends on successful completion of the previous group. Each
lineage also checks its own qualification artifacts. The final-test group skips
unqualified lineages without consuming their test seeds. `submit_new.sh` claims
submission atomically and retains an intent/job journal; do not rerun it after
an ambiguous result. Use the generated `submission/jobs.txt` as the authoritative
submission record.

Initial targeted verification found qualification task 0 running, task 1 waiting
for priority, and all downstream groups waiting for dependencies. This is an
initial launch snapshot, not a statement that qualification or training finished.
No old campaign jobs were queried. The cluster train/reload/export smoke check
completed 32 transitions with maximum NumPy action error 4.48e-8; smoke teacher
results were correctly blocked from authorizing demonstrations.

The final local 300-episode interception teacher check included possession and
passed: 89.67% success versus 25.0% stationary hold, zero rejected commands and
0.00753% unavailable commands. Cluster jobs independently requalify both teachers
on their reserved schedules before any production supervision.

## CSV startup recovery

The original A/B interception jobs completed, but C/D jobs failed before their
first PPO update: rich supervised evaluation metrics were passed directly to a
CSV writer with a narrower schema. The fix projects the initial row onto known
CSV fields and maps `rejection_rate` to `command_rejection_rate`. Full metrics
remain in the checkpoint and JSON provenance. A regression test uses the actual
supervised metric schema and exercises PPO resume, update, transfer and export.

After explicit upload/recovery approval, a fresh checkout was prepared at
`/usr/project/xtmp/kdb98/ECE459/feasible_learning_20261117_recovery_01`, with output
`decision_making/runs/feasible_comparison_recovery_01`. The recovery source audit
allows only the CSV fix plus `feasible_recovery.py`; all planner, task, teacher,
reward, network and PPO-update code must match the original archived source.
It verifies and reuses the six completed A/B result/checkpoint pairs and the six
qualified C/D zero-step supervised initializations, retaining original configs,
seeds, suites and qualification thresholds. Original files are never rewritten.

Recovery array **13823147** runs only interrupted C/D PPO tasks 6..11. Return
teacher qualification **13823148** and collection **13823149** regenerate return
artifacts under the new source fingerprint; historical qualifications/data are
retained, never relabeled. Return training **13823150** waits on both recovery
and collection, followed by match **13823151**, conditional tests **13823152**,
and report **13823153**. Only obsolete pending groups 13822691..13822694 were
cancelled, after their replacements were submitted. The earlier match-only
campaign remains untouched.

Recovery validation: 60 focused tests passed (one skipped), 26 additional
integration tests passed, and a cluster smoke resumed a diagnostic copy of a
real saved supervised actor through a PPO update and CSV logging with provenance
intact. No completed baseline or supervised pretraining was repeated.

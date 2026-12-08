# Diagnose and test rejection collapse

The November 17 review starts with verified downloads; see MODEL_DOWNLOADS.md.
Use a fresh isolated checkout for cluster work. Never edit frozen checkouts or
resume old campaigns with changed dynamics. Physical tests are operator initiated.

## Diagnosis

From `src/` (same on macOS and Windows):

```sh
python -m decision_making.cluster.policy_diagnostics reserve --bundle BUNDLE --output BUNDLE
python -m decision_making.cluster.policy_diagnostics smoke --bundle BUNDLE --output PLAYBACK_CHECKS --seed-start 1020000
python -m decision_making.cluster.policy_diagnostics worker --bundle BUNDLE --output DIAG --index 0
```

`reserve` scans all locally captured JSON artifacts for recorded seed schedules
and allocates disjoint ranges at or above one million; inspect its reservation
file before production. The already prepared review bundle has reservations.
Each worker index 0..13 evaluates one policy on the same 100-match schedule:
the frozen return parent, twelve A/B/C/D actors, and stationary hold. Indices
0..12 also run 100 single-paddle possession episodes, balanced stationary/drifting.
D receives the explicit undetected-opponent placeholder in that drill.

Workers write compressed decision traces, per-episode outcomes and motion/contact
metrics, sampled-action counterfactuals on matching states, and replay/counter
checks. Rejection labels distinguish workspace/braking failure from planner-search
failure; the latter does not prove mathematical infeasibility at every duration.
Actual movement excludes goal-reset teleports and contacts count rising edges.

After all workers finish:

```sh
python -m decision_making.cluster.policy_diagnostics collect --bundle BUNDLE --output DIAG
python -m decision_making.cluster.rejection_experiment create --bundle BUNDLE --diagnostics DIAG --output EXPERIMENT
```

Creation requires all fourteen 100-match reports, matching suites, verified replay
and counters, and at least nine of twelve scoring actors rejecting >=94.5% of
commands. This confirms widespread observed collapse, not its cause. Investigate
any implementation/parity failure first. Source and parent hashes are frozen.

## Controlled comparison

Run training indices 0..5 as a six-job Slurm array, eight CPUs and 8 GB per job,
using the existing cluster Python environment and the isolated checkout. On the
cluster (Linux):

```sh
python -m decision_making.cluster.rejection_experiment train --output EXPERIMENT --index 0
python -m decision_making.cluster.rejection_experiment validation --output EXPERIMENT --index 0
```

Wait for all six training jobs before evaluating all six validation jobs. Training
uses the same frozen 4x128 return parent and fixed full-strength opponent, paired
seeds 101/102/103, one million new transitions per job, original PPO settings, and
zero versus .01 penalty per simulated second on rejected decisions. No additional
bridge training, architecture changes, sensing or opponent curriculum are used.
Cadence is the closest rollout boundary: every 49 updates = 100,352 transitions,
plus initialization and the exact final budget. Compare all final actors.

```sh
python -m decision_making.cluster.rejection_experiment decide --output EXPERIMENT
python -m decision_making.cluster.rejection_experiment report --output EXPERIMENT
```

The validation gate requires >=.05 more wins, >=.05 more goals per match,
better goal difference in at least two paired seeds, >=.20 lower rejection rate,
and actual movement/contact. Evaluation removes the training-only penalty so the
comparison retains a common goal objective. Development metrics report goal and
penalty components separately. Existing match qualification remains 50% wins.

Only a passing gate permits `test --index 0..5`; the command checks that validation
artifacts have not changed. Otherwise stop without consuming final-test seeds.
Run `report` again after tests to include all outcomes and bootstrap intervals.
Episode intervals and three-seed training variation must be interpreted separately.

`create --smoke` prepares six 32-transition jobs with two tiny evaluation episodes;
these exercise transfer, training, reload, metrics and gating, not learning quality.
Never report smoke results as production evidence. Tasks fail on existing outputs;
there are no silent retries or duplicate submissions.

## New feasible-learning experiment

The independent teacher-first implementation and controlled 2x2 comparison are
in [FEASIBLE_LEARNING.md](FEASIBLE_LEARNING.md). This does not replace or change
the match-only .01/second experiment above. Its current job status remains
operator supplied; the new workflow does not inspect existing jobs.

# Transfer campaigns and policy pools

For opt-in fixed-workspace, fast-shot, possession and recovery training, see
[HARDWARE_CURRICULUM.md](HARDWARE_CURRICULUM.md). Its preset generator requires
explicit hardware bounds; existing campaign defaults remain unchanged.

This workflow searches 2D interception policies, confirms configurations across
fresh training seeds, selects several parents, searches return fine-tuning plus a
smaller scratch branch, and exports an empirical near-optimal return-policy pool.
It does not implement match play or a statistically certified Rashomon set.

## Setup

From an uploaded, dedicated repository copy on a Duke compute allocation (Linux):

```bash
.venv/bin/python -m pip install -r decision_making/cluster/requirements.txt
# Optional, usually on the machine where you inspect results:
.venv/bin/python -m pip install -r decision_making/cluster/requirements-dashboard.txt
```

Use `campaign.json` as the template. Copy it outside the source directory (for
example into `decision_making/runs/my_campaign_config.json`) before customizing.
Paths inside it are repository-relative, not relative to the config file. It
supports embedded environment configs and search-space objects as well as file
paths. All are resolved and frozen during preparation.

Defaults: CPU, two cores, 8 GB, one-day jobs, `compsci`, array concurrency one.
The pipeline uses interception sensor interface v3 and return interface v4;
legacy checkpoints are rejected by the existing transfer adapter.

## Prepare, run, collect

Run from the checkout root on Duke (Linux). Preparation creates task manifests and
prints an exact `sbatch` command; it **never submits jobs**.

```bash
.venv/bin/python -m decision_making.cluster.campaign prepare \
  --root decision_making/runs/campaign_01 --stage pilot
# Run the sbatch command printed above, then wait for its tasks to finish.
.venv/bin/python -m decision_making.cluster.campaign status \
  --root decision_making/runs/campaign_01
.venv/bin/python -m decision_making.cluster.campaign collect \
  --root decision_making/runs/campaign_01 --stage pilot
```

Repeat **prepare → submit → collect** in this order:

| Stage | Work performed |
|---|---|
| `pilot` | One 10,000-step run for interception and one for return |
| `interception-search` | Eight 1,000,000-step trials |
| `interception-confirm` | Top three distinct configurations, each trained fresh for 1,000,000 steps with seeds 101/102/103 |
| `parents` | Common validation, diversity comparison, export up to three parents |
| `return-search` | Four fine-tuning trials per parent plus four scratch trials, each 1,000,000 steps |
| `return-confirm` | Top two transfer configurations and top scratch configuration, each trained fresh for one million steps with three seeds |
| `pool` | Common validation and export up to five return policies |
| `test` | Evaluate the frozen selected return pool on untouched test seeds |

The runner does not automatically submit dependent stages. This lets you examine
pilot runtime and check each stage before committing more cluster time. After the
pilot, inspect its collected timing and individual trainer summaries. Estimate
both training and evaluation runtime; requesting the same wall time for every
stage does not guarantee that it will finish. Increase the printed command's
`--time` or array throttle if appropriate. To change experiment configuration or
code, use a new campaign root; an existing campaign is frozen.

For local smoke runs or debugging an individual prepared task, from `src/` (same
on macOS and Windows):

```sh
python -m decision_making.cluster.campaign run-task --root decision_making/runs/campaign_01 --stage pilot --index 0
```

`campaign.sbatch` obtains the index from `SLURM_ARRAY_TASK_ID`. It passes all
arguments as separate shell arguments, including paths containing spaces. Submit
from the checkout root, or set `REPO_ROOT` to the uploaded checkout.

For GPU execution, set the campaign `device` to `cuda:0` and its SLURM partition
and GRES to `compsci-gpu` and `gpu:1` **before first preparation**. Install a
CUDA-compatible PyTorch build. Setting `DEVICE` alone does not override the
frozen campaign device. The small networks and CPU simulator should be benchmarked
before requesting GPUs for every worker.

## Storage, failure, and retries

Each sweep task owns its own Optuna journal. Different parents may therefore run
on different nodes concurrently without writing the same journal. Never launch
multiple copies of the same task. File locks also reject overlapping dispatches
on filesystems supporting POSIX locks. Standalone shared-study workers can still
use the existing PostgreSQL/MySQL option.

Each task has `attempt_0000`, `attempt_0001`, etc., containing status, job IDs,
results or traceback, and training logs. Repeated preparation/collection is safe;
completed tasks cannot be rerun. Collection refuses incomplete or failed tasks.

After confirming the previous SLURM job has stopped, explicitly retry a failed or
interrupted task (the retry starts fresh; it does not automatically resume). On
the cluster (Linux):

```bash
sbatch --array=0 decision_making/cluster/campaign.sbatch \
  --root /absolute/path/to/campaign_01 --stage pilot --retry
```

Use the task's original resource overrides as necessary. A hard-killed process
may retain a `running` status; verify the job is gone with `squeue` before retrying.
Earlier attempts remain intact. Collect only when every task completes. If no
parents qualify, `return-search` preparation stops. A pool below its requested
minimum reports `target_met: false`; thresholds are never relaxed automatically.

Use a dedicated immutable source checkout per campaign. Fingerprints cover Python,
physics assets, hardware observation code, and relevant JSON. Editing these files
invalidates prepared tasks. Source/checkpoint changes and missing prerequisites
fail explicitly. Store results on persistent shared storage and copy important
artifacts off temporary storage according to Duke's retention policy.

## What is selected

The sweep objective is final success rate for interception and final mean return
for return training. Every trial disables early stopping and trains its entire
step budget. `latest.pt` is always the campaign candidate; `best.pt` uses a
potentially different trainer selection metric and is not used here.

Confirmation uses the sampled configuration and a fresh seed, not the short-run
checkpoint. Transfer confirmation also starts from the original interception
parent, with a fresh critic and optimizer. Children retain the parent architecture;
network search entries are removed in campaign transfer studies. Standalone
transfer sweeps reject such entries, requiring an explicit PPO-only search space.

Every candidate in a stage is evaluated under the campaign's same environment
config and deterministic shot schedule (40% direct, 30% left-bank, 30% right-bank;
largest-remainder rounding for tiny suites). Defaults:

- Development: seeds 10000–10099, used during training and sweeps.
- Validation: seeds 20000–20299, used for selecting parents and the return pool.
- Final test: seeds 30000–30599, used only after the return pool is frozen.

The runner rejects overlapping ranges. Validation writes episode records,
per-shot and overall metrics, and stratified bootstrap 95% intervals for return,
success and concessions. These intervals describe episode variation for each
policy; they do not certify optimality or account for all training-seed uncertainty.

Default qualification rules:

- Interception: success >= 0.80 and within 0.05 of the best eligible success rate.
- Return: mean return > 0, concessions <= 0.25 per episode, and return within 0.10
  of the best quality-eligible candidate.

Among qualifying policies, selection starts with the strongest and greedily adds
the one furthest from its nearest selected neighbor in action behavior. A seeded,
bounded reservoir (1024 observations by default) samples validation rollouts across
all candidates. Every policy predicts on those identical observations; pairwise
mean squared normalized-action disagreement determines diversity. Weight duplicates
are excluded. Score and stable candidate ID resolve ties. This is a practical
behavioral proxy, not a measure of match strategy or opponent strength.

Parent and return exports contain copied checkpoints and `pool.json` with configs,
checksums, lineage, validation scores, diversity scores, and exclusion reasons.
The `test` stage writes a separate `test_report.json`; it never rewrites selection.
If final test performance disappoints, report that result and design a new
experiment with a new untouched test set rather than reselecting on this test.

Collected compute summaries distinguish target training steps, elapsed experiment
time (including transfer initialization), and ancestor steps along each lineage.
Inherited steps are counted per child when aggregated, so reused pretraining is
not unique cluster expenditure. Failed-attempt runtimes remain in status files.
The scratch branch has a deliberately smaller search budget; this is not a
matched-compute transfer learning comparison.

## Optuna and standalone tools

Each sweep attempt writes a journal under its `sweep/` directory. On the cluster
(Linux):

```bash
.venv/bin/optuna-dashboard /absolute/path/to/task_0000/attempt_0000/sweep/journal.log
```

Copy a completed journal to your laptop to view it locally. Optuna records final
metrics, seed, checkpoint, parent, elapsed time, and inherited/target steps. It does
not receive per-update learning curves; those remain in trainer CSVs. The dashboard
will show different study names for different parents/configurations/code versions.

Standalone transfer sweeps accept `--source-checkpoint` and optional
`--reset-exploration`. Supply a PPO-only JSON search space. `--export-shortlist
PATH --top-k 3` exports complete candidate records; `--export-best PATH` retains
the trainer-compatible JSON and writes an adjacent `.initialization.json` file
with the source and exploration choice. A transfer best config alone is not enough
to reproduce its initialization: use the sidecar to run the transfer command first.

The batch evaluator is also available independently. From `src/` (same on macOS
and Windows):

```sh
python -m decision_making.cluster.pool --candidates candidates.json --config common_env.json --suite validation_suite.json --output-dir new_evaluation_directory
```

A candidate manifest contains a `candidates` list as exported by a sweep; a suite
contains `seed_start` and `episodes`. All checkpoint loads assume trusted files.

## Extend completed training without terminal Python blocks

Use a separate checkout containing these updated tools while older jobs run.
Do not upload code changes into a checkout used by active jobs. New workflows
record the current code fingerprint and the upstream campaign's identity; they
never change or bypass the old campaign's frozen fingerprint. Checkpoint resume
still requires the trainer's current configuration/interface compatibility.

An extension restores the actor, critic, optimizer, RNG and counters. It starts a
fresh simulator episode, as ordinary trainer resume does. A transfer copies an
actor into a new task with fresh training state. These are distinct operations.

On the cluster (Linux), from the checkout root, prepare an extension of
explicitly selected completed training tasks (indices refer to the source stage, not Optuna trial numbers):

```bash
.venv/bin/python -m decision_making.cluster.campaign extend \
  --from-root /absolute/path/to/campaign_cpu2 \
  --from-stage interception-confirm --tasks 0 1 2 3 4 5 \
  --total-steps 1000000 \
  --root decision_making/runs/extension_1m \
  --cpus 2 --mem-gb 8 --time 1-00:00:00 --concurrency 2
```

Run the printed sbatch command once. The budget is **total steps**, including the
checkpoint's previous steps. Only that budget changes; seed, hyperparameters,
environment and early-stopping settings remain intact. A checkpoint whose existing
early-stopping condition is satisfied may stop immediately rather than advance.
This command deliberately does not disable that condition silently.

Defaults for extensions/imported runs are CPU, two CPUs, 8 GB, one day, `compsci`,
and concurrency one. New preparation commands accept `--cpus`, `--mem-gb`,
`--time`, `--partition`, and `--concurrency`; resolved settings are frozen.
Identical repeated creation is safe, but different settings require a new root.

Monitor and collect:

```bash
.venv/bin/python -m decision_making.cluster.campaign status \
  --root decision_making/runs/extension_1m
.venv/bin/python -m decision_making.cluster.campaign collect \
  --root decision_making/runs/extension_1m --stage extension
```

`newly_trained_steps` counts only the extension's work; `target_steps` and
`final_steps` describe cumulative completed training. Inherited transfer steps
remain a separate quantity. Existing older result records default to zero starting
steps when collecting costs. Failed attempts remain in their original directories;
`--retry` starts the extension again from its frozen source checkpoint, not from
an unfinished attempt.

Evaluate and select using the original common validation suite and thresholds:

```bash
.venv/bin/python -m decision_making.cluster.campaign prepare \
  --root decision_making/runs/extension_1m --stage validation
# Submit the printed command, wait, then:
.venv/bin/python -m decision_making.cluster.campaign collect \
  --root decision_making/runs/extension_1m --stage validation
.venv/bin/python -m decision_making.cluster.campaign prepare \
  --root decision_making/runs/extension_1m --stage selection
# Submit the printed command, wait, then:
.venv/bin/python -m decision_making.cluster.campaign collect \
  --root decision_making/runs/extension_1m --stage selection
.venv/bin/python -m decision_making.cluster.campaign report \
  --root decision_making/runs/extension_1m
```

The selection collection prints the new `pool` path. Report includes task status,
seeds, cumulative/new steps, development metrics, validation results by shot type,
and exclusion reasons. No final-test seeds are used in this extension workflow.
Both interception and return extensions are supported; they export appropriately
labeled separate pools. Repeated extensions can use `--from-stage extension` on
an earlier extension root.

## Import the standalone jobs previously launched

After **all** standalone jobs finish, import the exact `task_N/config.json`,
`source.json`, and `runs/` layout produced by the earlier terminal script:

```bash
.venv/bin/python -m decision_making.cluster.campaign import-runs \
  --directory /absolute/path/to/interception_extension_1m \
  --from-root /absolute/path/to/campaign_cpu2 \
  --root decision_making/runs/imported_extension_1m
```

This creates a new managed root with a collected `extension` stage; it does not
retrain, move, or modify the original runs. Follow the validation/selection commands
above using `imported_extension_1m`. The importer rejects incomplete runs, multiple
run directories in one task, changed source checkpoints, changed settings, and
resume metadata pointing to the wrong source. Keep the original source and result
directories accessible because imported manifests reference them.

## Start return training from a newly exported interception pool

```bash
.venv/bin/python -m decision_making.cluster.campaign from-pool \
  --pool /absolute/path/from/selection/collection/pool.json \
  --config decision_making/cluster/campaign.json \
  --root decision_making/runs/return_campaign_01
```

This verifies a nonempty interception pool and the return transfer interfaces,
copies parent checkpoints and provenance into `imported_parents/`, and prints the
first `return-search` submission command. Once prepared, downstream execution uses
the local parent copies. The manifest explicitly identifies imported parents;
it does not pretend interception tasks ran in the new campaign. Fewer than three
qualified parents are allowed, with the upstream unmet target reported.

Continue normal prepare → submit → collect for `return-search`, `return-confirm`,
`pool`, and `test`. The scratch comparison remains included. Never point this
command at a return pool without enabling the match section. Return-pool imports
start at `match-pilot`; see [MATCH_CAMPAIGNS.md](MATCH_CAMPAIGNS.md).

`from-pool` honors the device and resources in its supplied campaign configuration;
explicit resource flags override those values before freezing. Extensions and
standalone imports use the CPU defaults described above. Imported standalone task
indices preserve their numeric `task_N` identifiers.

## Fixed controlled comparisons

Fixed comparisons now use this same runner, `campaign.sbatch`, controller,
`tasks.json` / attempt status / `collected.json` lifecycle, dashboard, and model
bundle/export path. [FEASIBLE_LEARNING.md](FEASIBLE_LEARNING.md) describes the
penalty-sweep recipe. Its generator creates a `workflow.type=fixed-comparison`
campaign rather than a second execution pipeline.

A shared config, paired seed initializations, named condition overrides and
`allowed_differences` form a frozen comparison contract. The runner rejects
undeclared changes and protects physical/task/interface settings. Canonical
baseline evaluation, PPO monitoring and final validation use explicit shared
suites, with teacher/clone qualification labeled separately. Standard task
attempts retain failures and require explicit retry. A missed qualification gate
stops advancement; it is not a scheduler execution failure.

`run_experiment` and the PPO CLI accept an optional `--evaluation-config` for
common comparison evaluation. Omission preserves legacy behavior. Explicit
context is saved with checkpoints and must match on subsequent resume.
No trained network tensor layout or exported hardware format changed.

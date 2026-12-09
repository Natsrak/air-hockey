# Stationary-puck curriculum (v2)

Set `NETID` using the [Duke teammate quickstart](README.md#duke-teammate-quickstart) before running the cluster commands.

This opt-in campaign preserves the four-action version-5 policy and the v1
baseline. Warmup is included in each trial's one-million-transition budget.

| Progress | Interception | Return |
| --- | --- | --- |
| 0–10% | Stationary possession | Stationary possession |
| 10–20% | Half stationary, half drifting possession | Half stationary, half drifting possession |
| 20–50% | 20% possession, 80% ordinary | 60% possession, 40% ordinary |
| 50–100% | 20% possession, 50% ordinary, 30% fast | 20% possession, 40% ordinary, 30% fast, 10% recovery |

Possession after the first phase is half stationary and half drifting at
0.02–0.35 m/s. Interception ends at contact; return episodes continue and retain
the existing center-clearance/scoring rewards. Matches retain their original
training distribution. Action and observation contracts are unchanged.

Phases are selected using aggregate completed transitions at rollout boundaries
and affect subsequent episode resets. Existing episodes continue with their
original phase label. `curriculum.jsonl` logs active settings and completed episode
contact/return results. Resume derives the phase from checkpoint progress; extending
a trial retains its original reference budget and stays in the final phase.

Each update still collects 2,048 total transitions; evaluation runs every ten
updates plus initialization/final evaluation. Evaluation and playback use fixed
distributions, not the training phase. Pilot and smoke budgets are 20,480 steps so
all four phases appear at rollout boundaries. Production budgets remain one million.

## Generate and set up

From `src/` in the local checkout (same on macOS and Windows):

```sh
python -m decision_making.cluster.velocity_curriculum --curriculum
```

Then set up, also from `src/` (Windows: run from Git Bash or WSL):

```sh
bash decision_making/cluster/setup_hardware.sh -- xy_velocity_v2 \
  decision_making/runs/xy_velocity_v2_config --reuse-resources
```

The generated package reuses the v1 benchmark result: eight CPUs per job, four
rollout workers, up to eight evaluation workers. Array concurrency is unthrottled;
Slurm availability and account limits determine simultaneous execution.
`--reuse-resources` preserves these settings and prepares the pilot without another
benchmark. Setup submits no jobs and refuses existing remote directories. The
existing two-argument and three-argument benchmark-first setup modes still work.
No SSH access is needed during local implementation; setup itself authenticates via SSH.

Use a fresh checkout. Do not upload this revision into the active v1 checkout.
If the generated config directory already exists, use `--output-dir` with a new name.

On the cluster, use the printed submission command. Campaign jobs are automatically
named after their campaign directory and stage, for example
`xy_velocity_v2_campaign-pilot`. Logs include the job name, array job ID and task ID:
`slurm-xy_velocity_v2_campaign-pilot-123456_0.out`.
Benchmark names include checkout name and CPU count.

For each stage, prepare, submit its printed sbatch command, wait for completion,
then collect before preparing the next stage. On the cluster (Linux), from the
checkout root:

```sh
export PYTHON="$PWD/.venv/bin/python"
export CAMPAIGN_ROOT="$PWD/decision_making/runs/xy_velocity_v2_campaign"
"$PYTHON" -m decision_making.cluster.campaign status --root "$CAMPAIGN_ROOT"
"$PYTHON" -m decision_making.cluster.campaign collect --root "$CAMPAIGN_ROOT" --stage pilot
"$PYTHON" -m decision_making.cluster.campaign prepare --root "$CAMPAIGN_ROOT" --stage interception-search
```

Order: pilot, interception-search, interception-confirm, parents, return-search,
return-confirm, pool, test, match-pilot, match-search, match-confirm, match-pool,
match-test. Sources and configuration remain immutable after preparation.

## Compare frozen v1/v2 policies

Primary evaluation budgets remain 100/300/600 development/validation/test episodes.
Interception evaluation remains ordinary/fast (4/7, 3/7); return evaluation remains
40/30/20/10 ordinary/fast/possession/recovery. Pool reports now break possession
results into stationary and drifting episodes. Thresholds are unchanged.

After selection and held-out testing, run a separate serving diagnostic on the
cluster (Linux), with `PYTHON` set as above:

```sh
"$PYTHON" -m decision_making.cluster.possession_diagnostic \
  /absolute/path/to/v1_policy.pt /absolute/path/to/v2_policy.pt \
  --output decision_making/runs/v1_v2_possession.json
```

This uses seeds 40000–40099, balanced 50 stationary/50 drifting, and the same
single-paddle ten-second return drill for return and match policies. It is not an
opponent match evaluation and must never select policies. The report includes
clearance/scoring, rejection rate, per-episode records, checkpoint hashes, current
training transitions, immediate-parent transitions/provenance, and available
training timing summaries. Count all ancestors when comparing full campaign cost;
immediate-parent steps alone are not the entire lineage.

Compare primary incoming-shot and match reports alongside this serving diagnostic.
Warmup steps are already included in v2 training counts. A short pilot validates
execution and timing, not a learning improvement.

## Local validation

From `src/` (same on macOS and Windows):

```sh
python -m pytest decision_making/tests/test_curriculum_v2.py -q
python -m decision_making.rl.train_ppo --config decision_making/runs/xy_velocity_v2_config/interception_smoke.json --device cpu --output-root decision_making/runs/xy_velocity_v2_smoke
```

Repeat with `return_smoke.json` and `match_smoke.json`. Inspect phase logs and
fixed-distribution evaluation results before scaling up.

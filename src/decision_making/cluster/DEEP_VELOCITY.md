# Deeper velocity-v2 campaigns

Set `NETID` using the [Duke teammate quickstart](README.md#duke-teammate-quickstart) before running the cluster commands.

Four independent campaigns fix both actor and critic to 3×64, 4×64, 3×128,
or 4×128 hidden units. They use velocity v2's stationary-puck curriculum,
interface version 5 (four actions), PPO search ranges, compact trial counts,
one-million-step training budgets, confirmation seeds, and selection thresholds.
Each architecture trains its own interception parents, return policies, and
scripted-match policies, including transfer and scratch branches. Newly generated match training uses the fixed easy-to-hard opponent curriculum;
previously frozen campaigns retain their original settings. Hidden layers cannot change during scratch tuning or transfer.

## Generate locally

Run from `src/`. Each destination must be new.

macOS:

```sh
for depth in 3 4; do
  for width in 64 128; do
    name="xy_velocity_v2_d${depth}_w${width}"
    python -m decision_making.cluster.deep_velocity_curriculum \
      --depth "$depth" --width "$width" \
      --output-dir "decision_making/runs/${name}_config"
  done
done
```

Windows (PowerShell):

```powershell
foreach ($depth in 3, 4) { foreach ($width in 64, 128) {
  $name = "xy_velocity_v2_d${depth}_w${width}"
  python -m decision_making.cluster.deep_velocity_curriculum --depth $depth --width $width --output-dir "decision_making/runs/${name}_config"
} }
```

The package contains `campaign.json`, the three task configs, and three
20,480-step smoke configs. Smoke evaluation uses ten episodes; production uses
100/300/600 development/validation/test episodes. Warmup is included in the step
budget. Four full campaigns use roughly four times one campaign's transition
budget; runtime also depends on architecture and how many parents qualify.

Validate each task before deployment.

macOS:

```sh
python -m pytest decision_making/tests/test_deep_velocity_campaigns.py -q
for depth in 3 4; do
  for width in 64 128; do
    name="xy_velocity_v2_d${depth}_w${width}"
    for task in interception return match; do
      python -m decision_making.rl.train_ppo \
        --config "decision_making/runs/${name}_config/${task}_smoke.json" \
        --device cpu --output-root "decision_making/runs/${name}_smoke/${task}"
    done
  done
done
```

Windows (PowerShell):

```powershell
python -m pytest decision_making/tests/test_deep_velocity_campaigns.py -q
foreach ($depth in 3, 4) { foreach ($width in 64, 128) {
  $name = "xy_velocity_v2_d${depth}_w${width}"
  foreach ($task in 'interception', 'return', 'match') {
    python -m decision_making.rl.train_ppo --config "decision_making/runs/${name}_config/${task}_smoke.json" --device cpu --output-root "decision_making/runs/${name}_smoke/${task}"
  }
} }
```

## Set up isolated cluster checkouts

The initial allocation matches v2: eight CPUs, four rollout workers, eight
evaluation workers, 8 GB, one-day wall time, and no array throttle. Inspect smoke
and pilot timing, especially for 4×128. If different resource limits are needed,
set them in the generated campaign before setup/freezing. These resource defaults
are inherited estimates, not measurements of the deeper networks.

From `src/` (Windows: run from Git Bash or WSL):

```sh
for depth in 3 4; do
  for width in 64 128; do
    name="xy_velocity_v2_d${depth}_w${width}"
    bash decision_making/cluster/setup_hardware.sh -- "$name" \
      "decision_making/runs/${name}_config" --reuse-resources
  done
done
```

Setup refuses existing checkout directories, freezes each campaign and prepares
its pilot, but submits no jobs. Keep each checkout unchanged afterward. Existing
v1/v2/timed campaigns and the external controller installation are untouched.

On the cluster (Linux), register each campaign with the existing controller:

```sh
cd "/usr/project/xtmp/$NETID/campaign_automation"
for depth in 3 4; do
  for width in 64 128; do
    name="xy_velocity_v2_d${depth}_w${width}"
    repo="/usr/project/xtmp/$NETID/ECE459/$name"
    python3 controller.py start --name "$name" --repo "$repo" \
      --root "$repo/decision_making/runs/${name}_campaign" \
      --email "$NETID@duke.edu"
  done
done
```

Registration starts automation. The controller advances each independently
through pilot, interception search/confirmation, parents, return search/
confirmation, pool, test, match pilot/search/confirmation, match pool, and match
test. It stops on failures or unmet qualification without relaxing thresholds
or retrying tasks automatically. See the
[controller guide](../../tools/campaign_automation/README.md) for status, pause,
resume, and notification behavior. Do not submit a stage manually while its
automation is active.

## Compare frozen pools

After every campaign has completed return and match testing, run on the cluster
(Linux) from a checkout containing the comparison command. Pass historical v2 and
all four campaign roots:

```sh
base=/usr/project/xtmp/$NETID/ECE459
args=()
for depth in 3 4; do
  for width in 64 128; do
    name="xy_velocity_v2_d${depth}_w${width}"
    args+=(--campaign "$name=$base/$name/decision_making/runs/${name}_campaign")
  done
done
.venv/bin/python -m decision_making.cluster.compare_velocity_campaigns \
  --campaign "v2=$base/xy_velocity_v2/decision_making/runs/xy_velocity_v2_campaign" \
  "${args[@]}" --baseline v2 \
  --output-dir "$base/deep_velocity_comparison_01"
```

This may be run inside an appropriately sized cluster allocation. It uses CPU
and the baseline's evaluation-worker configuration. All checkpoint and run paths
recorded in the frozen pools must remain accessible; no source edits to old
checkouts are needed.

Defaults are 600 episodes starting at seed 60000 for each task. All policies in
that task receive the same explicit schedule and baseline environment. Architecture
is loaded from each checkpoint, including when evaluation uses worker processes.
The command rejects overlapping recorded development/validation/test or transfer
evaluation ranges, incompatible interfaces, modified checkpoints/pools, missing
test completion, duplicate policy IDs within a pool, and existing output paths.
If seed 60000 was used in other experiments not recorded in these inputs, reserve
another fresh range with `--seed-start`; `--episodes` also supports small dry runs
on a distinct non-final range. Do not use the final comparison to tune policies.

Outputs are `comparison.json`, `comparison.md`, input/pool hashes, and per-task
suite and episode records. Reports retain every selected policy; they do not
reselect a pool or promote a winner. Metrics include bootstrap intervals where
supported by the existing evaluator, environment differences from v2, architecture,
actor/total parameter counts, policy transitions, and unique training-run costs.
Recorded cost includes collected tuning/pilot runs and ancestors once per run,
not inherited steps per child. Failed/uncollected attempts, queue time, and separate
pool-evaluation allocations are excluded; missing timing/count data are explicit.

Historical v2 searched two-layer widths rather than a fixed 2×64 baseline.
These results compare campaign outcomes. Width and depth both change for the
128-unit variants, and independent PPO tuning can select different hyperparameters.
A short smoke run establishes execution, not improved learning.

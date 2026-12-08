# Cluster pipeline: interception → returns → scripted matches

This runbook covers the compact hardware curriculum and the optional scripted-opponent
match continuation. Checked against the implementation on November 16, 2026.
The frozen `CAMPAIGN_ROOT/campaign.json` is authoritative for budgets, motion limits,
and resources. Existing campaigns without a `match` section still end at return `test`.

## Pipeline at a glance

```mermaid
flowchart TD
    A["Mac: configs + source"] --> B["New cluster checkout + Python environment"]
    B --> C["pilot: interception + return smoke runs"]
    C --> D["interception-search"]
    D --> E["interception-confirm: fresh seeds"]
    E --> F["parents: select interception policies"]
    F --> G["return-search: transfer trials per parent"]
    F --> H["return-search: independent scratch trials"]
    G --> I["return-confirm: transfer + scratch finalists × fresh seeds"]
    H --> I
    I --> J["pool: select and freeze return policies"]
    J --> K["test: held-out return evaluation"]
    K --> L{"Match continuation enabled?"}
    L -->|No| Z["Review, download, replay"]
    L -->|Yes| M["match-pilot: one transferred actor + scratch"]
    X["Existing exported return pool"] --> Y["New checkout + from-pool import"]
    Y --> M
    J -. "Selected parents; never selected by test score" .-> M
    M --> N["match-search: trials per return parent"]
    M --> O["match-search: independent scratch trials"]
    N --> P["match-confirm: transfer + scratch finalists × fresh seeds"]
    O --> P
    P --> Q["match-pool: common validation + diverse selection"]
    Q --> R["match-test: held-out frozen-pool evaluation"]
    R --> Z
    Z -. "Future work: not implemented" .-> SP["Self-play"]
```

Transfer and scratch searches are separate workers, not sequential dependencies.
A full match-enabled campaign must collect return `test` before `match-pilot`.
An imported return pool starts directly at `match-pilot` in its new campaign.

Every stage follows this control loop. Preparation prints the exact submission
command; **it does not submit anything**. Collection gates the next stage.

```mermaid
flowchart LR
    P["prepare"] --> S["Run printed sbatch command once"]
    S --> W["Wait; inspect status and logs"]
    W --> OK{"All tasks complete?"}
    OK -->|Yes| C["collect"]
    OK -->|Still running| W
    OK -->|Failed| F["Inspect error; retry only failed tasks"]
    F --> W
    C --> R["Review report and qualification"]
    R --> N["Prepare next stage"]
```

| Stage | Compact workload | SLURM array tasks |
|---|---|---:|
| `pilot` | Interception + return, 10,000 steps each | 2 |
| `interception-search` | 2 trials, 1 million steps each | 1, sequential trials |
| `interception-confirm` | 1 configuration × seeds 101/102/103, 1 million steps each | 3 |
| `parents` | Validate confirmation candidates; select up to 1 parent | 1 |
| `return-search` | 2 transfer trials per parent + 1 scratch trial, 1 million steps each | 2 with 1 parent |
| `return-confirm` | 1 transfer + 1 scratch configuration × 3 seeds, 1 million steps each | 6 |
| `pool` | Validate confirmation candidates; select up to 2 return policies | 1 |
| `test` | Test the selected pool without changing selection | 1 |
| `match-pilot` | Scratch + one return parent, 10,000 steps each | 2 |
| `match-search` | 2 trials per return parent + 1 scratch trial, 1 million steps each | N + 1 for N return parents |
| `match-confirm` | 1 transfer + 1 scratch configuration × 3 seeds, 1 million steps each | 6 |
| `match-pool` | Validate confirmation candidates; select up to 2 match policies | 1 |
| `match-test` | Test the frozen match pool | 1 |

With one qualifying parent and all finalists available, the target training budget
through return `test` is **14.02 million environment steps**, excluding evaluation
and retries. With compact match settings, matches add **(2N + 7.02) million steps**
for N selected return parents: 11.02 million for two parents. The prepared
`match_legacy` campaign inherits the older full preset, not these compact counts. Actual
completed steps can differ at rollout boundaries. The setup helper sets concurrency
to 9, but that is a ceiling: it does not create nine workers for a one-task stage.
Each task requests 2 CPUs, 8 GB, and one day on `compsci`, using CPU training.

Interception learns ordinary/fast incoming shots (4/7 and 3/7). Return training
adds possession and recovery (ordinary/fast/possession/recovery = 40/30/20/10).
Transfer initializes the return actor from an interception parent with fresh critic
and optimizer. Confirmation starts fresh from the chosen configuration (and original
parent for transfer), rather than extending the search checkpoint.

Development seeds 10000–10099 guide training/search; validation seeds 20000–20299
select parents and the return pool; final-test seeds 30000–30599 are held out.
Campaign candidates use `latest.pt`. Parent qualification requires success ≥ 0.80
and within 0.05 of the best eligible candidate. Return qualification requires mean
return > 0, concessions ≤ 0.25 per episode, and return within 0.10 of the best
eligible candidate. Diversity then chooses among qualified policies.

Matches use the existing fixed scripted opponent (1.5 m/s, 7 m/s²), 30-second
games, and +1/−1 goal rewards. Robot limits/workspace/control period must match the
return parent. New match presets vary legal serve X and balance initial servers
in evaluation. Opponent difficulty is fixed across transfer and scratch branches.
Match ranking uses win rate, then mean goal difference. Pool defaults require win
rate ≥ 0.5 and within 0.05 of the best eligible win rate, followed by deduplication
and action diversity. Scheduled match endings are not timeout failures.
Transfer preserves the actor and starts a fresh critic/optimizer. `comparison.json`
retains both branches even if one branch has no policies in the selected pool.

## Your deployed campaigns and next jobs

Status checked on November 16, 2026; recheck before submitting:

| Checkout / campaign | Observed state | Next action |
|---|---|---|
| `ECE459/decision_making/runs/return_campaign_01` | Return pool and held-out test collected | Its three return policies are already copied into `match_legacy` |
| `ECE459/hardware_v1/decision_making/runs/hardware_campaign` | Three `interception-confirm` tasks running | Wait, collect confirmation, then prepare `parents` in hardware_v1 |
| `ECE459/hardware_v2/decision_making/runs/match_legacy` | Two `match-pilot` tasks pending | Reprint and submit the prepared pilot command in hardware_v2 |

All paths above are under `/usr/project/xtmp/kdb98/`. No match jobs were submitted
by setup. Keep old and hardware return policies in separate compatible campaigns.

```mermaid
flowchart LR
    OLD["Old returns: pool + test complete"] --> COPIED["hardware_v2 / match_legacy: 3 copied parents"]
    COPIED --> NEXT["NEXT NOW: submit match-pilot, 2 tasks"]
    HW["hardware_v1: interception-confirm running"] --> WAIT["Wait → collect → parents → return stages"]
    WAIT --> EXPORT["Hardware return pool + test complete"]
    EXPORT --> IMPORT["hardware_v2: import into NEW match_hardware root"]
    IMPORT --> HWP["Separate hardware match-pilot"]
```

To get your next submission command now, run in a terminal (`ssh` is the same on
macOS and Windows; the remaining lines run on the cluster):

```bash
ssh kdb98@login.cs.duke.edu
cd /usr/project/xtmp/kdb98/ECE459/hardware_v2
export REPO_ROOT="$PWD"
export PYTHON="$PWD/.venv/bin/python"
export CAMPAIGN_ROOT="$PWD/decision_making/runs/match_legacy"

"$PYTHON" -m decision_making.cluster.campaign status --root "$CAMPAIGN_ROOT"
"$PYTHON" -m decision_making.cluster.campaign prepare \
  --root "$CAMPAIGN_ROOT" --stage match-pilot
```

Execute the printed `sbatch ...` command once. It creates a two-task array: scratch
and transfer. Once both are complete, collect and obtain the next jobs:

```bash
"$PYTHON" -m decision_making.cluster.campaign collect \
  --root "$CAMPAIGN_ROOT" --stage match-pilot
"$PYTHON" -m decision_making.cluster.campaign prepare \
  --root "$CAMPAIGN_ROOT" --stage match-search
```

The following sections remain a complete reference for fresh campaigns and later
stages. Do not rerun setup or earlier stages for these existing campaigns.

## 1. Prepare and upload from your Mac

Run from `src/` in the local checkout (Windows: run from Git Bash or WSL; see
[SETUP.md](../../../SETUP.md)). Replace `YOUR_NETID` and choose a **new**
revision directory. Skip this section when continuing an existing campaign.

```bash
cd /BASE_REPO/src
NETID=YOUR_NETID
REVISION=hardware_v1

# The setup helper requires this parent directory to exist.
ssh "$NETID@login.cs.duke.edu" "mkdir -p /usr/project/xtmp/$NETID/ECE459"

# Upload code/configs, install dependencies, and prepare pilot; no submission.
bash decision_making/cluster/setup_hardware.sh "$NETID" "$REVISION"
ssh "$NETID@login.cs.duke.edu"
```

The existing generated hardware configs are reused. To create different bounds,
follow [HARDWARE_CURRICULUM.md](HARDWARE_CURRICULUM.md) before setup. Add
`--with-matches` to the hardware preset generator to enable matches in a new full
campaign. Alternatively, use the match configuration generator in section 11. Do not replace
measured bounds with guessed values. The helper refuses an existing destination;
a failed setup is retained, so use a new revision name when retrying setup.

Keep each campaign checkout unchanged through final testing. The helper changes
only the uploaded configuration's concurrency to 9 before freezing it. Python
3.10+, remote rsync, SSH access, and package installation access must be available.

## 2. Initialize your cluster shell

Run this after each new SSH login, using the same revision as above. For an
existing campaign, point these variables at its actual checkout and campaign root.
Sections 2–12 and the monitoring commands run on the cluster (Linux).

```bash
NETID=YOUR_NETID
REVISION=hardware_v1
cd "/usr/project/xtmp/$NETID/ECE459/$REVISION"
export REPO_ROOT="$PWD"
export PYTHON="$PWD/.venv/bin/python"
export CAMPAIGN_ROOT="$PWD/decision_making/runs/hardware_campaign"

"$PYTHON" -m decision_making.cluster.campaign status --root "$CAMPAIGN_ROOT"
squeue -u "$USER"
```

Use the following commands **stage by stage**, not as one unattended script.
After each prepare, copy and execute its printed `sbatch ...` command in this
cluster shell, exactly once. It supplies the correct array size and resources.
Wait for all tasks in that stage to report `complete` before collecting. A job
leaving `squeue` alone does not establish success.

The pilot was already prepared by setup. Preparing it again is safe and reprints
its submission command; submitting it twice is not. For an already-running
campaign, resume at its first unfinished stage and do not resubmit active tasks.

## 3. `pilot`

Review timing and trainer summaries before committing to the full search.

```bash
STAGE=pilot
"$PYTHON" -m decision_making.cluster.campaign prepare \
  --root "$CAMPAIGN_ROOT" --stage "$STAGE"
```

Run the printed `sbatch` command once, then monitor:

```bash
squeue -u "$USER"
"$PYTHON" -m decision_making.cluster.campaign status --root "$CAMPAIGN_ROOT"
```

After every task in this stage is `complete`:

```bash
"$PYTHON" -m decision_making.cluster.campaign collect \
  --root "$CAMPAIGN_ROOT" --stage "$STAGE"
"$PYTHON" -m decision_making.cluster.campaign report --root "$CAMPAIGN_ROOT"
```

## 4. `interception-search`

The two Optuna trials run sequentially inside one array task.

```bash
STAGE=interception-search
"$PYTHON" -m decision_making.cluster.campaign prepare \
  --root "$CAMPAIGN_ROOT" --stage "$STAGE"
```

Run the printed `sbatch` command once, then monitor:

```bash
squeue -u "$USER"
"$PYTHON" -m decision_making.cluster.campaign status --root "$CAMPAIGN_ROOT"
```

After every task in this stage is `complete`:

```bash
"$PYTHON" -m decision_making.cluster.campaign collect \
  --root "$CAMPAIGN_ROOT" --stage "$STAGE"
"$PYTHON" -m decision_making.cluster.campaign report --root "$CAMPAIGN_ROOT"
```

## 5. `interception-confirm`

The selected configuration is retrained with three fresh training seeds.

```bash
STAGE=interception-confirm
"$PYTHON" -m decision_making.cluster.campaign prepare \
  --root "$CAMPAIGN_ROOT" --stage "$STAGE"
```

Run the printed `sbatch` command once, then monitor:

```bash
squeue -u "$USER"
"$PYTHON" -m decision_making.cluster.campaign status --root "$CAMPAIGN_ROOT"
```

After every task in this stage is `complete`:

```bash
"$PYTHON" -m decision_making.cluster.campaign collect \
  --root "$CAMPAIGN_ROOT" --stage "$STAGE"
"$PYTHON" -m decision_making.cluster.campaign report --root "$CAMPAIGN_ROOT"
```

## 6. `parents`

Review qualification and `target_met`. No qualifying parent blocks return search.

```bash
STAGE=parents
"$PYTHON" -m decision_making.cluster.campaign prepare \
  --root "$CAMPAIGN_ROOT" --stage "$STAGE"
```

Run the printed `sbatch` command once, then monitor:

```bash
squeue -u "$USER"
"$PYTHON" -m decision_making.cluster.campaign status --root "$CAMPAIGN_ROOT"
```

After every task in this stage is `complete`:

```bash
"$PYTHON" -m decision_making.cluster.campaign collect \
  --root "$CAMPAIGN_ROOT" --stage "$STAGE"
"$PYTHON" -m decision_making.cluster.campaign report --root "$CAMPAIGN_ROOT"
```

## 7. `return-search`

Transfer and scratch workers can run concurrently; each worker runs its own trials sequentially.

```bash
STAGE=return-search
"$PYTHON" -m decision_making.cluster.campaign prepare \
  --root "$CAMPAIGN_ROOT" --stage "$STAGE"
```

Run the printed `sbatch` command once, then monitor:

```bash
squeue -u "$USER"
"$PYTHON" -m decision_making.cluster.campaign status --root "$CAMPAIGN_ROOT"
```

After every task in this stage is `complete`:

```bash
"$PYTHON" -m decision_making.cluster.campaign collect \
  --root "$CAMPAIGN_ROOT" --stage "$STAGE"
"$PYTHON" -m decision_making.cluster.campaign report --root "$CAMPAIGN_ROOT"
```

## 8. `return-confirm`

The best transfer and scratch configurations are each retrained with three fresh seeds.

```bash
STAGE=return-confirm
"$PYTHON" -m decision_making.cluster.campaign prepare \
  --root "$CAMPAIGN_ROOT" --stage "$STAGE"
```

Run the printed `sbatch` command once, then monitor:

```bash
squeue -u "$USER"
"$PYTHON" -m decision_making.cluster.campaign status --root "$CAMPAIGN_ROOT"
```

After every task in this stage is `complete`:

```bash
"$PYTHON" -m decision_making.cluster.campaign collect \
  --root "$CAMPAIGN_ROOT" --stage "$STAGE"
"$PYTHON" -m decision_making.cluster.campaign report --root "$CAMPAIGN_ROOT"
```

## 9. `pool`

Review validation results, exclusions, and `target_met` before final testing. Freeze your selection here.

```bash
STAGE=pool
"$PYTHON" -m decision_making.cluster.campaign prepare \
  --root "$CAMPAIGN_ROOT" --stage "$STAGE"
```

Run the printed `sbatch` command once, then monitor:

```bash
squeue -u "$USER"
"$PYTHON" -m decision_making.cluster.campaign status --root "$CAMPAIGN_ROOT"
```

After every task in this stage is `complete`:

```bash
"$PYTHON" -m decision_making.cluster.campaign collect \
  --root "$CAMPAIGN_ROOT" --stage "$STAGE"
"$PYTHON" -m decision_making.cluster.campaign report --root "$CAMPAIGN_ROOT"
```

## 10. `test`

Report final-test results without selecting another policy using those results.

```bash
STAGE=test
"$PYTHON" -m decision_making.cluster.campaign prepare \
  --root "$CAMPAIGN_ROOT" --stage "$STAGE"
```

Run the printed `sbatch` command once, then monitor:

```bash
squeue -u "$USER"
"$PYTHON" -m decision_making.cluster.campaign status --root "$CAMPAIGN_ROOT"
```

After every task in this stage is `complete`:

```bash
"$PYTHON" -m decision_making.cluster.campaign collect \
  --root "$CAMPAIGN_ROOT" --stage "$STAGE"
"$PYTHON" -m decision_making.cluster.campaign report --root "$CAMPAIGN_ROOT"
```

## 11. Add matches or import a return pool

For a **new full campaign**, use `"match": true` in its configuration. This inherits
the chosen return preset's budgets and pool sizes while supplying match defaults.
For explicit editable settings, expand a source campaign into a new config:

```bash
"$PYTHON" -m decision_making.cluster.match_campaign \
  --config /absolute/path/to/source/campaign.json \
  --output /absolute/path/to/new/match_campaign.json
```

The generator preserves historical motion-limit semantics when given a frozen
campaign. It never modifies the source. Do not add match stages to an already
frozen old campaign; import its exported return pool into a new root instead.

For the newer hardware campaign, use the compatible config in
`hardware_v2/decision_making/runs/match_configs/hardware.json`. After return
selection and testing, set the two checkout paths to match your cluster layout
and import the finished pool:

```bash
base="/usr/project/xtmp/$NETID/ECE459"
return_checkout="$base/hardware_v1"
cd "$base/hardware_v2"
export REPO_ROOT="$PWD"
export PYTHON="$PWD/.venv/bin/python"
export CAMPAIGN_ROOT="$PWD/decision_making/runs/match_hardware"

"$PYTHON" -m decision_making.cluster.campaign from-pool \
  --pool "$return_checkout/decision_making/runs/hardware_campaign/pool/export/pool.json" \
  --config "$PWD/decision_making/runs/match_configs/hardware.json" \
  --root "$CAMPAIGN_ROOT"
```

The importer verifies compatibility and checksums, copies the selected parents,
and prepares `match-pilot`. It prints its submission command without submitting.
Do not repeat this import for `match_legacy`: that import is already complete.

## 12. Run the five match stages

Use the same prepare → submit → wait → collect loop for each stage in this order:

| Stage | What to inspect before continuing |
|---|---|
| `match-pilot` | Both branches train successfully; timing, initialization metrics, checkpoint compatibility |
| `match-search` | Per-parent transfer searches and scratch search all finish |
| `match-confirm` | Transfer and scratch finalists retrained with the configured fresh seeds |
| `match-pool` | Validation wins/draws/losses, goal difference, branch comparison, exclusions, `target_met` |
| `match-test` | Held-out outcomes; do not change selection using these results |

Set `STAGE` to the next stage only after collecting its predecessor:

```bash
STAGE=match-search
"$PYTHON" -m decision_making.cluster.campaign prepare \
  --root "$CAMPAIGN_ROOT" --stage "$STAGE"
# Execute the printed sbatch command once, then wait for completion.
"$PYTHON" -m decision_making.cluster.campaign status --root "$CAMPAIGN_ROOT"
# Only when every task in this stage is complete:
"$PYTHON" -m decision_making.cluster.campaign collect \
  --root "$CAMPAIGN_ROOT" --stage "$STAGE"
"$PYTHON" -m decision_making.cluster.campaign report --root "$CAMPAIGN_ROOT"
```

Inspect `STAGE/comparison.json` for pilot/search/confirm/pool and
`match-pool/export/pool.json` for the selected policies. An empty qualifying pool
blocks `match-test`; thresholds are never silently relaxed. See
[MATCH_CAMPAIGNS.md](MATCH_CAMPAIGNS.md) for configuration and metric details.

## 13. Inspect and download the results

On the cluster:

```bash
cat "$CAMPAIGN_ROOT/parents/export/pool.json"
cat "$CAMPAIGN_ROOT/pool/export/pool.json"
cat "$CAMPAIGN_ROOT/test/test_report.json"
"$PYTHON" -m decision_making.cluster.campaign report \
  --root "$CAMPAIGN_ROOT" > "$CAMPAIGN_ROOT/report.txt"
```

| Artifact relative to `CAMPAIGN_ROOT` | Meaning |
|---|---|
| `campaign.json` | Frozen resolved configuration and code fingerprint |
| `STAGE/tasks.json` | Prepared task manifest |
| `STAGE/task_0000/attempt_0000/` | Attempt status, results, and training/evaluation artifacts |
| `STAGE/collected.json` | Completed stage output used by downstream stages |
| `parents/export/` | Selected interception checkpoints and provenance |
| `pool/export/` | Selected return checkpoints (`policy_00.pt`, etc.) and `pool.json` |
| `test/test_report.json` | Untouched return final-test evaluation |
| `imported_parents/` | Verified parent copies for a campaign started from a pool |
| `match-pilot/comparison.json`, `match-search/comparison.json`, `match-confirm/comparison.json`, `match-pool/comparison.json` | Both branches, initialization metrics, learning-curve paths, inherited/new steps |
| `match-pool/export/` | Selected match policies and provenance |
| `match-test/test_report.json` | Held-out match results and frozen-pool checksum |

In a **local terminal** (not the SSH shell), from `src/`.

macOS:

```bash
NETID=YOUR_NETID
REVISION=hardware_v1
REMOTE_ROOT="/usr/project/xtmp/$NETID/ECE459/$REVISION/decision_making/runs/hardware_campaign"
LOCAL_RESULTS="decision_making/runs/downloaded_$REVISION"
mkdir -p "$LOCAL_RESULTS"

# Copy the full campaign, including reports, provenance, logs and checkpoints.
# This can be large; it also preserves results from temporary cluster storage.
rsync -av "$NETID@login.cs.duke.edu:$REMOTE_ROOT/" "$LOCAL_RESULTS/"

# Replay the first selected return policy on macOS.
mjpython -m decision_making.visualization.view_policy "$LOCAL_RESULTS/pool/export/policy_00.pt" --speed .5
```

Windows: run the lines up to `rsync` from Git Bash or WSL (also from `src/`), then
replay in PowerShell:

```powershell
python -m decision_making.visualization.view_policy decision_making/runs/downloaded_hardware_v1/pool/export/policy_00.pt --speed .5
```

For matches, set `REMOTE_ROOT` to the `hardware_v2/.../match_legacy` or
`match_hardware` campaign and replay `"$LOCAL_RESULTS/match-pool/export/policy_00.pt"`.
An imported match campaign does not contain the earlier interception/return stages;
inspect its `imported_parents`, `match-pool`, and `match-test` artifacts instead.

Downloaded manifests retain their original absolute cluster paths. Use the copied
checkpoint path explicitly for local playback. If no policies qualify, there will
be no `policy_00.pt`; inspect the exclusion report. This pipeline ends at simulation
validation and playback. Hardware deployment of twelve-input return policies needs
the separate runtime/export work described in [HARDWARE_CURRICULUM.md](HARDWARE_CURRICULUM.md).

## Monitoring and recovery commands

From the cluster checkout, replace the example job ID and task index:

```bash
JOB_ID=123456
TASK_INDEX=0
squeue -j "$JOB_ID"
sacct -j "$JOB_ID" --format=JobID,State,Elapsed,ExitCode
# Ctrl-C stops following the log, not the job.
tail -n 80 -f "campaign_${JOB_ID}_${TASK_INDEX}.out"
tail -n 80 "campaign_${JOB_ID}_${TASK_INDEX}.err"
```

For a failed/interrupted task, first establish that its old SLURM job has stopped.
Set the failed stage and index below. These resources match the compact CPU setup;
retain any resource overrides from the original submission as needed.

```bash
STAGE=interception-confirm
TASK_INDEX=0
sbatch -p compsci --cpus-per-task=2 --mem=8G --time=1-00:00:00 \
  --array="$TASK_INDEX" decision_making/cluster/campaign.sbatch \
  --root "$CAMPAIGN_ROOT" --stage "$STAGE" --retry
```

A retry starts a new attempt from the task's original initialization; it does not
resume an unfinished checkpoint. Earlier attempts remain available. After all tasks
finish, collect the stage normally. Completed tasks cannot be rerun, and collection
refuses incomplete/failed tasks. Do not bypass code-fingerprint or quality failures;
use a new checkout/campaign for changed source or experiment settings.

For extending completed training, importing old standalone runs, or starting a
return campaign from an exported interception pool, use the separate commands in
[CAMPAIGNS.md](CAMPAIGNS.md). Those are optional branches, not steps in this fresh
compact campaign. The larger default campaign and standalone Optuna sweep also have
different trial counts; do not apply the compact workload table to them. Scripted
match continuation is implemented; self-play remains future work.

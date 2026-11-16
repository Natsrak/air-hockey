# Cluster pipeline: hardware curriculum

This is the end-to-end runbook for the **compact hardware campaign** currently
configured locally in `decision_making/runs/hardware_config/campaign.json`.
Checked against the local scripts on November 16, 2026; this document does not
assert which jobs are currently running on the cluster. The frozen
`CAMPAIGN_ROOT/campaign.json` is authoritative for an existing run.

## Pipeline at a glance

```mermaid
flowchart TD
    A["Mac: hardware configs + source"] --> B["New cluster checkout + Python environment"]
    B --> C["pilot: interception + return smoke runs"]
    C --> D["interception-search: 2 PPO trials"]
    D --> E["interception-confirm: best config × 3 fresh seeds"]
    E --> F["parents: validate and select up to 1 parent"]
    F --> G["return-search: 2 transfer trials per parent"]
    G --> H["return-search: 1 scratch trial"]
    H --> I["return-confirm: best transfer + best scratch × 3 seeds"]
    I --> J["pool: validate and select up to 2 return policies"]
    J --> K["test: evaluate frozen pool on untouched seeds"]
    K --> L["Download reports + checkpoints; replay locally"]
```

Every stage follows this control loop. Preparation prints the exact submission
command; **it does not submit anything**. Collection gates the next stage.

```mermaid
flowchart LR
    P["prepare"] --> S["Run printed sbatch command once"]
    S --> W["Wait; inspect status and logs"]
    W --> C["collect after all tasks complete"]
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

With one qualifying parent and all finalists available, the target training budget
is **14.02 million environment steps**, excluding evaluation and retries. Actual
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

## 1. Prepare and upload from your Mac

Run from the local repository root. Replace `YOUR_NETID` and choose a **new**
revision directory. Skip this section when continuing an existing campaign.

```bash
cd /BASE_REPO/
NETID=YOUR_NETID
REVISION=hardware_v1

# The setup helper requires this parent directory to exist.
ssh "$NETID@login.cs.duke.edu" "mkdir -p /usr/project/xtmp/$NETID/ECE459"

# Upload code/configs, install dependencies, and prepare pilot; no submission.
bash decision_making/cluster/setup_hardware.sh "$NETID" "$REVISION"
ssh "$NETID@login.cs.duke.edu"
```

The existing generated hardware configs are reused. To create different bounds,
follow [HARDWARE_CURRICULUM.md](HARDWARE_CURRICULUM.md) before setup. Do not replace
measured bounds with guessed values. The helper refuses an existing destination;
a failed setup is retained, so use a new revision name when retrying setup.

Keep each campaign checkout unchanged through final testing. The helper changes
only the uploaded configuration's concurrency to 9 before freezing it. Python
3.10+, remote rsync, SSH access, and package installation access must be available.

## 2. Initialize your cluster shell

Run this after each new SSH login, using the same revision as above. For an
existing campaign, point these variables at its actual checkout and campaign root.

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

## 11. Inspect and download the results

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
| `test/test_report.json` | Untouched final-test evaluation |

In a **local Mac terminal** (not the SSH shell):

```bash
cd /Users/karstanbock/Desktop/ECE459
NETID=YOUR_NETID
REVISION=hardware_v1
REMOTE_ROOT="/usr/project/xtmp/$NETID/ECE459/$REVISION/decision_making/runs/hardware_campaign"
LOCAL_RESULTS="decision_making/runs/downloaded_$REVISION"
mkdir -p "$LOCAL_RESULTS"

# Copy the full campaign, including reports, provenance, logs and checkpoints.
# This can be large; it also preserves results from temporary cluster storage.
rsync -av "$NETID@login.cs.duke.edu:$REMOTE_ROOT/" "$LOCAL_RESULTS/"

# Replay the first selected return policy on macOS.
.venv/bin/mjpython -m decision_making.visualization.view_policy \
  "$LOCAL_RESULTS/pool/export/policy_00.pt" --speed .5
```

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
different trial counts; do not apply this table to them.

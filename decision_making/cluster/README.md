# Cluster training and Optuna sweeps

For a diagram and the complete compact hardware-campaign command sequence, see
[PIPELINE.md](PIPELINE.md).

For four independent deeper PPO variants of velocity v2, automated stage
progression, and fresh common-suite comparison, see [DEEP_VELOCITY.md](DEEP_VELOCITY.md).

Run commands from the ECE459 repository root. These launchers reuse
`decision_making.rl.train_ppo`; they do not change training code or active runs.
CPU is the default because MuJoCo simulation is CPU-bound and the policies are
small. Resources are starting estimates, not measured requirements. Like the
EfficientNet example, each job activates the project's Python environment
(here by selecting its interpreter) and starts one Python worker through SLURM.

## Duke teammate quickstart

1. On your laptop, add `export NETID=YOUR_NETID` to your shell profile
   (`~/.zshrc` for zsh, `~/.bash_profile` for a Bash login shell, or
   `~/.bashrc` for an interactive Bash non-login shell). Replace
   `YOUR_NETID` with your Duke NetID, then open a new terminal. From your local
   ECE459 checkout, verify SSH access and complete Duke login and MFA when prompted.

   ```bash
   ssh "${NETID:?Set NETID in your shell profile}@login.cs.duke.edu"
   ```

2. On Duke, add the same export to your cluster shell profile and run it in
   the current session. SSH starts a separate shell with its own settings.
   Check that scratch is writable and create the parent directories.

   ```bash
   export NETID=YOUR_NETID  # Replace with your Duke NetID.
   scratch="/usr/project/xtmp/$NETID"
   if test -w "$scratch"; then
     mkdir -p "$scratch/ECE459" "$scratch/campaign_automation"
   else
     echo "Scratch is unavailable or unwritable: $scratch"
   fi
   ```

   If the scratch check fails, verify the path uses the NetID you logged in
   with and ask the cluster administrator about scratch access. Run `exit`
   after setup to return to your laptop.

3. From the local repo, install the external controller in your scratch
   directory. If you already have a controller with live registrations, use
   its installed version for those runs and a fresh controller home for the
   updated version. Register each campaign with only one controller.

   ```bash
   cluster="$NETID@login.cs.duke.edu"
   scratch="/usr/project/xtmp/$NETID"
   rsync -av tools/campaign_automation/{controller,refire_physics_controller,refire_physics_comparison}.py \
     "$cluster:$scratch/campaign_automation/"
   ```

4. Follow the setup steps for your campaign, such as the
   [timed velocity campaign](XY_VELOCITY_TIME.md). Generate local configs first
   and pick a fresh checkout name. The setup scripts use the exported NetID
   with `setup_hardware.sh -- NEW_DIR CONFIG_DIR --reuse-resources` and
   `setup_scoring.sh -- NEW_DIR ABSOLUTE_SOURCE_CAMPAIGN_ROOT`. Both still accept
   the positional NetID and `--netid NETID --` for one-time overrides.
   Scoring needs a readable source campaign and checkpoints. Refire needs the
   original matched campaign and its artifacts. Supply their actual paths.
   If they live under a teammate’s account, arrange read access or use a
   transferred copy whose referenced files are accessible.

5. Start the [dashboard](../../tools/campaign_dashboard/README.md) locally and
   click **Refresh from SSH**. After registering a campaign, inspect its
   [controller status](../../tools/campaign_automation/README.md) to verify the
   checkout, campaign root, and recipient. The timed automation helper defaults
   to `$NETID@duke.edu`. Set `CAMPAIGN_EMAIL` or `CAMPAIGN_AUTOMATION_DIR`
   on the cluster to override its defaults. For an SSH alias or extra remote
   directories, copy the
   [dashboard config example](../../tools/campaign_dashboard/config.example.json)
   into `.campaign-dashboard/config.json`, replace the sample values, and pass
   `--config .campaign-dashboard/config.json` to both the dashboard and model
   bundle. Add alternate controller installations to `controller_homes` to
   see their registrations.

### Reuse an authenticated Duke CS connection

From a local terminal, replace `YOUR_NETID` with your NetID and authenticate once
with Duke Duo. This creates a private SSH control socket on your Mac. SSH keeps
the connection available for an hour of idle time.

```bash
ssh -MNf -S ~/.ssh/ece459.sock -o ControlPersist=1h YOUR_NETID@login.cs.duke.edu
ssh -S ~/.ssh/ece459.sock -O check YOUR_NETID@login.cs.duke.edu
```

Use the same socket for scripted commands and checkpoint transfers. Batch mode
makes a command fail quickly if it cannot authenticate. If the control check
fails, reconnect from your terminal and complete Duo again.

```bash
ssh -S ~/.ssh/ece459.sock -o BatchMode=yes YOUR_NETID@login.cs.duke.edu 'squeue -u "$USER"'
scp -o "ControlPath=$HOME/.ssh/ece459.sock" -o BatchMode=yes \
  YOUR_NETID@login.cs.duke.edu:/absolute/path/to/checkpoint.pt /local/destination/
ssh -S ~/.ssh/ece459.sock -O exit YOUR_NETID@login.cs.duke.edu
```

Use the login node for scheduler commands, reports, and transfers. Slurm runs
training and evaluation on compute nodes. For stages that advance after you
disconnect, see the [campaign controller](../../tools/campaign_automation/README.md).
The [dashboard](../../tools/campaign_dashboard/README.md) supports its own
reusable SSH connection for read-only refreshes.

## Manual upload with an explicit host and path

Use this path for manual training or a sweep. At Duke, substitute your SSH login
and a fresh checkout under `/usr/project/xtmp/$NETID/ECE459` for the placeholders.
Create the destination directory on the cluster first. Then on your laptop:

```bash
bash decision_making/cluster/upload.sh USER@LOGIN /shared/USER/ECE459 --dry-run
bash decision_making/cluster/upload.sh USER@LOGIN /shared/USER/ECE459
ssh USER@LOGIN
```

The helper uploads `decision_making`, including simulator assets, excluding runs,
Blender files and old backups. It neither deletes remote files nor submits jobs.
Do not upload changes into a checkout used by active jobs: use a separate remote
folder per code revision. Transfer any needed checkpoint explicitly with scp/rsync.

On the cluster (load your site's Python/CUDA modules first, if required):

```bash
cd /shared/USER/ECE459
python3 -m venv .venv
.venv/bin/python -m pip install -r decision_making/cluster/requirements.txt
.venv/bin/python -m decision_making.rl.train_ppo --help
```

Use Python 3.10+ with available wheels for these dependencies. Install the site's
appropriate PyTorch build if using CUDA. No viewer or display is needed. A local
Mac virtualenv must not be copied to Linux. Optional `PYTHON=/path/to/python`
overrides `.venv/bin/python`; `REPO_ROOT` overrides the submission directory.

## Train a model

```bash
sbatch decision_making/cluster/train.sbatch \
  --config decision_making/rl/configs/return_2d.json \
  --output-root decision_making/runs/cluster
```

Pass site options **before** the script, for example `--account=ACCOUNT
--partition=PARTITION`. For the A5000 request used in the reference project:

```bash
DEVICE=cuda:0 sbatch --gres=gpu:a5000:1 decision_making/cluster/train.sbatch \
  --config decision_making/rl/configs/return_2d.json
```

Confirm that GPU type/partition exists at your school. `DEVICE=cpu` requests no
GPU by default. `--cpus-per-task` controls BLAS/PyTorch thread limits, not parallel
environments. Benchmark before allocating eight cores or a GPU to each trial.

Resume with the saved run's `config.json` and `--resume RUN/checkpoints/latest.pt`.
To extend training, copy that config and increase `training.total_steps` first.
A resume creates a fresh artifact directory and resets the simulator episode.
SLURM timeout/preemption does not guarantee a final checkpoint: only previously
saved update-boundary checkpoints survive. There is no automatic requeue/resume.
Choose the checkpoint cadence and wall time accordingly.

## Sweep locally or with one cluster worker

```bash
.venv/bin/python -m decision_making.cluster.sweep --trials 2 --total-steps 1000000
sbatch --array=0 decision_making/cluster/sweep.sbatch \
  --study-name return-v1 --trials 10 --total-steps 1000000
```

The default task is `return_2d`. Change `--config` to any supported interception
or return config. `search_space.json` covers PPO learning rate, discount, GAE,
clipping, rollout length, minibatch size, update epochs, and network width.
Copy/edit it and pass `--space` to adjust the search. Architecture/categorical
values appear JSON-encoded in Optuna; export uses the actual resolved values.

Each worker runs sequential subprocesses using its current Python. A trial has
an isolated directory with input config, experiment contract, training log, and
the trainer's usual checkpoints/metrics/source snapshots. The objective maximizes
**final** `mean_return`, which accounts for concessions in return drills; use
`--metric success_rate` for contact-focused interception. All trials share the
base training seed and development evaluation seeds. Early stopping is disabled
for equal environment-step budgets. Evaluation frequency in updates still varies
with rollout length. There is deliberately no pruning in this first implementation;
each trial trains its full budget, avoiding changes to the active PPO trainer.

Re-running the same command adds trials to the study. `--trials` is per worker,
not a global cap. A hash of the resolved base config, budget, metric and search
space is appended to the study name to prevent incompatible trials mixing.
Use a new study-name for a new code revision; code is not part of that hash.
Keep the output root and storage location stable when resuming a study.

## Parallel SLURM array

For overlapping jobs across nodes, obtain a PostgreSQL/MySQL database accessible
from compute nodes. For PostgreSQL, install `psycopg2-binary` in the virtualenv.
Set `OPTUNA_STORAGE_URL` in your shell using the connection string supplied by
your cluster administrator (avoid putting credentials in committed scripts).

```bash
# OPTUNA_STORAGE_URL must already be exported in this shell.
sbatch --array=0-7%4 decision_making/cluster/sweep.sbatch \
  --study-name return-v1 --trials 5 --total-steps 1000000
```

This attempts 40 trials, up to four workers at once. The bundled default is one worker; override the array as above. Array workers require the environment
variable, even if you pass a CLI storage URL. All workers must see the same code,
output root and database. RDB heartbeat detects stale trials when optimization
continues; interrupted trials are not automatically retried. An ordinary child
failure marks the trial failed and stops that worker; inspect `training.log`.

Without a database, use `--array=0` and one worker at a time with the default
journal. Do not assume a network mount has correct cross-node locking. The
[Optuna parallelization guide](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/004_distributed.html)
recommends RDB storage across nodes. A killed journal worker may leave a RUNNING
trial; there is no journal heartbeat recovery in this script.

## Export, retrain, and evaluate

After workers finish, use the **same** sweep arguments/storage as the search:

```bash
.venv/bin/python -m decision_making.cluster.sweep \
  --study-name return-v1 --total-steps 1000000 \
  --export-best decision_making/runs/best_return.json
sbatch decision_making/cluster/train.sbatch \
  --config decision_making/runs/best_return.json
```

Export writes a fully usable trainer config. Increase its `training.total_steps`
for a longer final run; repeat with several training seeds to assess variability.
Export requires at least one completed trial. The sweep scores the final model,
so use its `latest.pt` when reproducing that score (`best.pt` is chosen by the
trainer's success-rate metric, which may differ from the sweep objective).
Evaluate final policies on seeds unused during tuning:

```bash
.venv/bin/python -m decision_making.rl.evaluate RUN/checkpoints/latest.pt \
  --episodes 500 --seed-start 1000000 --device cpu
squeue -u "$USER"
# scancel JOB_ID     # stop a job deliberately
```

SLURM logs are in the submission directory (`train_JOB.out`,
`sweep_ARRAY_TASK.out`); trial output lives under `decision_making/runs/sweeps`.
Use shared persistent storage with sufficient space for checkpoint/source copies.

## Future self-play

`self_play.sbatch` is an explicit launcher template, not a working self-play
algorithm. It fails immediately unless `SELF_PLAY_MODULE` names an implemented
Python module accepting `--device` and your additional CLI arguments.

The existing two-mallet environment exposes four joint actions and a
robot-perspective reward. A single PPO agent controlling all four outputs can
learn to make the opponent cooperate. Before using this launcher, implement:

- A robot-only two-action wrapper that obtains opponent actions from a frozen
  policy, with explicit opponent observations and coordinate/action transforms.
- An opponent snapshot pool and sampling schedule, with no opponent gradient
  updates during a robot rollout.
- Training checkpoints containing opponent-pool metadata and sampling RNG state.
- Evaluation against fixed opponents with win/draw/loss and goal-difference metrics.

Once implemented, invoke `SELF_PLAY_MODULE=decision_making.rl.train_self_play
sbatch decision_making/cluster/self_play.sbatch ...`. That example module does
not exist yet. Scripted-opponent `match_2d` training and transfer/scratch campaigns
are available separately; see [MATCH_CAMPAIGNS.md](MATCH_CAMPAIGNS.md).

## Staged transfer campaigns

See [CAMPAIGNS.md](CAMPAIGNS.md) for interception-to-return transfer searches,
repeated-seed confirmation, common-suite validation, and diverse policy-pool
export. Start with `campaign prepare --stage pilot`; preparation only prints the
submission command. Optional dashboard dependencies are in
`requirements-dashboard.txt`.

## Patrick's return and defense campaign

Use a fresh cluster checkout with `decision_making/cluster/requirements.txt`
installed in its `.venv` and the verified `interception_top5_xy_vs_velocity_20261118`
bundle staged in `decision_making/hardware/testable_models/`. From that checkout,
prepare the manifest and register the campaign using the current controller:

```sh
name=patricks_env
root="$PWD/decision_making/runs/$name"
.venv/bin/python -m decision_making.cluster.patricks_campaign --output "$root/input.json"
.venv/bin/python -m decision_making.cluster.campaign prepare \
  --config "$root/input.json" --root "$root" --stage pilot
python3 "$CONTROLLER_HOME/controller.py" start --name "$name" \
  --repo "$PWD" --root "$root" --email "$NETID@duke.edu"
```

The controller runs pilots, 54 paired search trials, 18 confirmation runs,
validation, and held-out testing. All jobs, including controller callbacks,
request eight CPUs. Slurm manages array concurrency and uses the partition's
default wall time. To retry an index, use the stage's printed `sbatch` command
with `--array=INDEX` and append `--retry` to the script arguments. Keep
`--cpus-per-task=8` and check the previous attempt's scheduler state first.
Use `--smoke` with a separate root for the four short workflow checks.

The dashboard shows curriculum phase, return and defense outcomes, and separate
results for crawl-speed feeds below and above 0.20 m/s. The validation report
freezes the winner and exports its checkpoint if a policy qualifies. The test
report contains matched defense-mode comparisons and reports whether each
scratch/transfer comparison used the same recipe. The search report contains
the scratch/transfer comparisons matched on PPO settings and architecture.

## Back-wall return sweep

The `return-back-wall` workflow uses indexed Slurm tasks and the existing
campaign controller. Its stages are `return-search`, `return-confirm`,
`validation`, and `test`. The validation collection contains three-seed
recipe averages, paired transfer-minus-scratch results, and the selected
recipes. The test collection contains the separate held-out results.

With the ranked XY interception bundle available, generate the campaign input
with `python -m decision_making.cluster.return_campaign --output PATH`. Use
`--smoke` for a separate two-task pilot. Prepare the production `return-search`
stage with `campaign prepare`, then register it once with the controller.
To retry a failed index, submit the same stage and index with `--retry` after
checking its Slurm state and logs, then resume the controller if it has stopped.

The Duke production registration is `return_back_wall_20261122_02` in
`campaign_automation_corrected_20261117`, with checkout
`/usr/project/xtmp/kdb98/ECE459/return_back_wall_20261122_02`. Smoke array
`13898948` passed and production search array `13898958` was submitted.
The campaign dashboard discovers the registration on refresh. The installed
controller includes staged metadata in its fingerprint, so exported metadata
was archived under `verification/staged-metadata` after preparing the manifests.

## Goal-mouth aim comparison

Run `python -m decision_making.cluster.return_aim_campaign --bundle BUNDLE --output CONFIG`
with the ranked back-wall return bundle. The workflow pairs a zero aim payout
with a +5 payout for each of four parent checkpoints and three training seeds.
Both arms train with a 0.70 rejection cost per simulated second, and evaluation
uses the zero aim payout and the same rejection cost for every actor.

Prepare `return-confirm` with the existing `campaign prepare` command. Use
`--smoke` with the generator to produce a separate `pilot` campaign. The
production controller advances through `return-confirm`, `validation`, and
`test`. Validation selects recipes by goal difference per 100 episodes. Test
reports include the frozen selection, each matched difference, shot breakdowns,
and the four original parents.

The Duke registration is `return_goal_aim_20261123_01` in the corrected campaign
controller. Smoke array `13902768` passed. Production array `13902771` covers
all 24 runs with eight CPUs per task and no array throttle.

## Scoring-feed curriculum

Run `python -m decision_making.cluster.return_aim_campaign --scoring-curriculum --output CONFIG`
with the downloaded aim/control finalist bundles available. On the cluster,
pass the two staged directories with repeated `--bundle` options. The generator
checks checkpoint hashes and deduplicates the shared finalist.

Both arms use the standard reward with a 0.70 rejection cost per simulated
second and zero aim payout. The control always samples standard shots. The
curriculum arm uses 70%, 35%, and 15% easy scoring feeds in the first three
phases, then standard shots only for the final quarter of training. Phase
selection is based on the transition count at each reset. Evaluation always
uses standard feeds.

Prepare and register `return-confirm` after the two-task `--smoke` pilot. The
production manifest contains 54 matched runs with eight CPUs per task and no
array throttle. Validation freezes the recipe ranking before held-out testing
of all trained actors and all nine frozen parents.

The Duke registration is `return_scoring_curriculum_20261123_01`. Smoke
array `13904662` passed, and production array `13904708` contains the 54
training runs.

## Near-miss reward comparison

The `return_near_miss_campaign` generator uses the same two downloaded bundles
as the scoring curriculum and accepts its frozen campaign root via
`--upstream`. It adds up to +1 for an outgoing puck that the paddle touched
before it hit the opponent end wall within 100 mm of the goal opening. The
existing aim payout is preserved per parent. The common evaluation recipe
disables both shaping payouts.

The workflow runs 27 near-miss treatments and nine fresh controls. Training,
validation, and held-out evaluation proceed independently. The final
`comparison` stage waits for the curriculum reports, verifies 18 reused
controls against the frozen configs and checkpoint provenance, and reports
matched differences by parent, seed, and shot direction. Register this
campaign with a controller that supports `workflow.stage_dependencies`.

The Duke registration is `return_near_miss_20261123_01`. Smoke array
`13905785` passed, and production array `13906456` contains the 36
training tasks. The registration uses the controller copy in the checkout's
`verification/` directory and the existing corrected controller state home.

## Scripted refire comparison

Generate the campaign with `python -m decision_making.cluster.return_refire_campaign --output CONFIG`.
Supply the two aim-experiment bundles with repeated `--bundle` arguments and the
five-model curriculum/near-miss bundle with `--finalists` when using staged copies.
Use `--smoke` and prepare `pilot` to verify one training pair and a forced wall
hit before registering the production `return-confirm` stage.

The workflow trains 84 paired policies from 14 parents. Validation ranks
recipes on refire goal difference, and held-out testing evaluates every trained
and frozen parent policy on both drills. The `drill_reports` in the collected
reports contain matched differences by parent, seed, cohort, and opening feed.
Post-refire outcome rates are conditional on at least one relaunch.

The Duke registration is `return_refire_20261124_01`. Smoke array `13926174`
passed, and production array `13926181` contains the 84 training tasks.

Replay the corrected-physics top five on fresh mirrored openings with
`python -m decision_making.cluster.return_shot_diagnostic --bundle BUNDLE --output RUN_DIR`.
The bundle is the downloaded corrected-refire export with its checkpoint manifest.
Use `--archive` to pass a frozen campaign root when the collected Duke files are
available. By default the command uses the local dashboard artifact cache.
The output contains the frozen suite, per-actor episode records, paired
differences, and a report of weak opening groups on both drills.

The `return_refire_focus` generator prepares a matched follow-up from the frozen
corrected `:27` checkpoint. Run it with `--audit-only --audit DASHBOARD_CACHE
--output SEED_AUDIT` to check the proposed seed blocks. Generate the smoke and
production configurations with `--archive-config`, `--checkpoint`, `--audit
SEED_AUDIT`, and `--output`. Add `--smoke` for the two-task pilot. The production
stages are `return-confirm` and `test`. Both arms use the original development
mixture. Held-out evaluation uses the explicit opening states frozen at
generation and writes `paired-opening-comparison.md` and the companion JSON.

Use `return_opening_goal` for the follow-up from control seed `20261232`.
It uses the same seed-audit and pilot workflow, with `--checkpoint`, `--audit`,
and `--output` for generation. Production trains, selects on validation, and
evaluates on held-out openings. It writes `paired-opening-goal.md` and JSON
reports and exports the validation-selected actor on Duke if the held-out
opening scoring and rejection checks pass.

Use `return_near_miss_diagnostic` to replay the frozen control and selected
opening-goal actor on 300 fresh shared openings. Run its `audit`, `prepare`,
four indexed `run`, and `collect` commands in order. It records the first
opponent end-wall impact before any relaunch and breaks results down by drill
and shot type. The training gate is 20% near misses among the frozen control's
unconverted refire returns.
After a passing report, use `return_opening_goal --near-miss` with a separate
seed audit and `--diagnostic-report`. This variant pays the opening near-miss
bonus before the refire and writes the paired opening near-miss reports.

Use `return_opening_goal --opening-only` to compare normal refire training
with training that terminates at the first would-be relaunch. Both arms use
half the parent learning rate and the same rejection cost. Development,
validation, and test use the normal drills. The paired report includes opening
opportunities per million training transitions.

Use `return_refire_benchmark` to compare the eleven frozen exports on shared
openings. Its `inventory` command verifies checkpoint and NPZ provenance and
audits seeds. Then `prepare` freezes the openings, the indexed `run` tasks
replay each actor and condition, and `collect` writes the ranking and paired
intervals. Prepare a separate `--smoke` run before the full replay.

## Matched position / arrival-velocity comparison

The `action-interface` kind extends the existing fixed-comparison workflow. It
uses paired scratch seeds 101/102/103, 4×128 networks, and exactly 1,000,000 PPO
transitions in each of interception and return (12,000,000 total). Both conditions
use 0.5 rejection cost per simulated second and zero-cost task evaluation. The
fixed reset mixtures begin immediately; there is no curriculum warmup.

Prepare with the existing helper, then use `campaign prepare/run-task/collect`
and the existing controller as usual:

```bash
python -m decision_making.cluster.feasible_comparison \
  --comparison-kind action-interface \
  --output decision_making/runs/xy_vs_xy_velocity_01 --seed-start 80000000
```

`--smoke` creates an explicitly nonqualifying 16-step, six-episode fixture. Never
register a smoke manifest as the production experiment. Preparation writes six
hash-verified native zero-step `.pt` inputs, matching hidden actor weights,
position outputs, and critics. Extra velocity outputs start at zero. Trained
actors are transferred only through their native adapters, never truncated.

The stages are `interception-confirm`, `interception-evaluation`, `return-confirm`,
`validation`, and `match-probe`. Intermediate `target_met` records execution
prerequisites for the controller; `qualification_status` identifies whether
performance has been assessed. Interception qualification is diagnostic. Every
seed reaches return training and the frozen match probe after successful task
execution. Final eligibility is applied only after all match probes complete.
Failed attempts remain explicit and require the existing retry mechanism.

Each seed's return critic uses the comparison-only seed `700000 + seed`, loaded
into the existing module to preserve optimizer references. Native transfers reset
exploration to 0.1 and reset optimizer, critic, and target counters. Transfer
reports preserve inherited compute and use separate preparation diagnostic seeds.
Match proxies use native return→match adapters with 12 goal-aware observations,
full-strength scripted opponents, balanced serving, and no match training.

The reserved schedule starts are 80000000 (interception development), 80010000
(return development), 80020000 (interception evaluation), 80030000 (return
validation), 80040000 (match probe), 80050000 (return preparation diagnostics),
80060000 (match preparation diagnostics), and 80070000 (unconsumed final test).
Development suites contain 100 episodes; diagnostic/validation/probe suites 300;
the reserved final test contains 600. A local audit of 21 captured campaign and
dashboard artifacts on November 18, 2026 found prior recorded schedules between
10000 and 10020600, with no overlap with these reservations. These are fresh
relative to captured evidence, not a claim about uncaptured cluster experiments.

Native `evaluation_suite_id` values stay intact. The verified `task_suite_id`
removes only action version/mode from task context; the full physical/task
settings and explicit reset schedule remain hashed. The existing dashboard can
group the two native interfaces only when this contract verifies, and displays
condition labels. `comparison.json` retains all final actors, paired differences,
seed variation, and separate episode-bootstrap intervals. Training CSVs separate
task reward and rejection cost; `training_episodes.jsonl` preserves episode diagnostics. The downloader exports
native return actors, retaining v4 `.pt` files with an explicit unsupported NumPy
export status. Simulation eligibility is not hardware certification.

Use a fresh checkout under
`/usr/project/xtmp/kdb98/ECE459/action_space_comparisons/xy_vs_xy_velocity_01`
and register through
`/usr/project/xtmp/kdb98/campaign_automation_corrected_20261117`.
Update the category README with campaign path, recipe, registration, and actual
job IDs after submission. Uploads require explicit user approval. Do not modify
historical checkouts, frozen campaigns, or `learning_followup_20261117_01` jobs.

## Stage-wise action-interface re-sweeps

New environments use the canonical `MotionLimits` defaults: **1.5 m/s speed,
11 m/s² CoreXY motor acceleration, 11 m/s² X acceleration, and 7 m/s² Y
acceleration**. Fresh velocity campaigns inherit these defaults. New fixed action
comparisons explicitly record `motion_profile: tuned-11-11-7`; historical fixed
manifests without that profile retain their 7/7/7 recipe. Checkpoints retain
explicit saved limits, and legacy motor-only checkpoint loading preserves its
original envelope. The scripted opponent retains its separate 1.5 m/s / 7 m/s²
settings. No hardware command is part of generation or training.

Use the existing helper's opt-in search mode for scratch comparisons:

```bash
python -m decision_making.cluster.feasible_comparison \
  --comparison-kind action-interface --search --seed-start 90000000 \
  --output decision_making/runs/xy_vs_xy_velocity_resweep_01
```

The frozen manifest declares search before both interception and transferred
return. Existing fixed comparisons and penalty experiments keep their own
contracts; `--search` does not silently change them. No separate runner or
submission chain is generated. Use the existing controller once per campaign.

Interception uses 48 shared configurations (12 each of 2×32, 2×64, 2×128, 4×128),
three tuning seeds 201/202/203, and both native interfaces. The first three recipes
per architecture anchor current PPO/std 0.1, current PPO/std exp(-0.5), and the
saved successful position-policy PPO/std exp(-0.5). The remaining proposals are
frozen deterministic random samples. Search includes initial/reset std, learning
rate, gamma, GAE, clipping, rollout size, batch size, and update epochs; exploration
remains trainable. Both interfaces receive identical proposals and seed budgets.

Rank final interception actors on a dedicated 300-episode tuning suite using mean
success across all three seeds. Carry the union of the top two recipes per
interface into return search for both interfaces, without a performance gate.
Each parent branch receives 48 return PPO/exploration configurations, three tuning
seeds, both interfaces, and one million transitions per run. Return inherits its
parent architecture and actor, with a fresh optimizer/critic and sampled reset
std. Critic seeds depend only on the training seed. All selection uses exact
final actors and complete seed groups; no pruning or favorable seed selection.

Return tuning ranks complete pipelines on a separate 300-episode suite by mean
unshaped reward, then successful returns, fewer concessions, fewer rejections,
and stable ID. Freeze one winner per interface and one jointly selected shared
pipeline. Refit from scratch on fresh seeds 401–405, deduplicating identical
pipelines and shared interception parents. Shared selection maximizes pooled
return, breaking ties by the worse-condition mean, rejection, and stable ID.

Canonical stages, in order:

`interception-search → interception-evaluation → return-search → selection →
interception-confirm → parents → return-confirm → validation → match-probe`

Interception search allocates 288 million transitions; return search up to 1.152
billion; fresh confirmation up to 40 million: **at most 1.48 billion**, excluding
explicit retries. No array throttle is set. Execution failures keep the standard
blocking/retry behavior and are never silently replaced or dropped. Inherited
compute is recorded separately from new training.

Reserve ten disjoint seed blocks at 90000000 + 10000×index: interception and return
development (100 episodes each), interception and return tuning ranking,
confirmed interception diagnostics, return validation, match probe, return
preparation, match preparation (300 reserved episodes each), and final testing
(600 reserved episodes, unconsumed). Audit captured reservations before rollout.
Development evaluation records the actual step-zero actor. Match probing is
frozen, balanced serving, and uses native evaluation-only proxies with no match
training. Validate each final actor and its own frozen pre-return initialization;
probe every actor before applying the existing simulation eligibility criteria.

The standard dashboard retains native suite IDs, verifies shared task suite IDs,
and shows recipe/parent, architecture, tuning versus confirmation, both comparison
views, and physical limits. Final inventories retain every native return actor,
including v4 `.pt` files with unsupported NumPy export. Historical 7/7 campaigns
have different dynamics and must not be presented as a matched tuning control.

`--smoke --search` runs a tiny, explicitly nonqualifying fixture through all nine
stages. It is a local/runtime verification tool, not a production registration.

Large re-sweeps share repeated evaluation identity evidence in collected reports.
The dashboard collector compacts large JSON manifests and keeps all development
evaluation rows, curve endpoints, and up to 64 evenly spaced training rows per
CSV. Sampling provenance is included in the snapshot; complete CSVs and per-task
evaluation reports remain unchanged on the cluster. Large-search collection has
a bounded 256 MB snapshot limit and accepts bulk manifests up to 128 MB.

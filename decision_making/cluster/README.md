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

## Upload and prepare once

Replace the host/path placeholders with your school's values. SSH access, account,
partition, modules and storage quotas are site-specific; none are assumed here.
On the cluster, create `/shared/USER/ECE459` first. Then on your laptop:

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

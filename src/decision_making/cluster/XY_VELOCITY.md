# XY and arrival-velocity curriculum

The version-5 policy outputs normalized `[x,y,vx,vy]`. Position maps to the
trained workspace. Velocity maps to m/s and is uniformly scaled to respect
`max(abs(vx+vy), abs(vx-vy)) <= motor_speed`. These are paddle arrival velocities,
not outgoing puck velocities. The planner chooses arrival time, follows a cubic,
then brakes and holds. Rejected commands preserve the previous trajectory.
Existing version-3/4 policies retain their original interfaces.

## Generate and upload

From `src/` (same on macOS and Windows):

```sh
python -m decision_making.cluster.velocity_curriculum
```

Then upload, also from `src/` (Windows: run from Git Bash or WSL):

```sh
bash decision_making/cluster/setup_hardware.sh NETID xy_velocity_v1 \
  decision_making/runs/xy_velocity_v1_config
```

The optional third setup argument selects the configuration directory and enables
benchmark-first setup. Existing two-argument invocations retain the legacy pilot
preparation workflow. The destination must be new. Setup uploads, installs, and
prints commands; it does not submit jobs. No SSH access is needed for local tests.

On the cluster, follow the setup output to submit the serial reference and
2/4/8-CPU benchmark jobs. Wait for all four, then use `benchmark_velocity --select`
to write `xy_velocity_v1_selected.json`. This selects the smallest CPU allocation
within 10% of the fastest total measured time across all three stages. Benchmark
budgets must match. Defaults use 20,480 transitions and 10 evaluation episodes
per stage; they are performance probes, not policy-quality qualifications.

New velocity campaigns use `slurm.concurrency: 0`, which omits the array throttle
(`--array=0-N`). Every independent task is eligible to run concurrently, subject to
Slurm resources and account limits. A positive value explicitly caps simultaneous
tasks. CPU count is per task: two concurrent eight-CPU tasks request 16 CPUs total.
Benchmark selection also applies this default to older velocity configuration
packages. Existing frozen campaigns keep their settings; on those checkouts,
remove the `%1` suffix from printed submission commands before submitting.
Do not upload changed source into an active campaign checkout.
Prepare freezes configuration and source fingerprints; do not modify that checkout
after preparation.

## Production workflow

Use the printed `campaign prepare`, `sbatch`, `status`, and `collect` commands.
Stages are:

`pilot → interception-search → interception-confirm → parents → return-search →
return-confirm → pool → test → match-pilot → match-search → match-confirm →
match-pool → match-test`

Each training run collects 2,048 total transitions per PPO update, divided among
workers. Evaluations occur every ten updates (20,480 transitions), at scratch
initialization, and at completion. Transferred initialization is evaluated by the
transfer workflow. Production development/validation/test budgets remain
100/300/600 episodes. Search configurations are seeded and frozen before workers
run; this new campaign uses predetermined random search instead of adaptive TPE.

Goal-aware observations contain goal events and score counters, not goal geometry.
`Policy.observation(..., goal_features=(scored, conceded, total_scored, total_conceded))`
accepts externally detected events. The existing camera-only interception runner
defaults these values to zero; a continuous live match deployment must supply its
scoreboard events. Export and packet conversion do not operate the gantry.

## Verification

From `src/` (same on macOS and Windows):

```sh
python -m pytest decision_making/tests/test_velocity_actions.py -q
python -m decision_making.cluster.benchmark_velocity --config-dir decision_making/runs/xy_velocity_v1_config --output decision_making/runs/local_velocity_benchmark --cpus 4
```

Reports include total wall time, allocated CPU-hours, startup, rollout,
optimization/evaluation times, and learning-curve paths. Compare equal transition
budgets: shorter per-worker rollout segments can change learning even when the
total PPO batch is fixed. Simulator limitations inherited from the original
planner approximation include serial latency, step quantization and missed steps.

## Local smoke results

On the development Mac, all three stages completed 256-transition smoke runs,
checkpoint loading, and headless playback. Both curriculum transfers and NumPy
exports were exercised in tests. These runs are intentionally too short to assess
policy quality.

| Mode | Interception | Return | Match | Total wall time |
| --- | ---: | ---: | ---: | ---: |
| Serial reference | 2.61 s | 4.27 s | 8.56 s | 15.44 s |
| Two rollout workers, four evaluation-worker limit | 6.34 s | 7.24 s | 9.51 s | 23.08 s |

Only two evaluation episodes were used in these smoke runs, so at most two
evaluation workers actually ran. Process startup dominates this small workload.
The numbers do not establish a production speedup or justify selecting four CPUs.
Raw reports are generated under `decision_making/runs/xy_velocity_v1_local_serial/`
and `decision_making/runs/xy_velocity_v1_local_parallel_v2/`. Use the longer cluster
benchmark before choosing production resources.

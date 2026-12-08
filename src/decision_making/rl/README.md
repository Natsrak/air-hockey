> Observation contract updated 2026-11-13: interception uses eight sensor inputs; return and match add four goal-event/score inputs. See [observation audit](OBSERVATION_AUDIT.md) for sources, limitations, and migration.

# RL environments

Run commands from `src/` with the virtual environment active (see
[SETUP.md](../../../SETUP.md)); they are the same on macOS and Windows unless
noted. Dependencies: numpy, mujoco, gymnasium, and torch for PPO; pytest for
validation. Training commands are documented below.

| Task | Import | Actions | Observations |
|---|---|---|---|
| Fixed-line, one mallet | `interception_env.Interception1DEnv` | 1 | 8 |
| XY interception, one mallet | `interception_2d_env.Interception2DEnv` | 2 | 8 |
| XY return drill, one mallet | `return_2d_env.Return2DEnv` | 2 | 12 |
| XY match, two mallets | `air_hockey_env.TwoMalletAirHockeyEnv` | 4 | 12 |

All module paths start with `decision_making.rl`. Existing names `InterceptionEnv`
and `AirHockeyEnv` remain supported. **AirHockeyEnv now has four actions and twelve
observations**, so old policies using its previous spaces must be retrained.

All actions are float arrays normalized to [-1, 1], mapped to position targets.
Malformed/nonfinite actions are rejected; finite out-of-range values are clipped.
Coordinates are meters from the robot-end bottom-left corner: +x across width,
+y toward opponent. Both players use this same world frame; there is no implicit
perspective rotation. Velocities use m/s. Default decisions are 10 physics steps
at 2 ms each (50 Hz); events are checked each physics substep.

## 1. Fixed-line interception

```python
from decision_making.rl.interception_env import Interception1DEnv, analytical_action

env = Interception1DEnv()
obs, info = env.reset(seed=0)
while True:
    obs, reward, terminated, truncated, info = env.step(analytical_action(obs, env))
    if terminated or truncated:
        print(info['outcome'])
        break
env.close()
```

Only horizontal target is controlled. Y is servo-held at 0.207645 m, not
mechanically locked. The puck retains 2D motion. The CubicGantry1D planner
produces speed/acceleration-limited references for the MuJoCo mallet servo.

Default shots: vertical, x uniform across configured motion limits, y=0.65 m,
speed 0.35–0.65 m/s, mallet centered at rest. `reset` accepts `puck_position`,
`puck_velocity`, and `mallet_x`. Custom angled shots may bounce or be unreachable.
First puck–mallet contact terminates with +1; passing behind the mallet by the
sum of radii terminates with -1. Otherwise reward is zero. Three seconds without
either outcome truncates with zero reward. Success means contact, not a saved goal.

Observation components (float32, scaled but not clipped):

| Index | Value | Scale |
|---|---|---|
| 0 | puck x | (x-workspace midpoint)/halfwidth |
| 1 | puck y | (y-defense_y)/1.358 |
| 2–3 | puck vx, vy | / max_speed |
| 4 | mallet x | (x-workspace midpoint)/halfwidth |
| 5 | mallet y | (y-defense_y)/1.358 |
| 6–7 | mallet vx, vy | / max_speed |


The analytical baseline uses policy observations and defaults to a constant-velocity,
no-bounce crossing. An optional straight-wall reflection approximation is described below. Info exposes outcome, success, command acceptance, physical
state, target and tracking error. Optional `render_mode='human'` uses MuJoCo's
passive viewer (on macOS typically run with `mjpython`).

## 2. XY interception with one mallet

```python
from decision_making.rl.interception_2d_env import Interception2DEnv

env = Interception2DEnv()
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step([0.0, 0.0])
env.close()
```

Actions are [x_target, y_target], spanning configured X limits and XML robot Y bounds. Both axes
move. This task shares the shot sampler, initial pose, rendering, contact reward,
and timeout with 1D interception. All modes use a coordinated CoreXY cubic
trajectory planner before the position servos. Miss detection uses the lowest
reachable mallet contact line or a conceded goal, NOT current mallet Y. A puck
behind the mallet may still be recovered. A shot that bounces off the robot end
outside the goal remains live until contact or timeout.

Observations: [puck x,y,estimated vx,vy, robot telemetry x,y,planned vx,vy],
in SI units. Puck velocity comes from successive sampled positions. Robot state
comes from the simulated controller, not the physical servo. Info includes outcome,
is_success, state and opponent_present=False. There is no opponent body, hidden
opponent collision, score, or automatic serve. Reset starts another incoming shot.

## 3. Return training after interception

The default training config uses the `back_wall_v1` profile. An episode ends
when either side scores or the puck hits the opponent's back wall. The six-second
horizon truncates play. Side-wall banks and robot-end rebounds stay in play. The
policy controls recovery, and each reset starts a new incoming puck.

The drill pays **+10 for scoring**, **−10 for conceding**, and **+0.25 once per
episode** on first paddle contact. Rejected policy commands cost **0.5 per
simulated second**. Center crossings remain a return diagnostic. The paddle
starts at a defensive line of **Y = 100 mm** and can move throughout its XY
workspace. Historical configs without a profile use the legacy clearance reward,
+1/−1 goals, and goal-or-timeout endings.

The observation contains the eight XY sensor values plus
`[goal_scored, goal_conceded, goals_scored_total, goals_conceded_total]` (12 total).
Goal events use the robot perspective; totals are unscaled counts since reset.
The goal is included in the terminal observation. Contact and
return flags are reward bookkeeping available only in `info`. Actions remain normalized
XY targets and always use the shared CoreXY planner. `continuous=true` is
rejected because it would introduce scripted recovery. The supplied config uses
a mixture of direct, left-bank, and right-bank shots with randomized mallet X.


```bash
python -m decision_making.rl.train_ppo --config decision_making/rl/configs/return_2d.json --device cpu
python -m decision_making.rl.evaluate path/to/checkpoint.pt --episodes 100 --seed-start 10000
```

Evaluation and training CSVs report `contact_rate`, `successful_return_rate`,
`goals_scored`, `goals_conceded`, `goal_scored_rate`, and `goal_conceded_rate`.
Goal counts are totals over evaluation episodes; goal rates are per episode.
`success_rate` and per-shot-type success rates mean successful returns for this
environment, including returns followed by a concession. Inspect concession
rate alongside success. A horizon is still reported as a timeout even if a
return occurred earlier. All episodes count as one evaluated shot.

The supplied config trains for one million environment steps with early
stopping disabled. This is a starting budget, not a demonstrated convergence
threshold. Interception checkpoints cannot be resumed directly as return policies.
Use the [transfer tool](TRANSFER_GUIDE.md) to initialize the return actor from a
compatible 2D interception checkpoint, adapt its inputs, and evaluate the baseline
before fine-tuning with a fresh critic and optimizer. Interception contact-based rewards remain unchanged; interception uses
interface version 3 and return uses version 4. Older return checkpoints require retraining.

### Patrick's return and defense drill

`patricks_env` uses the same eight SI sensor observations and two normalized XY
targets as `interception_2d`. It ends on a goal, an opponent back-wall hit, or a
stall, with a ten-second limit. The stall timer arms after the puck first reaches
0.02 m/s, so stationary starts have a chance to move. The curriculum introduces
direct feeds at 0.10–0.65 m/s, then banks, then robot-side possession and fast
goal-directed feeds.

The learned mode gives PPO every decision. The enforced mode covers the goal
when the feasibility search finds no viable intercept and hands control back
when it finds one. The search checks candidate CoreXY trajectories against
an isolated puck forecast at the decision cadence. Both modes apply the same
task rewards and charge rejected policy commands by simulated duration.

```sh
python -m decision_making.rl.train_ppo --config decision_making/rl/configs/patricks_env.json
python -m decision_making.rl.evaluate CHECKPOINT --shot-type crawl_direct
```

See the [cluster campaign](../cluster/README.md#patricks-return-and-defense-campaign)
for matched scratch and transfer runs.

## 4. Two-mallet match

```python
from decision_making.rl.air_hockey_env import TwoMalletAirHockeyEnv

env = TwoMalletAirHockeyEnv()
obs, info = env.reset(options={'server': 'robot'})
# Obtain each pair from its own controller/policy in your training loop.
obs, robot_reward, terminated, truncated, info = env.step([0., -0.5, 0., 0.5])
print(info['rewards'])  # robot and opponent, equal and opposite
```

Actions: [robot x,y, opponent x,y]. Observations contain the same eight robot-side
sensor values as XY interception, followed by the same four goal features as return
(12 total). Opponent state is hidden because the current
camera runtime does not track the opponent. This is partial observation.
Robot Y limits are 0.0367–0.6423 m; opponent Y limits are mirrored at
0.7157–1.3213 m. Opponent X limits are 0.0367–0.6197 m; robot X defaults to
0.059864–0.603076 m (configurable through `limits`). Both mallets are dynamic,
collide with the puck, and receive independent position-servo commands. Robot
commands follow the CoreXY trajectory; opponent targets are applied directly.

This is a **Gymnasium joint-control interface**, not a PettingZoo multi-agent
API. The scalar reward is robot-perspective. `info['rewards']` contains the
zero-sum pair for a training loop coordinating two policies. Do not train a single
four-output PPO policy expecting it to learn two independent competitors: a
single optimizer receiving robot reward could control both mallets to help the
robot. A future opponent-policy wrapper can expose only robot actions to PPO.

Fixed stationary serves are (0.3282, 0.207645) and (0.3282, 1.150355) m.
Configure `serve_x` and `serve_offset` to match measured blue-dot coordinates.
These defaults use the XML table center and documented defensive offset, not
live calibration. Each mallet parks behind its serve point by both radii plus
`mallet_clearance` (10 mm), without overlap.

When the whole puck crosses a goal mouth, scorer gets +10 and conceder -10.
Robot reward also includes 2 times physical puck-Y displacement; opponent reward
is its negative. The conceder serves next: both mallets reset to their parks and
the puck resets stationary on that side. Scores persist. Respawn displacement
is excluded from reward. Observation contains the new serve plus the latest goal event and updated scores.
Event flags clear on the next step; scores persist until match reset. Info preserves goal_state,
goal (conceding end), scorer, server, and score. No goal terminates the match.
`max_episode_steps` truncates it; there is no score-based terminal condition.

An ordinary reset clears scores. Options: server ('robot' or 'opponent'),
puck_position, puck_velocity. Simulator time restarts on each serve, while the
match step count continues. Both policies must actively move to serve/hit the puck.

## Physics ownership and calibration limits

The canonical `physics/air_hockey.xml` contains two mallets. The shared
`AirHockeyPhysics(two_mallets=True)` loads both. Its backward-compatible default
`two_mallets=False` removes opponent body, joints and actuators before compilation;
interception environments use this default. All variants share current table
geometry; none loads the historical backup for training.

The pre-change XML was archived byte-for-byte at
`decision_making/old/air_hockey_single_mallet_before_two_player_2026-11-11.xml`;
that folder has since been removed (see [docs/ARCHIVE.md](../../../docs/ARCHIVE.md)).

The 1D cubic planner approximates zero-speed MOVE commands and preemption in
Pico firmware. Its 1.5 m/s and 7 m/s² defaults and X bounds come from interception
documentation, not current measured CONFIG. Bounds constrain references, not
actual dynamic tracking. There is no serial latency, segment scheduling, missed
steps, step quantization or feedback correction. Interception servos use nominal
critical joint damping; match servos use XML settings. These are uncalibrated.
All 2D robot tasks use `CubicGantry2D`, an SI-unit approximation of the
zero-terminal-velocity MOVE path in `gantry/trajectory.cpp` (the original
firmware, now listed in [docs/ARCHIVE.md](../../../docs/ARCHIVE.md)). It uses one arrival
time for both axes, checks motor A=X+Y and B=X-Y speed/acceleration extrema,
and checks each axis for boundary overshoot. Rejected commands leave the entire
previous trajectory running; unchanged targets do not restart it. Position and
velocity are continuous on preemption, but acceleration and jerk are not bounded
across handoffs. Python uses stricter numerical bounds than firmware tolerances.
The defaults remain 1.5 m/s and 7 m/s² per motor, not measured hardware limits.
Match opponent targets still go directly to its servos; robot planner state resets
on each serve. Only its position/velocity telemetry proxy enters observations. Geometry, contact, latency and
motion tracking must be calibrated before sim-to-real claims. See physics README.

## Validation

```sh
python -m pytest decision_making/tests -q
python decision_making/physics/generate_geometry.py --check
```

Tests cover all three Gymnasium contracts, isolation of single-mallet models,
XY motion/contact, opponent collision, mirrored controls, serve/score behavior,
planner constraints, reproducibility, and geometry. Unbounded observation spaces
produce expected checker warnings. GUI rendering is not exercised headlessly.

## Training PPO

The PPO modules and training/evaluation entry points are implemented. From
`src/`, use `--device cpu`, `--device mps` on a supported Mac, or
`--device cuda:0` on a CUDA machine. An unavailable device fails explicitly.

```sh
python -m decision_making.rl.train_ppo --config decision_making/rl/config.json --device mps
python -m decision_making.rl.evaluate decision_making/runs/RUN_NAME/checkpoints/best.pt --device cpu
```

Each invocation creates an isolated directory under `decision_making/runs`
(local run output, not in git; override with `--output-root`). It saves resolved config, source snapshots,
metadata, metrics, and checkpoints. Evaluation uses fixed seeds in a separate
environment, periodically and after the final update. Training processes the
final partial rollout and always saves `latest.pt` on normal completion.

Use `--resume PATH` with the same config, optionally increasing `total_steps`
or changing `early_stopping` settings (which resets the success streak).
Resume creates a new run directory, restores learning state/counters, and starts
a fresh episode. Checkpoints include CPU/CUDA/MPS RNG state when available;
cross-backend resume does not guarantee identical trajectories. Load only trusted
checkpoints. Slurm sweep jobs can invoke this same command with different configs.

Optional top-level `early_stopping` settings are `enabled` (default false),
`target_success_rate` (0.98), `consecutive_evaluations` (5), and `minimum_steps`
(40000). The example `rl/config.json` enables this rule. Only evaluations at or
after the minimum step count contribute to the streak; any below-target result
resets it. Unevaluated updates leave it unchanged. At 20 evaluation episodes,
0.98 requires 20/20 successes. This rule uses the same development seed set,
so separately assess generalization before declaring the task solved.

Early stopping saves `latest.pt` even between checkpoint intervals, and writes
`summary.json` with the stop reason and counters. The streak is checkpointed;
older checkpoints start at zero. A resumed checkpoint that already meets an
unchanged stopping rule exits without another update. Disabling/changing the
rule permits further training. Edits do not affect an already-running process;
Ctrl+C still does not guarantee saving unfinished work.

Progress output reports elapsed minutes, average steps/second, and an estimated
time remaining to the full step budget (early stopping can finish sooner).
`metrics.csv` records `elapsed_seconds`, `steps_per_second`, and
`estimated_remaining_seconds` each update. `summary.json` records final
`elapsed_seconds`, `steps_per_second`, and `session_environment_steps`.
Timing includes the training loop, evaluation, and checkpoint writes, but excludes
setup and environment cleanup. Each resumed invocation starts a fresh timer and
counts only its new steps for throughput. ETA can fluctuate with evaluation and
checkpoint cadence; existing runs do not gain timing retroactively.

MuJoCo simulation remains on CPU even when the neural network uses MPS/CUDA.
Benchmark CPU and accelerator runs for this small network before choosing a device.
See `TEMPLATE_GUIDE.md` for module ownership and training-state flow.

## Bank-shot curriculum and interruptible recovery

Both interception environments now accept the following optional constructor /
`environment_kwargs` settings. Existing configurations retain their original
single-shot behavior and observation sizes.

| Setting | Default | Meaning |
|---|---|---|
| `shot_mixture` | `null` | Legacy vertical shots; a nonempty weight dictionary enables verified sampling |
| `shot_speed_range` | `[0.35, 0.65]` | Total launch speed in m/s for verified sampling |
| `launch_y_range` | `[0.65, 1.15]` | Launch Y range in meters for verified sampling |
| `randomize_mallet` | `false` | Sample starting X across the configured motion limits |
| `initial_recovery_seconds` | `[0, 0]` | Physically run a centering trajectory for a sampled duration before launching the initial shot |
| `continuous` | `false` | Run repeated interception/recovery cycles within one episode |
| `shot_seconds` | `3` | Time limit per shot in continuous mode |
| `recovery_delay` | `[0.1, 0.8]` | Time after a resolved shot until the next launch, in seconds |
| `episode_seconds` | `3` | Total episode horizon; use a longer horizon for continuous drills |

Shot categories are `direct`, `left_bank`, `right_bank`, `multi_bank`, and
`corner`. Weights are normalized. Set the mixture in configuration to advance
through a curriculum; there is no automatic curriculum scheduler. Suggested
starting configurations provide 40% direct shots and 30% from each side:

```sh
python -m decision_making.rl.train_ppo --config decision_making/rl/configs/interception_1d_banks.json --device cpu
python -m decision_making.rl.train_ppo --config decision_making/rl/configs/interception_1d_recovery.json --device cpu
```

Equivalent `interception_2d_banks.json` and `interception_2d_recovery.json` files
are included. These are separate experiments; recovery changes observation
sizes, so a bank-only checkpoint cannot be resumed as a recovery policy.
Example configurations disable early stopping while establishing coverage.

The sampler uses the environment RNG and a separate single-mallet physics
instance with mallet collisions disabled. It accepts a proposal only after the
actual simulator produces the requested collision category and a crossing
inside the configured X limits at `defense_y`. Wall contacts count collision
onsets rather than consecutive contact frames. Verification does not advance
the live environment or its planner. It establishes trajectory category and
crossing position, **not dynamic reachability from a particular gantry state**.
Custom `puck_position`/`puck_velocity` overrides bypass this verification and are
labelled `custom`. `reset(options={'shot_type': 'left_bank'})` selects that
category for the episode, including subsequent launches; this requires an
enabled sampler and cannot be combined with explicit puck overrides.

Multiple banks require sufficiently fast, shallow shots and longer time limits.
For example, `shot_speed_range=[0.6, 2.0]`, `episode_seconds=6` can generate
multiple banks in single-shot mode. In continuous mode increase `shot_seconds`
instead. Corner/insert/nub contacts are a separate category. To exercise the
robot-end corners before the verification line, lower `defense_y` (for example
`0.06`) and use a suitable speed range. A default line at `0.207645` is above
those features. Impossible configurations raise an actionable error after 300
attempts, rather than silently substituting direct shots. Rejection sampling
adds reset/launch cost. All bounce behavior still depends on the uncalibrated
contact settings described in the physics README.

### Recovery semantics

A shot resolves on first mallet contact (+1), miss (-1), or shot timeout (0).
In continuous mode this starts recovery instead of ending the episode. The
controller commands the table/goal X center (clamped to motion limits) and
`defense_y`. Policy targets are ignored during this recovery interval. After the
sampled delay, a new puck is launched at the next decision boundary; the returned
observation shows that shot before the policy supplies its next target. That
next target interrupts recovery even if the mallet is still moving. Recovery is
triggered by a resolved shot, **not each 20 ms policy action**.

Only puck state is replaced between shots. Mallet position/velocity, simulation
time and active planner state carry forward. Each contact is rewarded at most
once per shot. The previous puck continues physically during the recovery gap,
but its further contacts/goals are not scored. This is a repeated-shot drill,
not a continuous rally: first contact still does not prove a successful save.
The two-mallet match's serve, goal rewards and control interface are unchanged.

The 1D controller uses its existing cubic motion planner. Every 2D mode uses
one coordinated XY planner with configured per-motor limits. Initial moving
states come from simulated recovery, including actual servo motion and planner
references. No arbitrary velocity is injected.

Continuous mode also uses eight sensor values. Recovery mode, future launch
time, shot age, and exact trajectory parameters are not actor inputs. Automatic
recovery remains a scripted training drill; it is not a deployed rally controller.

### Evaluation

`info` exposes `controller_mode`, `shot` metadata (category and, for verified
shots, wall contacts, arrival time and crossing X), cumulative `shot_counts`,
and `shot_results`. Standard evaluation and training CSVs report category counts
and category contact-success rates. Continuous `success_rate` and `timeout_rate`
use **all completed shots**, rather than the final shot's outcome or the scheduled
episode horizon. An unfinished shot at the episode horizon is excluded; use
long enough episodes and inspect `evaluated_shots`. The legacy `is_success`
field describes the most recently resolved/current shot, not whole-episode success.

Use disjoint seeds for final testing, and force each category to avoid sparse
coverage from the random mixture:

```sh
python -m decision_making.rl.evaluate PATH_TO_CHECKPOINT --shot-type left_bank --episodes 100 --seed-start 20000
```

This retains the checkpoint's motion interface and speed/launch ranges. Choosing
an infeasible category/range combination reports a sampling error. The existing
`analytical_action(obs, env)` remains the no-bounce 1D baseline; optionally pass
`wall_restitution=1.0` (or a measured normal velocity ratio) for a straight-sidewall
reflection approximation. That baseline ignores corners, tangential losses and
solver contact details, so it is not ground truth for these shots.

### Observation interface versions

Interception configurations retain `interface_version: 3` and eight inputs.
Return uses `interface_version: 4` and twelve inputs; version-3 return checkpoints
must be retrained. Do not relabel incompatible checkpoints. Loading, resume and
transfer enforce the version for each environment. The unchanged 1D exporter
continues to require version 3.

Actor transfer from non-continuous XY interception v3 to return v4 maps the eight
common sensor inputs and initializes the four goal input columns to zero. Return
to return maps all twelve inputs. Motion limits, workspace and control periods
must match. The joint-control match has no self-play adapter; `match_2d` supports PPO against a scripted opponent.

Goal switches are planned hardware capability. Simulation supplies equivalent
distinct goal events now; switch wiring, debouncing, transport and latency remain
to be integrated. No contact flags or opponent tracking have been restored.

## Scripted-opponent matches

`Match2DEnv` (`match_2d`, interface version 4) provides two robot XY actions
and the same twelve sensor/goal observations as return training. A deterministic
opponent defends predicted crossings, approaches stationary pucks, strikes toward
the robot goal, and recovers. Both mallets use bounded XY motion planners.
Opponent state is not an actor input. Its speed and acceleration are saved in
configuration/checkpoints (defaults 1.5 m/s and 7 m/s²).

Matches last 30 seconds by default, with a seeded initial server and subsequent
serves to the conceding player. Goals reward +1/-1; stalled rallies are not
respawned. Evaluation reports wins, losses, draws, goals, and score difference;
success rate means match win rate. A scheduled match ending is not a timeout
failure. Verified `return_2d` → `match_2d` transfer and staged scratch/transfer campaigns
are supported; see [match campaigns](../cluster/MATCH_CAMPAIGNS.md).

```sh
python -m decision_making.rl.train_ppo --config decision_making/rl/configs/match_2d.json
python -m decision_making.rl.evaluate PATH_TO_CHECKPOINT --episodes 100
```

Watching the policy opens a passive MuJoCo viewer. macOS:

```sh
mjpython -m decision_making.visualization.view_policy PATH_TO_CHECKPOINT
```

Windows (PowerShell):

```powershell
python -m decision_making.visualization.view_policy PATH_TO_CHECKPOINT
```

### Tuned gantry motion defaults

New runs use per-motor speed 1.5 m/s and acceleration 11 m/s², with Cartesian X acceleration 11 m/s² and Y acceleration 7 m/s². Configure these with `environment_kwargs.limits.max_speed`, `max_acceleration`, `max_acceleration_x`, and `max_acceleration_y`. The shared XY planner checks both axis limits and CoreXY motor combinations, so diagonal motion remains constrained. The 1D planner applies the smaller of the motor and X acceleration limits. Recovery uses the same robot limits; scripted-opponent parameters remain separate.

Checkpoint loaders preserve the motor-only envelope of older artifacts without axis fields. New checkpoints and exports store both axis limits; resume and actor transfer require matching motion settings. Observations, actions, and network architecture are unchanged.


## Scoring experiments and optional opponent sensing

The [A/B/C/D runbook](../cluster/SCORING_CAMPAIGNS.md) describes matched scoring
and opponent experiments with automated dependency waits. `return_bonus` defaults
to 0.25; set it to zero for goal-only fine-tuning. Return success metrics continue
to mean a successful return, not a goal. Use explicit actor transfer when changing
rewards, rather than resume.

New match presets use a training-only 50%/75%/100% opponent motion schedule over
25%/25%/50% of the budget. Remove `curriculum` for a fixed-opponent control;
loading old configs does not inject a schedule. Evaluations and ordinary playback
always use full-strength opponent settings.

Legacy matches retain twelve inputs. `observation_schema: opponent_position_v1`
opts into sixteen inputs by appending opponent table-frame X/Y, detection validity,
and age (seconds, capped at one). `environment_kwargs.opponent_sensor` records
position noise, episode bias and sustained dropout settings. These measurements
represent a planned camera capability, not exact opponent velocities or intentions.
The new shared encoder/export contract does not wire opponent detections into the
live hardware runner. Actor transfer zero-initializes the added input columns.

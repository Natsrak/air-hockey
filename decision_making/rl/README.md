# Three RL environments

Run from the repository root. Dependencies: numpy, mujoco, gymnasium, and torch
for PPO; pytest for validation. Training commands are documented below.

| Task | Import | Actions | Observations |
|---|---|---|---|
| Fixed-line, one mallet | `interception_env.Interception1DEnv` | 1 | 13 |
| XY interception, one mallet | `interception_2d_env.Interception2DEnv` | 2 | 9 |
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
| 8 | planned x | (x-workspace midpoint)/halfwidth |
| 9 | planned vx | / max_speed |
| 10 | active target x | (x-workspace midpoint)/halfwidth |
| 11 | trajectory time remaining | / 5 s |
| 12 | elapsed episode time | / episode_seconds |

The analytical baseline uses policy observations and predicts a constant-velocity,
no-bounce crossing. Info exposes outcome, success, command acceptance, physical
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

Actions are [x_target, y_target], spanning the XML robot workspace. Both axes
move. This task shares the shot sampler, initial pose, rendering, contact reward,
and timeout with 1D interception, but uses position servos directly. The 1D
trajectory planner is not applied to XY commands. Miss detection uses the lowest
reachable mallet contact line or a conceded goal, NOT current mallet Y. A puck
behind the mallet may still be recovered. A shot that bounces off the robot end
outside the goal remains live until contact or timeout.

Observations: [puck x,y,vx,vy, mallet x,y,vx,vy, elapsed/episode_seconds]. The first
eight values are raw SI units; normalize them for PPO. Info includes outcome,
is_success, state and opponent_present=False. There is no opponent body, hidden
opponent collision, score, or automatic serve. Reset starts another incoming shot.

## 3. Two-mallet match

```python
from decision_making.rl.air_hockey_env import TwoMalletAirHockeyEnv

env = TwoMalletAirHockeyEnv()
obs, info = env.reset(options={'server': 'robot'})
# Obtain each pair from its own controller/policy in your training loop.
obs, robot_reward, terminated, truncated, info = env.step([0., -0.5, 0., 0.5])
print(info['rewards'])  # robot and opponent, equal and opposite
```

Actions: [robot x,y, opponent x,y]. Observations: [puck x,y,vx,vy,
robot mallet x,y,vx,vy, opponent x,y,vx,vy], in SI units.
Robot Y limits are 0.0367–0.6423 m; opponent Y limits are mirrored at
0.7157–1.3213 m. Both X limits are 0.0367–0.6197 m. Both mallets are dynamic,
collide with the puck, and receive independent position-servo commands.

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
is excluded from reward. Observation is the new serve; info preserves goal_state,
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

The pre-change XML is archived byte-for-byte at
`decision_making/old/air_hockey_single_mallet_before_two_player_2026-11-11.xml`.

The 1D cubic planner approximates zero-speed MOVE commands and preemption in
Pico firmware. Its 1.5 m/s and 7 m/s² defaults and X bounds come from interception
documentation, not current measured CONFIG. Bounds constrain references, not
actual dynamic tracking. There is no serial latency, segment scheduling, missed
steps, step quantization or feedback correction. Interception servos use nominal
critical joint damping; match servos use XML settings. These are uncalibrated.
Neither 2D task has a CoreXY trajectory planner. Geometry, contact, latency and
motion tracking must be calibrated before sim-to-real claims. See physics README.

## Validation

```sh
.venv/bin/python -m pytest decision_making/tests -q
.venv/bin/python decision_making/physics/generate_geometry.py --check
```

Tests cover all three Gymnasium contracts, isolation of single-mallet models,
XY motion/contact, opponent collision, mirrored controls, serve/score behavior,
planner constraints, reproducibility, and geometry. Unbounded observation spaces
produce expected checker warnings. GUI rendering is not exercised headlessly.

## Training PPO

The PPO modules and training/evaluation entry points are implemented. From the
repository root, use `--device cpu`, `--device mps` on a supported Mac, or
`--device cuda:0` on a CUDA machine. An unavailable device fails explicitly.

```sh
.venv/bin/python -m decision_making.rl.train_ppo --config decision_making/rl/config.json --device mps
.venv/bin/python -m decision_making.rl.evaluate decision_making/runs/RUN_NAME/checkpoints/best.pt --device cpu
```

Each invocation creates an isolated directory under `decision_making/runs`
(override with `--output-root`). It saves resolved config, source snapshots,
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

MuJoCo simulation remains on CPU even when the neural network uses MPS/CUDA.
Benchmark CPU and accelerator runs for this small network before choosing a device.
See `TEMPLATE_GUIDE.md` for module ownership and training-state flow.

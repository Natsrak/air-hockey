# Watching trained policies

Run every command below from `src/` with the virtual environment active (see
[SETUP.md](../../../SETUP.md)). `decision_making/runs/` is local run output, not
in git. All viewers share one look from `theme.py`: teal robot mallet, coral
opponent mallet, dark table.

## Grab and throw the puck

Open a continuous MuJoCo session with a saved policy. Replace
`YOUR_RUN_DIRECTORY` with your run (same on macOS and Windows):

```sh
python -m decision_making.visualization.view_policy decision_making/runs/YOUR_RUN_DIRECTORY --interactive --checkpoint latest
```

Use regular Python for interactive mode on macOS as well as Linux and Windows.
It opens its own window on the main thread. Omit `--checkpoint latest` to load
`best.pt`, or pass a specific checkpoint file.

Press on the puck and hold the trackpad down. The puck follows the pointer
until you release. Move slowly to test tracking, flick to send a faster shot,
or stop before lifting your finger to set the puck down. You can pick it up
again while it is moving or against a rail. The policy keeps
controlling the mallet throughout. The table stays live until you close the
window. Use `--speed 0.25` to watch the physics at quarter speed.

Interactive mode supports 1D and 2D interception, continuous recovery,
2D return, and the PPO match environment. Match checkpoints retain their
configured opponent. In every interactive mode, a goal puts the puck at a
random spot clear of the walls and mallets. It respawns at rest in the two
manual modes. A goal counts only when the puck crosses the line on its own, so
a dragged puck stops on the goal line. Throw it in from there to score.

## Control the second mallet or watch two policies

The two-mallet modes use 2D interception checkpoints with eight observations,
including Campaign 2's `ppo-00` seed 402. These use plain `python` on both systems;
only the variable assignment differs.

macOS:

```sh
MODEL=../models/campaign_3/xy_selfplay185_task185_step000262144.pt
python -m decision_making.visualization.view_policy "$MODEL" --interactive_mallet
python -m decision_making.visualization.view_policy "$MODEL" --self_play
python -m decision_making.visualization.view_policy "$MODEL" --self_play --opponent OTHER_CHECKPOINT
python -m decision_making.visualization.view_policy --self_play_opponent "$MODEL" OTHER_CHECKPOINT
```

Windows (PowerShell):

```powershell
$MODEL = '../models/campaign_3/xy_selfplay185_task185_step000262144.pt'
python -m decision_making.visualization.view_policy "$MODEL" --interactive_mallet
python -m decision_making.visualization.view_policy "$MODEL" --self_play
python -m decision_making.visualization.view_policy "$MODEL" --self_play --opponent OTHER_CHECKPOINT
python -m decision_making.visualization.view_policy --self_play_opponent "$MODEL" OTHER_CHECKPOINT
```

In `--interactive_mallet`, click and drag the coral mallet through the puck to
strike it while the mouse button is held. Release during a swing to flick the
mallet. It stays in its own half. Press **M** to switch the mouse between mallet
and puck control.

In `--self_play`, the mouse controls the puck at any time. The two frozen
policies each see the puck and their own mallet from their own end of the table.
They keep playing after contact. The first checkpoint is the learner for the
start sampler and reward display. Rallies use the task 185 training rules,
including slow wide serves, wall feeds and stationary corner starts. Wall feeds
and stationary starts always spawn on the teal learner's half. The learner
stays at the same end in the viewer until you press **Tab**. Training still
alternates sides. The scoreboard shows the current reward and previous ending.
Press **1** for a regular serve, **2** for a side-rail feed, **3** for an end-rail
feed, or **4** for a stationary corner puck. **N** starts another sampled rally
and **Tab** switches the learner's end. Dragging the puck pauses the rally until
release. By default, `--self_play` uses the same checkpoint for both sides.

`--self_play_opponent MODEL_A.pt MODEL_B.pt` puts the first checkpoint on the
teal side and the second on the coral side. It defaults to Campaign 4 rules
with slow wide serves and a 15-second rally cap. Add
`--self-play-rules campaign3.2` for the corner-start and stall rules above.
Mouse puck control, **N** for a new rally and **Tab** to switch ends work in
both modes.

## Watch a scripted opponent

Use `--scripted-manifest` with a scripted campaign manifest and a compatible
checkpoint. The viewer plays calibrated two-mallet rallies. Add
`--human-opponent` with a manifest produced by
`decision_making.rl.compare_scripted_opponents` to use the force-driven mallet.
The same comparison manifest also supports the gantry opponent when you omit
the flag. Both modes accept `--difficulty 1` through `--difficulty 4` and
`--scripted-shot` to choose the opening shot. This opens a passive viewer: on
macOS, launch with `mjpython`; on Windows, with `python`.

## Seeded playback

List your saved runs (same on macOS and Windows):

```sh
python -m decision_making.visualization.view_policy --list
```

Seeded playback opens a passive viewer, so macOS needs MuJoCo's `mjpython`
launcher; Linux and Windows use `python`.

macOS:

```sh
mjpython -m decision_making.visualization.view_policy decision_making/runs/YOUR_RUN_DIRECTORY
```

Windows (PowerShell):

```powershell
python -m decision_making.visualization.view_policy decision_making/runs/YOUR_RUN_DIRECTORY
```

You can also pass a specific `.pt` file or a `checkpoints` directory. A directory
selects `best.pt` by default; `--checkpoint latest` selects `latest.pt`.
If best has not been saved yet, select latest or an existing step checkpoint.

The checkpoint's embedded config selects the environment, network, shot mixture,
controller settings, and observation/action dimensions. This supports all current
PPO configs: 1D/2D interception, bank shots, continuous recovery, 2D returns,
and single-policy matches. No separate JSON is needed.

Watch the latest saved policy at quarter speed, looping until closed; then an
exact historical checkpoint on ten repeatable evaluation seeds.

macOS:

```sh
mjpython -m decision_making.visualization.view_policy decision_making/runs/YOUR_RUN_DIRECTORY --checkpoint latest --speed 0.25 --episodes 0
mjpython -m decision_making.visualization.view_policy decision_making/runs/YOUR_RUN_DIRECTORY/checkpoints/step_000051200.pt --episodes 10 --seed-start 10000
```

Windows (PowerShell):

```powershell
python -m decision_making.visualization.view_policy decision_making/runs/YOUR_RUN_DIRECTORY --checkpoint latest --speed 0.25 --episodes 0
python -m decision_making.visualization.view_policy decision_making/runs/YOUR_RUN_DIRECTORY/checkpoints/step_000051200.pt --episodes 10 --seed-start 10000
```

Playback defaults to five episodes, real-time speed, CPU inference, and seeds
starting at 10000. It uses deterministic policy actions, like evaluation.
Speed changes wall-clock pacing only; physics timestep and frame skip stay as
saved. Slow computers may run slower than the requested speed.

The window opens with a top-down camera. **P** pauses/resumes, **N** starts the
next seed, **R** replays the current seed, and **Q** quits. Closing the window or
Ctrl-C also exits. The final state is held for 0.75 seconds before resetting;
change this with `--hold-seconds`. The overlay shows time, cumulative reward,
shot category, controller mode, and outcome. Interception displays shot counts;
return training displays contact/return flags and goals scored/conceded. Episode
summaries are also printed in the terminal. On older MuJoCo versions without
text overlays, the terminal still shows summaries.

You can inspect a checkpoint while training continues: the viewer loads a fixed
snapshot once and does not train, write checkpoints, or modify the training
process. Restart it to see a newly saved policy. For CPU-only loading/playback
validation without opening a window (same on macOS and Windows):

```sh
python -m decision_making.visualization.view_policy decision_making/runs/YOUR_RUN_DIRECTORY --headless --episodes 2
```

As with the evaluation loader, use checkpoints you trust (`torch.load` reads the
full training checkpoint). A checkpoint is reconstructed with the current local
environment implementation; it does not execute the run's archived source.

## Reproduce rail-hugging shots

For a single-shot `interception_1d` checkpoint, launch a straight shot beside
either rail and watch at quarter speed (replace `YOUR_RUN_DIRECTORY`).

macOS:

```sh
mjpython -m decision_making.visualization.view_policy decision_making/runs/YOUR_RUN_DIRECTORY --rail left --speed 0.25 --episodes 1 --hold-seconds 5
mjpython -m decision_making.visualization.view_policy decision_making/runs/YOUR_RUN_DIRECTORY --rail right --speed 0.25 --episodes 1 --hold-seconds 5
```

Windows (PowerShell):

```powershell
python -m decision_making.visualization.view_policy decision_making/runs/YOUR_RUN_DIRECTORY --rail left --speed 0.25 --episodes 1 --hold-seconds 5
python -m decision_making.visualization.view_policy decision_making/runs/YOUR_RUN_DIRECTORY --rail right --speed 0.25 --episodes 1 --hold-seconds 5
```

Rail presets default to 5 mm clearance between the puck edge and rail, launch
`y=0.65 m`, and velocity `(0, -0.5) m/s`. Adjust with `--rail-gap`, `--launch-y`,
and `--shot-speed`. Clearance must be positive and keep the puck on the selected
half of the table. Coordinates use the robot-end bottom-left origin: +x runs
across the table toward the right rail, and +y points away from the robot.

For an exact launch, provide both position and velocity instead of `--rail`.

macOS:

```sh
mjpython -m decision_making.visualization.view_policy decision_making/runs/YOUR_RUN_DIRECTORY --puck-position 0.04 0.65 --puck-velocity 0 -0.5 --mallet-x 0.33 --speed 0.25
```

Windows (PowerShell):

```powershell
python -m decision_making.visualization.view_policy decision_making/runs/YOUR_RUN_DIRECTORY --puck-position 0.04 0.65 --puck-velocity 0 -0.5 --mallet-x 0.33 --speed 0.25
```

Custom shots start the mallet at the midpoint of its travel unless `--mallet-x`
is supplied. All values are in meters or meters/second. Rail controls cannot be
combined with explicit puck coordinates. Custom controls reject continuous and
non-1D environments; checkpoint physics and controller settings are preserved.
The overlay and terminal summary include launch position, velocity, mallet x,
and contact/miss/timeout outcome. **R** repeats the current seed and shot; **N**
and automatic episode resets retain the specified shot while advancing the seed.
`--mallet-x` alone sets the paddle start while leaving shot sampling enabled.
For headless checks, use `python` and add `--headless --episodes 1`.

These explicit shots bypass the training sampler's requirement that the puck
cross within the mallet's travel limits. A near-rail miss can therefore expose a
case absent from sampled evaluation. Playback uses current local simulation
code; match the checkpoint and environment to the deployed system when comparing
with real gantry behavior.

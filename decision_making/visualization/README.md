# Watching trained policies

From the repository root, list your saved runs:

```bash
.venv/bin/python -m decision_making.visualization.view_policy --list
```

On **macOS**, use MuJoCo's `mjpython` launcher to open the viewer:

```bash
.venv/bin/mjpython -m decision_making.visualization.view_policy \
  decision_making/runs/YOUR_RUN_DIRECTORY
```

On Linux/Windows, use your environment's Python instead of `mjpython`.
You can also pass a specific `.pt` file or a `checkpoints` directory. A directory
selects `best.pt` by default; `--checkpoint latest` selects `latest.pt`.
If best has not been saved yet, select latest or an existing step checkpoint.

The checkpoint's embedded config selects the environment, network, shot mixture,
controller settings, and observation/action dimensions. This supports all current
PPO configs: 1D/2D interception, bank shots, continuous recovery, and 2D returns.
No separate JSON is needed. The two-player joint-action match environment is not
currently a PPO training config and is not supported by the checkpoint loader.

```bash
# Watch the latest saved policy at quarter speed, looping until closed:
.venv/bin/mjpython -m decision_making.visualization.view_policy \
  decision_making/runs/YOUR_RUN_DIRECTORY \
  --checkpoint latest --speed 0.25 --episodes 0

# Watch an exact historical checkpoint on ten repeatable evaluation seeds:
.venv/bin/mjpython -m decision_making.visualization.view_policy \
  decision_making/runs/YOUR_RUN_DIRECTORY/checkpoints/step_000051200.pt \
  --episodes 10 --seed-start 10000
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
validation without opening a window:

```bash
.venv/bin/python -m decision_making.visualization.view_policy \
  decision_making/runs/YOUR_RUN_DIRECTORY --headless --episodes 2
```

As with the evaluation loader, use checkpoints you trust (`torch.load` reads the
full training checkpoint). A checkpoint is reconstructed with the current local
environment implementation; it does not execute the run's archived source.

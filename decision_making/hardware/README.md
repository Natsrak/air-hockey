# Run trained interception policies

## Current workspace and selected-model deployment settings (2026-11-18)

Normal firmware bounds now reach the measured switch endpoints with no 5 mm
inset: X=54.864–608.076 mm, Y=55.245–639.445 mm. Rebuild and flash to apply
these bounds. Homing still pulls off 5 mm after switch release. Limit interrupts
and HOME-only recovery remain enabled.

Powered telemetry is checked against the running firmware's workspace with
0.1 mm numerical tolerance. Model targets retain their trained bounds; leaving
the trained target rectangle alone no longer aborts physical execution.
Full planned paths, including braking, must remain inside the firmware workspace.

`models/bad/new_d3w128_interception.npz` has explicit deployment overrides of
11 m/s² per motor and X, and 7 m/s² Y. Its actor weights and trained target
bounds are unchanged. The artifact records original training accelerations
(7/7/7) in `deployment_override_provenance`; these overrides change execution
dynamics and do not establish the model's training success rate on hardware.
Other model artifacts retain their existing settings.

## Full workflow: Mac transfer, Nano flash, continuous RL demo

Use `gantry` firmware on the Pico and the policy runner on the Nano. Close the
scoreboard program, serial monitors, and other camera/control runners. Turn
**motor supply power OFF** for flashing; leave Nano/Pico USB power connected.
Connect the camera and Pico to the Nano, not the Mac.

**1. Mac terminal — build and transfer firmware plus shared runtime:**

```sh
cd /Users/jackkugler/ECE459
python3 puckIntercept/deploy.py build --firmware gantry
python3 puckIntercept/deploy.py deploy --firmware gantry --ssh-password
```

**2. Mac terminal — transfer the RL runtime and exported model:**

```sh
ssh jetson@192.168.55.1 'mkdir -p ~/air-hockey-intercept/decision_making/hardware'
rsync -av --exclude '__pycache__' decision_making/hardware/ \
  jetson@192.168.55.1:air-hockey-intercept/decision_making/hardware/
```

Firmware deployment does not include this RL directory. Skip this second
transfer only if the Nano already has the latest runner and model. Repeating it
is fine; rsync transfers only changed files. If the correct gantry firmware is
already installed, no rebuild or flash is needed for a Python/model update.

**3. Mac terminal — open an interactive Nano session:**

```sh
ssh jetson@192.168.55.1
```

The address is the Nano USB-network address. Substitute your reachable Nano IP
in every command if using Ethernet or Wi-Fi. Use your current SSH credentials;
the previously documented temporary `/private/tmp` key may no longer exist.

**4. Nano terminal — check dependencies and files:**

```sh
cd ~/air-hockey-intercept
python3 -c 'import cv2, numpy, serial; print("Dependencies OK")'
ls firmware/gantry.ino.uf2 firmware/build.json puckIntercept/jetson_camera.json
ls decision_making/hardware/models/bad/interception_1d_banks_size_8.npz
ls /dev/ttyACM* /dev/video*
```

**5. Nano terminal — flash with motor supply still OFF:**

```sh
sudo -v
python3 puckIntercept/jetson_runtime.py flash \
  --firmware gantry --port auto --motor-power-off --sudo-mount
```

`sudo -v` authorizes mounting in this terminal; `--sudo-mount` handles the
headless-session USB-drive permission error. If automatic BOOTSEL fails, hold
BOOTSEL while reconnecting the Pico USB cable to the Nano, release it, then
retry the flash command. The script validates and copies the UF2 firmware.

**6. Nano terminal — verify firmware and read switches without motion:**

```sh
python3 puckIntercept/jetson_runtime.py verify --firmware gantry --port auto
python3 gantry/home_pico.py --port /dev/ttyACM0
```

Switch states must match their physical positions. Firmware must report enabled
homing, limit interrupts, and HOME-only recovery. Do not add `--home` to the
switch-inspection command. Substitute the actual serial device if necessary.

**7. Nano terminal — turn motor power ON, clear travel, and run:**

```sh
bash decision_making/hardware/run_continuous.sh \
  interception_1d_banks_size_8.npz --tracking-grace-ms 120
```

Startup finishes HOME, calibrates while stationary in the home corner, then
parks and prints `ready`. Keep the puck stationary and all five blue dots
visible during calibration. Start each shot beyond Y=877.57 mm toward the
opponent and slide toward defense. The runner returns to center between trials;
wait for READY FOR NEXT TRIAL. Ctrl+C requests STOP. Restarting homes/calibrates
again. A limit trip ends the session; it does not automatically resume.

To select another compatible version-3 1D model, replace the `.npz` filename.
Bare filenames resolve under `decision_making/hardware/models`. For a bounded
session, preview, custom devices, or a timestamped decision log:

```sh
bash decision_making/hardware/run_continuous.sh \
  interception_1d_banks_size_8.npz \
  --port /dev/ttyACM0 --source /dev/video0 --seconds 600 \
  --log "policy-test-$(date +%Y%m%d-%H%M%S).jsonl"
```

Add `--preview` only with a working graphical display. The default is headless
and unlimited. No PyTorch, Gymnasium, or MuJoCo is needed on the Nano. See
[deployment details](../../puckIntercept/DEPLOYMENT.md) for setup dependencies
and other firmware operations.

## Runner details

### Goal-directed arrival

Add `--aim-at-goal` to request that each policy move reaches
its target at 0.2 m/s, heading from that target toward the center of the
offensive goal. Use `--goal-directed-speed-m-s` to choose a different speed.
Omit both options for the original stopped arrival. Parking and return-to-center
moves still arrive stopped.

The Pico brakes after reaching a target with nonzero arrival speed, so it
needs room past the target. It can reject an infeasible move. The host still
checks the reported position against the defensive bounds, including the
narrow Y band for 1D policies.

### Control whenever a puck is visible

After transferring the latest hardware directory, run on the Nano:

```sh
cd ~/air-hockey-intercept
bash decision_making/hardware/run_continuous.sh \
  interception_2d_slow.npz --clamp-to-workspace \
  --control-when-visible --tracking-grace-ms 120
```

`--control-when-visible` requires `--continuous` (set by the launcher). After
startup parking or a completed return to center, any reliable measured puck
state on the defensive side of the trigger (Y <= `--trigger-y-mm`, default
877.57 mm) starts policy control, including stationary/outgoing pucks. No trigger-line
crossing is required. Above that line tracking continues but no new policy targets
are issued; an already accepted trajectory may finish. Outgoing direction and the trained episode horizon do not
end control in this mode; the session duration still applies. Inference follows
fresh tracked frames at the configured policy cadence. The model receives
position/velocity estimates, not raw images. Predictions alone never start control.

Tracking loss beyond the grace period logs `trial_lost`, stops issuing policy
targets, and returns to center without terminating the continuous session. The
last accepted trajectory may continue until the return command is accepted.
Centering must finish with fresh stopped telemetry before new policy control;
it is never interrupted by a newly visible puck. Centering retains a 10-second
timeout. The 1D near-paddle final hold remains enabled because of its detector
exclusion region. Continuous visible control differs from single-shot training.

A matched MOVE planning rejection (`no_solution`, `out_of_bounds`, `too_fast`,
`too_hard`, `bad_time`, or `too_late`) logs `move_rejected`, clears
the pending request, and leaves the last accepted trajectory/reference intact.
It does not retry the rejected packet; subsequent decisions can supply fresh
targets (centering continues requesting its center target). Physical out-of-workspace
telemetry is still fatal, unlike an out-of-bounds target rejection. Other firmware
errors, limit recovery, camera faults, stale telemetry, and transport failures
remain fatal. Workspace clamping and firmware trajectory checks remain enabled.

### Running a 2D model with a smaller hardware workspace

With the latest hardware directory transferred, explicitly enable target clamping:

```sh
cd ~/air-hockey-intercept
bash decision_making/hardware/run_continuous.sh \
  interception_2d_slow.npz --tracking-grace-ms 120 --clamp-to-workspace
```

This preserves the trained action-to-position mapping, then clips physical
targets to the intersection of the model and running Pico's CONFIG workspace.
Controller validation uses that intersection. Parking must be inside it, and
empty intersections are rejected. The model artifact is never modified.
Without this flag, the original strict workspace check remains enabled.
The flag requires powered execution and a 2D model. The ready event records
`execution_limits`; decisions record `requested_target_m` and `target_clamped`.
Firmware still checks trajectory bounds and may reject an overshooting path
even when its endpoint is inside the workspace. This mode changes behavior at
the boundaries and does not establish the model's trained success rate on hardware.

This standalone runner lives entirely in `decision_making`. It reuses existing
camera calibration, detection, HOME, parking and limit verification helpers.
It does not require changing or flashing the Pico firmware. The configured
interrupt/HOME-only safety firmware used by the existing interception runner is
required. Do not run another camera or serial controller process simultaneously.

**The bundled `models/bad/interception_1d_banks.npz` is a legacy version-1 actor and
is rejected by the current runner. Retrain with the version-3 configs and export
a new artifact before running the commands below.** Its historical source was:

```
decision_making/runs/20261112T200304141957Z_interception_1d_seed0_banks/checkpoints/best.pt
```

Checkpoint: 143,360 training steps; recorded validation success 100/100 contacts.
The artifact contains float32 actor weights, the physical observation contract,
checkpoint SHA-256 and training metadata. It contains no pickle, optimizer or
critic. The Jetson runtime needs only the existing NumPy, OpenCV and pySerial
installation, not PyTorch, Gymnasium or MuJoCo. Runtime modules use Python 3.6
syntax and NumPy operations available in the documented Jetson installation.
Actual execution on that older installation still needs to be verified.

## Transfer to the existing Jetson checkout

From the Mac repository root, with the current `puckIntercept` deployment already
installed at `~/air-hockey-intercept`, copy this additional directory:

```sh
ssh jetson@192.168.55.1 'mkdir -p ~/air-hockey-intercept/decision_making'
rsync -av --exclude '__pycache__' decision_making/hardware/ \
  jetson@192.168.55.1:air-hockey-intercept/decision_making/hardware/
```

The existing `puckIntercept/deploy.py` file list does **not** include these new
files; the separate transfer above is necessary. No firmware upload is needed
for this policy. The runner imports helpers from `puckIntercept`, `puckTracking`,
`trajectory_planning` and `gantry`, so copying just the model is insufficient.
If using a complete checkout instead, those dependencies are already present.
The commands below use the camera config supplied by the existing deployment.

On the Jetson, start with camera-only logging:

```sh
cd ~/air-hockey-intercept
python3 -m decision_making.hardware.run_policy \
  decision_making/hardware/models/bad/interception_1d_banks_size_8.npz \
  --config puckIntercept/jetson_camera.json --source /dev/video0 \
  --seconds 60 --log policy-camera.jsonl
```

Add `--preview` if the Jetson has a graphical display. Log paths must not already
exist. Camera-only mode opens no serial port and uses a stationary virtual mallet
at center; it tests calibration, tracking and inference, not closed-loop motion.

For one powered trial, with the normal physical homing prerequisites satisfied:

```sh
python3 -m decision_making.hardware.run_policy \
  decision_making/hardware/models/bad/interception_1d_banks_size_8.npz \
  --config puckIntercept/jetson_camera.json --source /dev/video0 \
  --execute --port /dev/ttyACM0 --seconds 60 --log policy-powered.jsonl
```

This command homes first and leaves the paddle stationary in the home corner
while calibrating, keeping it away from the blue dots. It rechecks the homing
reference and workspace after calibration, then sets the trained limits
(1500 mm/s and 11000 mm/s² per motor, with X/Y acceleration limits of 11000/7000 mm/s²), and parks at X=331.470, Y=207.645 mm.
It then waits for the puck to cross Y=877.570 mm toward defense, after observing
it at least 5 mm beyond that line. Start the puck on the opponent side of this
trigger. `--trigger-y-mm` can change the trigger, but also changes the policy's
physical state at episode time zero relative to training.

Without `--continuous`, the process ends after one trial. Re-run for another;
single-shot invocations home and calibrate each time. It does not classify real contact or automatically recover
and launch another shot. All end-of-trial outcomes are labeled **unmeasured**.

## Continuous shots with return to center

Select an exported model from `decision_making/hardware/models`:

```sh
bash decision_making/hardware/run_continuous.sh interception_1d_banks_size_8.npz
```

The launcher requires a model argument. Bare filenames resolve in `models`;
absolute paths and paths containing `/` resolve from your calling directory.
The model must satisfy the same policy contract as the single-shot runner.
The launcher works from any directory when invoked using its full path.

It defaults to powered execution on `/dev/ttyACM0`, camera `/dev/video0`, the
existing Jetson camera configuration, and unlimited duration. Forward additional
runner options to override these settings, for example:

```sh
bash decision_making/hardware/run_continuous.sh ./my_policy.npz \
  --port /dev/ttyACM1 --seconds 600 --preview --log continuous.jsonl
```

Startup calibrates and homes once. After each shot, the runner preserves the
final-target hold when applicable, returns to the trained midpoint, and waits
for fresh stopped telemetry within 0.5 mm before printing `READY FOR NEXT TRIAL`.
Centering times out after 10 seconds. No homing occurs between shots. Return the
puck beyond the trigger line, then slide it toward defense after readiness;
a fresh observation at least 5 mm beyond the trigger is required for each shot.
Pucks crossing during centering are ignored. Continuous logs include `shot_id`
and `completed` counts; outcomes remain **unmeasured**, not confirmed blocks.

Ctrl+C, or Q/Escape in the preview, stops the session and releases resources.
Camera, telemetry, serial, and active-shot tracking faults still abort the entire
session. A finite `--seconds` limit includes waiting, holding, and centering after
startup, and stops even if a shot is in progress.

For camera-only continuous operation, use Python directly (omit `--execute`):

```sh
python3 -m decision_making.hardware.run_policy \
  decision_making/hardware/models/bad/interception_1d_banks_size_8.npz \
  --continuous --seconds 0 --config puckIntercept/jetson_camera.json
```

This uses the stationary virtual mallet; it does not test physical centering.

## Control and observations

The eight inputs use the shared sensor encoder and follow `InterceptionEnv._observation()`:

1. Camera puck X/Y and fitted VX/VY.
2. Step-count mallet X/Y and planned VX/VY from Pico telemetry.

No physical mallet feedback, exact planner polynomial, contact flags, or shot
clocks are supplied. The host reference remains command bookkeeping only.
See [observation audit](../rl/OBSERVATION_AUDIT.md) for remaining sensor-model gaps.

Inputs use the training normalization and SI units. Deterministic inference is
`tanh(actor(observation))`. The single action maps onto X=59.864–603.076 mm;
Y stays at 207.645 mm. Observation scaling is never silently changed to match a
different hardware workspace. A firmware workspace that cannot contain the
trained segment is rejected.

Decisions target a 20 ms cadence, paced by fresh camera frames without catch-up
bursts. Logs include actual lateness, frame age, observations, actions and accepted
move durations. The serial worker streams state at 20 Hz to leave bandwidth for
MOVE acknowledgements at 115200 baud. At most one MOVE awaits acknowledgement;
decisions while it is pending do not accumulate a command backlog. Unchanged
targets within 0.01 mm are suppressed. MOVE uses zero terminal speed and `t_ms=0`;
the Pico selects the fastest feasible trajectory and can preempt its prior move.

Mallet position comes from firmware step counts; velocity comes from its plan.
These are not independent measurements of the physical mallet. The host rebuilds
a cubic reference only after ACCEPTED, using the last accepted reference and
returned arrival duration. The exact handoff time/polynomial are not streamed,
so this reference is an approximation. Latency, missed steps and the simulation
servo dynamics remain sim-to-real differences; the runner does not claim exact
planner-state reconstruction or exposure-time synchronization.

During an active trial, missing/ambiguous detections or a rejected velocity fit
are bridged with constant-velocity extrapolation for up to 120 ms from the last
valid tracked state. Set `--tracking-grace-ms 0` to disable, or choose a smaller
value up to 120. Predictions never extend the grace deadline, enter the velocity
fit, or start a shot. Out-of-table predictions and longer gaps abort. Decision
logs include `puck_extrapolated` and `tracking_age_ms`. This approximation does
not model unseen bounces or contact; camera and motor watchdogs remain active.

Velocity uses a short rolling fit, with resets for missing/ambiguous detections,
nonmonotonic time, large gaps, implausible jumps and large fit residuals. Camera
receipt time is not exposure time. There is no unverified latency extrapolation.

The existing red-puck detector excludes the final 100 mm near the red mallet.
At 120 mm ahead of the line, this runner stops issuing policy decisions and holds
the last requested/accepted move until estimated arrival plus 100 ms (at most
500 ms). Single-shot mode then requests STOP; continuous mode returns to center. This deliberate open-loop ending differs from
training and is a key hardware-test limitation. Earlier tracking loss beyond
the configured grace period aborts. Outgoing pucks and the three-second episode
horizon also end the trial.

A separate serial worker requests STOP on stale main-loop heartbeat, telemetry,
or MOVE acknowledgement (120 ms bounds), invalid state, rejected moves or malformed
serial packets. It retains partial serial lines across short reads. Firmware-owned
limit recovery is preserved; explicit Ctrl+C requests an operator stop. These
software checks cannot guarantee a stop during USB/OS failure, and the camera
watchdog is not a firmware watchdog. Existing firmware limits remain authoritative.

## Export another supported checkpoint

Run this on the development machine with the training dependencies:

```sh
.venv/bin/python -m decision_making.hardware.export_policy \
  decision_making/runs/RUN/checkpoints/best.pt \
  decision_making/hardware/models/another_policy.npz
```

Version-3 single-shot `interception_1d` and `interception_2d` policies without recovery
warmup are accepted (checkpoint format version 1). Continuous/recovery training
configurations are rejected. The exporter reads the
trusted PyTorch checkpoint once, constructs the local environment contract,
checks NumPy/PyTorch action equivalence on ten simulated rollouts, and exclusively
creates the output after validation. Existing artifacts are never overwritten.
Local environment source must still match the checkpoint's observation semantics.

## Local verification

```sh
.venv/bin/python -m pytest decision_making/tests/test_hardware_policy.py \
  decision_making/tests/test_interception.py \
  decision_making/tests/test_rl_coordinates.py \
  decision_making/tests/test_robust_interception.py -q
```

The bundled actor matched PyTorch within 1.2e-7 over 475 rollout observations.
A separate NumPy-policy replay achieved 100 contacts in 100 evaluation shots
(seeds 10000–10099) using the current local simulation. See
`models/validation.json` for the replay and development-machine timing result.
This is simulation evidence only. No Jetson transfer, camera test, powered move
or physical interception has been performed as part of this implementation.

## 2D continuous interception

Export a version-3 single-shot 2D checkpoint, then run it with the same launcher:

```sh
.venv/bin/python -m decision_making.hardware.export_policy   decision_making/runs/RUN/checkpoints/best.pt   decision_making/hardware/models/interception_2d.npz
bash decision_making/hardware/run_continuous.sh interception_2d.npz
```

The artifact selects the interface automatically. 2D uses eight unscaled SI
inputs: puck x/y/vx/vy, then mallet x/y/vx/vy, and produces two normalized
actions mapped to the exported XY workspace. No goal fields or GPIO inputs
are used. Export validates both outputs against PyTorch within 2e-6.

Startup homes and calibrates once, checks the complete trained XY workspace
against firmware limits, and parks at the X midpoint and defense Y. Repeated
trials use the existing trigger/rearming procedure. Unlike 1D, tracking covers
the table and policy decisions continue past the defensive-line hold threshold.
An outgoing puck, episode timeout, or puck behind y_min minus contact_radius
ends the trial. Outcomes remain unmeasured. The runner recenters both axes and
requires fresh stopped telemetry within 0.5 mm before rearming.

Decision logs include both action components and target_x_m/target_y_m.
Existing watchdogs and tracking failures abort the session. Camera-only mode
still uses a stationary virtual mallet. Local mocked tests and simulated export
parity do not constitute Jetson or powered hardware validation.

New exported policies include `max_acceleration_x` and `max_acceleration_y` in m/s². Startup sends and verifies both Cartesian limits along with motor speed/acceleration; firmware must report all requested fields in CONFIG. Older artifacts use their stored motor acceleration for both axis limits, preserving their motion envelope.

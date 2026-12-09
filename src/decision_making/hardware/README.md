# Run trained interception policies

The November `run_policy.py` runner and `run_continuous.sh` launcher were removed
(see [docs/ARCHIVE.md](../../../docs/ARCHIVE.md)); the live runtime is
`src/refactor/refactor-intercept/intercept.py`. This folder keeps the policy
exporter and the workspace helpers in `workspace.py` (`verify_workspace`,
`runtime_limits`, `constrain_target`). Run Python commands from `src/` with the
virtual environment active (see [SETUP.md](../../../SETUP.md)).

## Current workspace and selected-model deployment settings (2026-11-18)

Normal firmware bounds now reach the measured switch endpoints with no 5 mm
inset: X=54.864–608.076 mm, Y=55.245–639.445 mm. Rebuild and flash to apply
these bounds. Homing still pulls off 5 mm after switch release. Limit interrupts
and HOME-only recovery remain enabled.

Powered telemetry is checked against the running firmware's workspace with
0.1 mm numerical tolerance. Model targets retain their trained bounds; leaving
the trained target rectangle alone no longer aborts physical execution.
Full planned paths, including braking, must remain inside the firmware workspace.

`models/other_runs/misc/new_d3w128_interception.npz` has explicit deployment overrides of
11 m/s² per motor and X, and 7 m/s² Y. Its actor weights and trained target
bounds are unchanged. The artifact records original training accelerations
(7/7/7) in `deployment_override_provenance`; these overrides change execution
dynamics and do not establish the model's training success rate on hardware.
Other model artifacts retain their existing settings.

## Running on the robot

To run a policy on the robot, use the Jetson runtime in [src/refactor/README.md](../../refactor/README.md).

## Bundled legacy model

**The bundled `models/other_runs/misc/interception_1d_banks.npz` is a legacy version-1 actor and
is rejected by the current runner. Retrain with the version-3 configs and export
a new artifact before running it.** Its historical source was (local run output,
not in git):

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

## Control and observations

This section describes the removed November runner.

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

Run this on the development machine with the training dependencies, from `src/`
(same on macOS and Windows):

```sh
python -m decision_making.hardware.export_policy decision_making/runs/RUN/checkpoints/best.pt ../models/another_policy.npz
```

Version-3 single-shot `interception_1d` and `interception_2d` policies without recovery
warmup are accepted (checkpoint format version 1). Continuous/recovery training
configurations are rejected. The exporter reads the
trusted PyTorch checkpoint once, constructs the local environment contract,
checks NumPy/PyTorch action equivalence on ten simulated rollouts, and exclusively
creates the output after validation. Existing artifacts are never overwritten.
Local environment source must still match the checkpoint's observation semantics.

## Local verification

From `src/` (same on macOS and Windows):

```sh
python -m pytest decision_making/tests/test_hardware_policy.py decision_making/tests/test_interception.py decision_making/tests/test_rl_coordinates.py decision_making/tests/test_robust_interception.py -q
```

The bundled actor matched PyTorch within 1.2e-7 over 475 rollout observations.
A separate NumPy-policy replay achieved 100 contacts in 100 evaluation shots
(seeds 10000–10099) using the current local simulation. See
`models/validation.json` for the replay and development-machine timing result.
This is simulation evidence only. No Jetson transfer, camera test, powered move
or physical interception has been performed as part of this implementation.

## 2D continuous interception

Export a version-3 single-shot 2D checkpoint (from `src/`, same on macOS and Windows):

```sh
python -m decision_making.hardware.export_policy decision_making/runs/RUN/checkpoints/best.pt ../models/interception_2d.npz
```

The artifact selects the interface automatically. 2D uses eight unscaled SI
inputs: puck x/y/vx/vy, then mallet x/y/vx/vy, and produces two normalized
actions mapped to the exported XY workspace. No goal fields or GPIO inputs
are used. Export validates both outputs against PyTorch within 2e-6.

New exported policies include `max_acceleration_x` and `max_acceleration_y` in m/s². Startup sends and verifies both Cartesian limits along with motor speed/acceleration; firmware must report all requested fields in CONFIG. Older artifacts use their stored motor acceleration for both axis limits, preserving their motion envelope.

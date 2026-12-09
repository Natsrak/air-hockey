# Observation feasibility audit — 2026-11-13

The current robot can supply camera puck positions, velocity estimates from
position history, and Pico step-count position/planned velocity. It cannot
supply exact physical mallet state, future shot timing, simulator contact state,
or opponent state through the existing policy runtime. All four environments
expose those eight sensor values. Return and match additionally expose four goal
features supported by the planned goal switches and host-maintained scores.

## Repository evidence

The audit followed the RL environments, training/evaluation/viewer/transfer
interfaces, hardware exporter and runner, camera/calibration/tracking code,
interception predictor, trajectory/serial clients, firmware state generation,
physics model/planners, configs, tests, and hardware/protocol documentation.
Blender meshes and physics-study images/logs are offline geometry/calibration
artifacts; they do not constitute additional live policy inputs.

Several sources cited below (`puckTracking/`, `puckIntercept/`, `gantry/`,
`hardware/run_policy.py`) were removed after this audit; see
[docs/ARCHIVE.md](../../../docs/ARCHIVE.md).

| Quantity | Existing source | Feasibility and treatment |
|---|---|---|
| Puck X/Y | `puckTracking/nano/vision.py`, calibration, `hardware/run_policy.py` | Camera detections transformed to table coordinates. Included; requires visible, unambiguous puck and correct calibration. |
| Puck VX/VY | `hardware/policy.py:PuckTracker`, also `puckIntercept/predictor.py` | Estimated from timestamped position history, not directly measured. Included. Simulation now differences successive decision-time positions rather than exposing MuJoCo velocity. |
| Robot X/Y | `gantry/gantry.ino:sendState` step counts converted with `stepsToXY`; `hardware/controller.py:validate_state` | Open-loop position estimate after homing. Included. Simulator uses controller position as an ideal step-count proxy. |
| Robot VX/VY | Firmware `stateAt` planned velocity; state packet `vx_mm_ms`, `vy_mm_ms` | Planned velocity, not encoder velocity. Included with that meaning; simulator uses planner velocity instead of physical servo velocity. |
| Actual mallet position/velocity and servo error | MuJoCo joints | Unavailable as reliable physical feedback. Removed from actor inputs. `puckTracking/paddle.py` explicitly tracks an orange mount, not a physical paddle pose. |
| Exact trajectory reference, polynomial, remaining time | MuJoCo planner; host `Reference` | Firmware does not transmit its exact polynomial/start time. Host reference is approximate. Removed from inputs. |
| Accepted target, elapsed local time | Host command/ACK history and monotonic clock | Feasible optional features, but unnecessary for the minimal common contract. Omitted along with simulation-only timers; could be added in a future version with shared semantics. |
| Future launch time, shot age, scripted recovery mode | Shot sampler/environment state | Not a measurement of human play. Removed from inputs. |
| Contact and successful-return flags | MuJoCo contacts and reward bookkeeping | No live contact sensor/detector supplies these flags. Removed from inputs; retained in rewards and diagnostics. |
| Opponent X/Y/VX/VY | Two-mallet simulator only | No integrated opponent tracker. Removed from match observations. |
| Goal events and score | Goal switches being integrated; host event counters | Planned obtainable state. Return and match include scored/conceded flags and accumulated scores. Hardware transport, debouncing and timing remain deferred. |
| Spin, forces, future crossing/bounce path | Simulator or offline prediction | Not direct live measurements or policy inputs. Predicted paths are not ground truth. |
| Limits, homing, faults, telemetry freshness | Pico state and host receive timestamps | Available and already handled by runtime safety checks. They gate execution rather than enter the actor. |

## Exact input contract

Order: `[puck_x, puck_y, puck_vx_est, puck_vy_est,
robot_x_steps, robot_y_steps, robot_vx_planned, robot_vy_planned]`.
These base arrays are finite `float32` with shape `(8,)`. The shared NumPy-only
`hardware/observations.py:encode_observation` is used in simulation and deployment.
XY interception, return, and match use meters and meters/second in the calibrated
robot-end table frame. 1D retains the former first-eight scaling: X relative to
workspace midpoint/halfwidth, Y relative to defense line divided by 1.358 m,
and velocities divided by configured maximum speed. There is no clipping.

Return and match append `[goal_scored, goal_conceded, goals_scored_total,
goals_conceded_total]`, producing `(12,)` float32 observations. Events are 0/1
from the robot perspective: the opponent goal crossing is scored; the robot goal
crossing is conceded. Flags describe the latest step and clear at the start of
the next valid step. Scores are unscaled counts since reset, and all four fields
start at zero. Match events and counts survive automatic serves; return goals
appear in the terminal observation. Re-reading an observation does not consume
an event. `encode_goal_features` takes detected flags and host counters without
requiring hardware or simulator objects. Each goal is assumed to produce one
distinct event; switch wiring, debouncing, transport and latency are deferred.

Simulation begins with zero puck velocity estimate because there is no prior
camera sample. Later observations use only current/prior sampled positions.
Repeated reads at the same simulated timestamp are idempotent. Reset and
scripted puck respawn clear history so teleports do not become velocities.
Physics ground truth remains available through `info` for diagnostics/reward
computation; it must not be concatenated back into the actor observation.

The robot is partially observed. Contact-dependent rewards, opponent motion,
scripted recovery, and unreported actuator dynamics are hidden. The existing
feed-forward PPO can still train, but the contract does not claim a fully
observable Markov state. Observation history or a recurrent actor would be a
separate extension. The match remains a four-action joint simulator, not a
hardware-ready robot policy or a symmetric self-play interface.

## Remaining simulation-to-hardware gaps

This change fixes which information is supplied; it does not identify a complete
sensor/actuator model. Simulation assumes perfect visible positions, simultaneous
samples and ideal controller position. It does not model camera noise/occlusion,
USB latency, 20 Hz held telemetry, finite step resolution or lost steps. Hardware
uses a rolling velocity fit with outlier rejection; simulation uses two sampled
positions. Both are causal estimates, but their noise and bounce response differ.
The hardware runner waits for a usable velocity estimate and aborts on missing,
ambiguous or stale data. Training currently assumes data availability throughout.

Firmware positions derive from emitted steps, not encoders: lost steps remain
invisible. Plan-based simulated position is only an ideal proxy, not new physical
feedback. Calibrate coordinate transforms, sensor timing, velocity filtering,
motion limits and tracking dynamics before interpreting simulated success as
hardware performance. No hardware experiment was performed for this audit.
The live runner/exporter still supports single-shot 1D only. Eight feasible XY
inputs do not by themselves implement XY deployment or continuous play.

## Compatibility and preservation

Interception configs retain `interface_version: 3` with eight inputs. Return
requires `interface_version: 4` with twelve inputs. Legacy version-1/version-2
checkpoints and version-3 return checkpoints are rejected; retrain rather than
relabeling versions. Hardware artifacts still require `interception_1d_v3`.
The bundled `models/other_runs/misc/interception_1d_banks.npz` (top-level `models/`) and its validation results
remain untouched historical artifacts and cannot run under the sensor contract.
XY interception-to-return transfer maps the eight common inputs and initializes
the four additional goal-input columns to zero, preserving initial actor outputs.
Return-to-return transfer maps all twelve fields. Run metadata reports the correct
size per environment and snapshots the shared observation module.

Pre-edit RL and hardware Python/config/documentation copies were preserved under
`../old/2026-11-13_observations/`, with their relative directory structure intact
(`decision_making/old/` has since been removed; see [docs/ARCHIVE.md](../../../docs/ARCHIVE.md)).
Existing old physics XML backups were not overwritten. Backups are source
snapshots, not separately installed Python packages.

Files changed to restore goal observations were separately backed up under
`../old/2026-11-13_goal_observations/`; the earlier backups remain intact.

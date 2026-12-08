# Interception

Run the complete hardware pipeline from `refactor/`. On the Jetson (Linux):

```sh
bash run_continuous.sh
```

Edit the launcher’s model path, serial port, camera, and session duration at the top of [run_continuous.sh](../run_continuous.sh). A model path in the script can be absolute or relative to the launcher. The model stays separate from the runtime and can be changed without rebuilding firmware. Use `bash run_continuous.sh validate` to check settings without opening devices. The live runner supports 8- and 12-input policies. Models requiring the 16-input `opponent_position_v1` schema are rejected before motion. Goal events and score counters remain zero in this runner.

For normal RL and deterministic play, the main launcher defaults to `continuous`. Use `--trigger-mode` or the launcher’s `TRIGGER_MODE` to select a mode explicitly. The JSON mode applies when running the Python entry point directly, supplying `--config`, running scored trials, or using `run_continuous_legacy.sh`. Modes that use a trigger position read `trigger_y_mm` from JSON or the launcher override.

| `trigger_mode` | When policy control starts |
| --- | --- |
| `continuous` | A reliably tracked puck anywhere in the eligible camera area starts control, including stationary and outgoing pucks. |
| `crossing` | The puck arms beyond the trigger, then starts on an incoming crossing. |
| `visible` | A reliable puck on the defensive side of both the trigger and return lines starts control. If the measured puck passes the return line toward the opponent’s half, the paddle returns to center. Requires continuous mode. |
| `approach` | A measured incoming puck starts control anywhere in the eligible area. |

For `match_2d_v4` exports, the live runner accepts the 12-input `goal_v1` contract and maps the two actions to X/Y targets. It runs the selected trigger mode and does not supply live score events.

Continuous play keeps the controller’s normal decision cadence and the 1D tracker’s near-paddle exclusion. The paddle stays at its last target between moves. Tracking loss triggers stall recovery if more than half of the processed frames lack a reliable puck position over the last 600 ms when the last fix was below Y = 150 mm, or over the last second elsewhere. Recovery also triggers after one second of requests within 20 mm of the same destination while the puck fixes stay within 20 mm of their reference position. The paddle waits for the current move to settle before recovery.

With a 2D model, if either the paddle or the last puck fix is below Y = 150 mm, the paddle moves up to Y = 75 mm if it is lower, crosses toward the opposite rail, and moves back down to the lowest allowed Y. It waits for each leg to settle and keeps the targets within the model and firmware workspace. If both positions are at or above 150 mm, it chooses a random interior target. X-only models stay on their defensive line. After the final recovery move settles, the paddle holds for 250 ms before normal control resumes. A majority of reliable fixes in the tracking window rearms the loss trigger, and puck movement rearms the repeated-destination trigger. The console reports each recovery. Startup and fault recovery still park.

If all reliable puck fixes stay within 15 mm of the first fix for 1.5 seconds, a 2D model's paddle sweeps toward the farther Y bound, settles, then sweeps toward the farther X bound. The stationary check needs at least two reliable fixes. A fix beyond 15 mm restarts the timer, and a majority of missing fixes takes priority as tracking loss. Both targets are inset from the workspace edges. X-only models sweep along X on their defensive line. After the sweep and hold, the model gets another 1.5 seconds to move the puck before another sweep can start.

The launcher sets its listed options explicitly. Other settings, including tracking grace and goal-directed speed, come from `settings.json`. To use only JSON settings, call `python3 refactor-intercept/intercept.py` from `refactor/` and set `execute` in that file. With `execute` off, the runner uses a virtual stationary mallet and leaves the serial port closed. Relative model paths in JSON are resolved beside that JSON file. Workspace clamping is available for 2D policies and applies to execution targets while retaining trained observation and action scaling. `seconds: 0` allows continuous sessions until Ctrl+C. Keep `log` set to `null` for terminal-only output. Set `PRINT_DECISIONS="true"` in the launcher to see every policy decision.

Set `PADDLE_ONLY="true"` in the launcher for paddle reports, a short READY line, and fault or recovery messages. Routine homing progress, calibration details, trial transitions, move acknowledgements, and policy decisions are hidden in this mode. Set it to `false` to restore routine runner output. This is a terminal filter and has no effect on control or optional file diagnostics.

In visible mode, `visible_return_y_mm: null` uses the measured rink midpoint (674.37 mm with the bundled measurements). To move only the return line, enter a Y coordinate in millimeters. If the puck disappears during an active visible-mode trial with a 2D model, the runner can request one bounded forward search in +Y after the tracking grace period. The default is up to 25 mm over one second, from fresh idle telemetry and inside the configured motion workspace. Policy control resumes when the puck is reliably measured again and the next policy move can replace the search. If the search ends without a detection, the runner returns to center. Set `occlusion_search_mm` to 0 to disable it.

For live 2D policies, the runner automatically caps commanded Y at the Pico’s upper Y limit when it is below the model’s trained ceiling. The model keeps its trained observation and action scaling.

Set `min_motion_y_mm` to add a lower Y boundary during 2D policy operation. For example, 66 keeps targets and planned paths at or beyond the 66 mm parking line, including approach and braking. The runner raises its parking target if the configured floor is higher than the model’s parking Y. Physical HOME and the initial park from HOME use the measured firmware workspace. The Pico must report `move_y_floor: true` in CONFIG when the option is enabled. Use `null` to disable the extra floor.

Opponent paddle tracking is off by default. Run `bash run_continuous.sh --opponent-tracking` to enable green paddle diagnostics for one launch. Pass `--no-opponent-tracking` to override an enabled vision configuration.

For a timing experiment, set `CAMERA_INTERCEPT_TIMING="true"` in the launcher or `camera_intercept_timing: true` in interception JSON. It requires `crossing` mode and a 2D model without its own timing output. The host assumes straight, constant-speed puck motion and predicts first contact at the model’s target using its trained contact radius. It sends the remaining time at serial dispatch, subtracting `camera_timing_lead_ms` (5 ms default) as an adjustable USB allowance. It skips targets with no measured puck, no predicted contact, or less than 20 ms remaining. Infeasible timed moves follow the existing planner rejection path. Parking and centering remain untimed. Set `PADDLE_ONLY="false"` and `PRINT_DECISIONS="true"` to see predicted contact times, skips, and accepted MOVE durations.

Set `GOAL_DIRECTED_SPEED_M_S="0.2"` in the launcher to aim policy moves at the opponent’s goal. A blank value uses `goal_directed_speed_m_s` in this folder’s `settings.json`. Zero disables goal aiming. The policy still chooses X and Y. The worker computes the angle from that target, after any workspace clamping, toward the midpoint of the far end and sends it with a nonzero arrival speed. This is the direction of motion **at arrival**, so the Pico planner may approach from a different direction. The worker caps speed for the CoreXY motor limit. For a velocity-output model this replaces its arrival velocity while preserving its position target and any requested duration. Parking and return-to-center moves do not use goal aiming.

When the camera stops delivering frames during a touchscreen game, the runner moves toward the goal at up to 0.50 m/s and sweeps across it at up to 0.75 m/s. It uses fresh, switch-homed Pico telemetry and stays within the configured workspace, velocity, and acceleration limits. The camera reopens in the background as soon as the old read releases. Fresh frames clear the warning on the gameplay screen and stop new sweeps. The model takes over after recalibration, with the same score. Stop, Re-home, and music controls remain available during the outage.

Motion faults use the Pico's existing recovery checks and can pause play if safe motion cannot be confirmed. Benchmark camera recovery keeps its capture deadline and starts a fresh calibrated video segment. Ctrl+C exits and requests STOP for a live motion session.

Keep the gantry travel clear during a live session. If the same Pico reconnects in a clean, idle, unhomed state after an apparent reset, the runner reports and sends HOME automatically. After successful HOME and switch verification, it reapplies the model limits, parks, and resumes with a fresh trial. Active or failed firmware limit recovery follows its separate recovery path.

## Compare model requests with scheduled Pico trajectories

Follow the [Pico update instructions](../README.md#transfer-and-pico-update)
to install the tracing firmware and runner. Then capture a live RL session on
the Jetson. Use a fresh log name for each run. On the Jetson (Linux):

```sh
bash run_continuous.sh --trace-trajectories --log trajectory-run.jsonl
```

Copy the JSONL capture to your analysis machine. From `src/`, run
the comparison with Matplotlib installed (same on macOS and Windows).

```sh
python tools/compare_trajectories.py trajectory-run.jsonl --output-dir trajectory-report
python tools/compare_trajectories.py trajectory-run.jsonl --output-dir trajectory-report --plot-decision 42
```

`decisions.csv` has one row per policy decision. It compares the decoded
model request, the exact MOVE packet after host clamping and timing adjustments,
and the Pico's committed arrival and braking stop. The default PNG shows the
first accepted decision with a usable trajectory. Repeat `--plot-decision` to
plot specific decisions from the CSV. The curve shows the full scheduled path
for preempted moves too. A move can have unknown completion when the log ends
before a terminal reply arrives.

Position-only models supply a target without a curve, so the plots show their
targets as markers. Untimed requests appear as horizontal reference lines in
the time plots. Queue delay uses the Jetson clock. Handoff and arrival use
elapsed time since the Pico received the MOVE, so no clock synchronization is
required. The path describes the planner's motion reference.

Trace version 1 adds a `trajectory` object to the `ACCEPTED` reply for MOVE
packets carrying `trace_trajectory: true`. It contains the Pico's receipt and
handoff timestamps in microseconds and the committed approach, optional
braking, and hold pieces. Each piece is encoded as ten binary32 values with
eight hex digits per value, in this order: start time, end time, and X/Y
coefficients for each polynomial term from constant through cubic. Piece
times are in seconds since handoff and positions evaluate to millimeters.
The approach ends at arrival and the hold starts at the stop time.

### Export camera overlays

Add a new recording directory to the same Jetson command. The camera still
feeds tracking at its configured frame rate. The recorder saves up to 60 fps
as JPEG frames for analysis. On the Jetson (Linux):

```sh
bash run_continuous.sh --seconds 30 --trace-trajectories --log trajectory-run.jsonl --record-video rink-video
```

Copy both the JSONL and the entire recording directory to the analysis machine.
With OpenCV and Matplotlib installed, run this from `src/` (same on macOS and Windows).

```sh
python tools/compare_trajectories.py trajectory-run.jsonl --output-dir trajectory-report --video-capture rink-video --video-speed 0.25
```

Open `trajectory-report/overlays.mp4` in a video player. Omit `--video-speed`
for real-time playback. The replay puts the eventual planner response on the
camera frame that produced the decision, so you can compare it with the
visible paddle. Preempted paths show the full committed plan. A motion fault
clears the path while the camera continues recording recovery. Limit trips
show the switch and any move ID reported by the Pico. The optional
`limit_trips.csv` lists trip times, the last measured position and its age,
and the commanded target and peak Y when the move has a recorded plan.
Return to center also clears the paths. Camera outages appear as gaps, with
a fresh calibration when capture resumes.

## Deterministic controller

The deterministic controller searches direct and single-bank goal shots using the
observed puck and gantry state. It times incoming strikes to contact and stages
behind stalled pucks. It chooses the shortest feasible mallet path, with a bank
preferred within 1 mm. The planner uses a fixed search grid and an approximate
puck and rail model. The GPIO scoreboard supplies actual outcomes for a benchmark.

From the deployed `refactor/` folder, validate without opening devices or run
camera-only to inspect the predicted shots. On the Jetson (Linux):

```sh
CONTROLLER=deterministic bash run_continuous.sh validate --no-execute
CONTROLLER=deterministic bash run_continuous.sh --no-execute --log deterministic-camera.jsonl
```

The supplied `refactor-intercept/deterministic.json` has provisional hardware
geometry. Measure the puck and mallet radii and the clear goal opening, confirm
the rail keepout and allowed gantry workspace, then set `geometry_verified` to
`true` in the deployed configuration. Use `DETERMINISTIC_CONFIG=/path/to/file.json`
to select a separate verified file. Camera-only validation leaves serial closed.
After checking timed decisions on the Jetson, start a powered session with
`CONTROLLER=deterministic bash run_continuous.sh`. The touchscreen uses the same
continuous default. Choose `--trigger-mode visible` for trial-based play that
starts on incoming pucks anywhere in view and stages stalled pucks in the defensive area.
Deterministic parks at Y = 100 mm by default. Set `defense_y_mm` in an existing
hardware configuration to update its parking position. Stalled-puck detection
uses 200 ms of position stability to tolerate camera velocity jitter.
The Jetson terminal labels queued decisions as `stage`, `goal_strike`, or
`block`. An `accepted` message with a positive arrival speed confirms that the
Pico accepted a strike trajectory.

If planning runs out of time for a camera frame, the runner logs
`deterministic_plan_skipped` and tries the next fresh observation. It aims at
the center of the goal opening until the next trial or continuous-play stall
recovery, while continuing to consider direct and bank shots.

Set `CONTROLLER=rl MODEL=/path/to/model.npz` to select an RL model. The touchscreen
launcher can pass those same environment variables. See the
[touchscreen instructions](../../touchscreen/README.md).

### Paired comparison

From `src/`, run the same seeded straight, banked, and stationary
feeds against the deterministic controller and one or more exported models
(same on macOS and Windows).

```sh
python -m decision_making.rl.benchmark_deterministic --model ../models/good/good_npz/CAMPAIGN_1/xy_i05_seed202.npz --seeds 10 --output comparison.json
```

The report includes the initial state and per-feed outcomes. It uses common
simulation geometry, gantry limits, and starting positions. Each actor uses its
exported action mapping and decision cadence.

For matched Jetson feeds, start either controller with
`--benchmark --log unique-trials.jsonl`. The benchmark defaults to a six-second
active trial horizon. After the control trial ends, an attached scoreboard has
2.5 seconds to report the goal before the next trial can arm. Use the same trigger
settings and physical feed order for both controllers. Read `trial_score`
records for the measured outcome and `shot_started` records for the initial puck state.

Pass `--score-source package.module:factory` to use the Pico GPIO reader. The
factory returns an object with a non-blocking `poll()` that drains buffered events
and a `close()` method. Events expose `monotonic_s` in the Jetson's monotonic clock
and `kind` as one of `connected`, `disconnected`, `reset`, `robot_goal` (robot
scored), or `opponent_goal` (robot conceded). Emit `connected` once the initial
score state is known, preserve timestamp order, and emit `reset` for a scoreboard
reset. Missing or ambiguous scoreboard data produces an `unmeasured` result.
The controller reads the feed without issuing scoreboard resets.

# Dec 6 gantry recovery and goal-mouth fixes

## Status at handoff

| Change | Status |
| --- | --- |
| Front soft limit moved inward by 5 mm | Flashed and verified through the Pico’s live `CONFIG`. The limit is **634.445 mm**. |
| Back off and resume after a limit trip | Flashed on the Pico and deployed with matching Jetson code. Live `CONFIG` reports `backoff_or_pause`. A physical trip and resume still need verification. |
| Goal-mouth sweep | Jetson code was present when the recovery firmware was deployed. Camera detection and puck clearance still need a repeatable table test. |
| Touchscreen **Re-home** button | Implemented locally and tested. Deployment and physical touchscreen verification were pending at the end of this conversation. |
| Physical and touchscreen score mismatch | Investigated. Root cause remains open. |

The Jetson’s `model-picker.service` runs `~/touchscreen/home_screen.py`. Starting a game launches `~/refactor/run_continuous.sh`, which runs `refactor-intercept/intercept.py` with the selected controller. The gameplay motion worker owns the Pico serial port while a game is running.

## Front limit and limit-switch recovery

The last trip captured during diagnosis was `last_limit_mask = 8192`, corresponding to **GP13**, the `top_right` switch guarding positive Y toward the far end. The Pico’s former front soft limit was **639.445 mm**. The active model could request up to **632.445 mm**, but its trajectory can pass the requested endpoint when replanning from forward velocity. The live switch trip identified the affected end. It did not establish the exact cause.

- Lowered the compiled front software limit to **634.445 mm**. The measured switch coordinate remains **639.445 mm**. The Pico checks the approach and braking path against its workspace. Its runtime `LIMITS` command sets speed and acceleration, so changing the compiled front bound required a flash.
- The Pico stops both motors and discards the interrupted move on a qualified trip. **The stopped Pico step counts are the position estimate.** Recovery never assigns the nominal switch coordinate or requires the counted position to be within a tolerance of that coordinate.
- The switch input identifies the backoff direction and verifies release. The bounded backoff applies to all five enabled switches, including either or both rear switches when they identify the same endpoint. After release and clearance, the Pico verifies that the counted position is within its workspace.
- The Jetson checks the completed backoff and clear switches, resyncs the score, and resumes continuous 2D play from the recovered position. Conflicting endpoints, an input that cannot be cleared, or a failed recovery leave play paused. Operators can still run a full HOME.

Key files are [Pico command and recovery handling](../../src/refactor/refactor-movement/gantry/gantry.ino), [motion engine](../../src/refactor/refactor-movement/gantry/motion.cpp), [motion interface](../../src/refactor/refactor-movement/gantry/motion.h), [workspace settings](../../src/refactor/refactor-movement/gantry/homing_settings.json), [generated workspace header](../../src/refactor/refactor-movement/gantry/homing_config_generated.h), [Jetson motion and recovery verification](../../src/refactor/refactor-movement/movement.py), [serial transport](../../src/refactor/refactor-movement/transport.py), and [gameplay runner](../../src/refactor/refactor-intercept/intercept.py).

## Goal-mouth sweep

The default RL export maps its rear-most action to **Y = 62.245 mm**. The Pico’s verified rear software bound is **55.245 mm**, so there is nominal travel that the model cannot request. Normal vision also excludes puck centers on or behind our goal line. These two constraints motivated a scripted move with a dedicated vision region.

- [Goal-mouth detector and sweep](../../src/refactor/refactor-intercept/goal_mouth.py) requires a fresh, unambiguous puck detection within the mouth region for **one second**, with position staying within **10 mm**. The region includes space immediately behind the goal line. Tracking loss alone cannot trigger the sweep. General stall recovery is still available for its original cases.
- The sweep stages at **X = 250 mm, Y = 57 mm**, then moves across to **X = 410 mm** at constant Y. The scripted sweep requests a **0.75 m/s peak**. It attempts one sweep per detected stall and rearms after observing the puck outside the region.
- [Vision](../../src/refactor/refactor-vision/vision.py) reports the goal-mouth observation alongside the normal observation. The [motion worker](../../src/refactor/refactor-movement/worker.py) allows scripted targets in the Pico workspace while honoring the configured Y floor. [The runner](../../src/refactor/refactor-intercept/intercept.py) gives the sweep temporary control through the existing worker.
- [Standalone bench script](../../src/refactor/goal_sweep.py) previews a route by default and sends moves with `--execute`. It requires an idle, switch-homed Pico. The repo default is **60 mm/s peak**. The Jetson copy was manually set to **90 mm/s** and retained that setting during deployment. Stop the game and keep other serial clients off the Pico when using this script.

## Manual Re-home on the touchscreen

[The home screen](../../src/touchscreen/home_screen.py) places **Re-home** beside **Playlists** and also displays it on the **Motion paused** screen when the runner can handle it. During gameplay the full-width **Stop robot** button remains available. The running button shows **Homing...** and ignores repeat taps while a request is in progress.

The touchscreen signals the existing gameplay process. [The runner](../../src/refactor/refactor-intercept/intercept.py) prioritizes the request over policy and puck-recovery moves, stops the gantry, waits for idle, and calls the existing HOME helper. It then resumes the same match with the score preserved. This uses the Pico’s existing `HOME` command. Deploy `touchscreen/home_screen.py` to `~/touchscreen/` and `refactor/refactor-intercept/intercept.py` to `~/refactor/refactor-intercept/`, then restart `model-picker.service` with the game stopped.

## Score issue and diagnostics

The physical scoreboard and Pico tally independently from the goal-sensor signals. The touchscreen displays the Pico tally, and the runner pulls an absolute `SCORE_STATE` snapshot after recovery. A dropped USB goal notification should therefore catch up after resync. For a persistent off-by-one, compare the **physical scoreboard**, **Pico snapshot**, and **touchscreen** after the same incident. A discrepancy between the board and the Pico points toward sensor timing, sampling, or the Pico’s documented pulse qualification and rearm rules. A discrepancy between the Pico and touchscreen points toward the Jetson display or resync path. No scoreboard counting changes were made for this issue.

With the game stopped, Pico `STATE` exposes `last_limit_mask`. The mask is latched since boot and has no timestamp. On a successful backoff look for `backoff_complete` in Pico state and `resuming_after_limit_backoff` in the Jetson logs. Relevant goal-mouth events include `goal_sweep_queued`, `goal_sweep_complete`, and `goal_sweep_rejected`. Sweep completion confirms motion completed. Confirm puck clearance at the table.

## Verification and rollback

- The recovery build compiled and passed simulated motion tests for all five switches, the rear pair, and one trip whose counted position differed from the nominal switch coordinate. The full touchscreen, launcher, and pipeline test run reported **101 passed** after the Re-home changes. See [simulated gantry tests](../../src/refactor/tests/test_home_motion.cpp), [pipeline tests](../../src/refactor/tests/test_pipeline.py), and [touchscreen tests](../../src/touchscreen/test_home_screen.py).
- The deployment was verified with motor power off. On a Pico reboot, the first game still performs its normal startup HOME. A powered test should check actual backoff, position repeatability, game resumption, and manual Re-home.
- On the Jetson, `~/pico-backoff-deploy/original/` contains the **verified full flash backup immediately before the recovery deployment**, its SHA-256 checksum, and the prior Jetson files. This rollback returns to the **634.445 mm** firmware.
- The earlier backup at `~/pico-ymax-634445/pico-original-full.uf2` contains the **verified full flash before the 5 mm limit change**. A checked copy of that backup and the UF2 used for the **634.445 mm** build are in the Mac checkout under `refactor/refactor-movement/build/rollback/`.

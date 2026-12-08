# Non-benchmark changes from Dec 6–7, 2026: delta on top of report-briefing.md

## 1. Summary and how to use this file

`docs/report-briefing.md` describes the robot as of 12/5. On 12/6 and 12/7 the team changed how the running system handles faults: limit-switch trips, a puck stuck in the goal mouth, a lost or stationary puck, camera loss and scoreboard state.

Other changes in the window:

- The Pico's travel bounds were lowered. Since about 18:55 on 12/7 the Pico runs X max 598.076 mm and Y max 624.55 mm.
- The camera switched to YUYV.
- The boot-time music player was fixed.
- RL curricula were added.

Part of what runs is **not in git**, or not yet in this checkout:

- Karstan's camera-loss recovery and stationary-puck stall code is committed (`67eb17b`, 12/7 17:27) and pulled into this checkout (HEAD `66b992b`).
- Patrick's session's scoreboard and X-bound changes, and another agent's homing and sweep-Y changes, were deployed on 12/7 before they were committed. They're now committed and pushed on `main` as `30cd791` (12/7), on top of `66b992b`.

This file lists every change with its source and evidence level, and says where git and the robot differ.

**How to use it.**

- Read `report-briefing.md` first. Where the two disagree, this file is newer. §5 lists each outdated briefing statement.
- The K1–K6 benchmarks are out of scope here; see `docs/report-prompt-benchmarks.md`. Benchmark logs are cited below only where they show how the gameplay system behaved.
- **Describe the deployed behavior (§2, "On the robot") in the report, not just git's.**

**Evidence tags:**

- **[tested on hardware]**: a log, a work summary or Patrick's 12/7 session report shows it ran on the table.
- **[unit tests]**: covered by repo tests (§4.1 says which ran here).
- **[flashed on Pico]** / **[deployed on Jetson]**: confirmed by a CONFIG reply, a file on the Jetson, or a work summary.
- **[code only]**.
- **[unknown]**.

Compared with the briefing's tags, [tested on hardware] matches its [tested]/[measured], and [code only] matches its [design].

**Sources besides git.**

- `WORK_SUMMARIES/Dec6_*.md`.
- The 12/7 benchmark `meta.json` files, which record the Pico's CONFIG and MD5s of the Jetson's files.
- **Patrick's 12/7 session report**, given to me in chat. It describes the uncommitted work, the 18:55 flash and some hardware checks. It's cited below as "session report".
- **My read-only check of the Jetson** (`jetson@192.168.137.148`, 12/7 19:03 EST). I read files with `ssh … cat`, `ls`, `md5sum` and `systemctl show`. Nothing was copied to, changed on or restarted on the Jetson. Neither `~/refactor` nor `~/touchscreen` is a git repo.
- **`git pull`** on 12/7 evening, at Patrick's request. `origin/main` was 2 commits ahead: `67eb17b` and the merge `66b992b`, both by Karstan Bock, 17:27–17:28. The checkout fast-forwarded to `66b992b`, and the uncommitted work was stashed and reapplied on top. Patrick then had it committed to `main` as `30cd791` and pushed to `origin/main`.
  - Two files conflicted: `touchscreen/home_screen.py` and `touchscreen/test_home_screen.py`.
    - `home_screen.py` was resolved to match the Jetson's merged copy, which is now identical apart from line endings: Karstan's "Camera feed lost" box drawn in the narrower `RUN_MODEL` box, with Reset score beside it.
    - `test_home_screen.py` keeps both sides' tests.
  - The other files merged automatically.
  - The merge `66b992b` only brings Karstan's branch up to date with `main` (`git show --cc` shows no conflict edits).
  - After the merge, these files equal the Jetson's copies apart from line endings: `camera_recovery.py`, `goal_mouth.py`, `stall.py`, `worker.py`, `homing_settings.json`, `homing_config_generated.h` and `home_screen.py`. `intercept.py` differs only as described in §2.4.

**Authorship.**

- "Author" means the git author. Patrick's Dec 6–7 commits carry a `Co-Authored-By: Claude` trailer, and Jack's are under `jak137`.
- The work in `30cd791` is attributed per the session report: "Patrick's session" (Patrick with a Claude session) or "another agent". The session report doesn't say who ran the other agent.
- The camera-recovery and `stationary_puck` code that I first found only on the Jetson is Karstan Bock's (`67eb17b`). The Jetson's `camera_recovery.py` and `stall.py` are byte-identical to that commit.

---

## 2. Fault tolerance, by failure mode

### 2.1 Puck lost, or a stationary puck (stall detection and recovery)

**Before (briefing §8, 12/5).**

- Trigger: 1 s without a reliable puck estimate, or 1 s of repeated targets with a still puck.
- Response: one random recovery move, then a 250 ms hold.

**In git.**

- **`ab6c6fc` (Karstan Bock, 12/7 14:10), "Stall changed to move in x rather than random position".** The paddle moves along X only, toward the rail opposite the last puck X, and keeps its current Y.
- **`f43cb38` (Karstan Bock, 12/7 14:35), "Detects puck lost faster when below y 150. U shaped stall recovery".** It replaces `ab6c6fc`. Constants from `refactor/refactor-intercept/stall.py`:
  - **Detection:**
    - Loss triggers after 0.6 s (`LOW_Y_LOSS_SECONDS`) if the last puck Y is below 150 mm (`LOW_Y_M`), and after 1.0 s otherwise.
    - The repeated-destination trigger is unchanged: 1.0 s, 10 mm tolerance.
  - **Response:** if the paddle Y or the last puck Y is below 150 mm (2D model), the paddle takes a 3-leg U route. Each leg must settle before the next starts.
    1. Up to `turn_y`: at least 100 mm (`CROSSOVER_Y_M`), or the current Y if that's higher.
    2. Across to `far_x`. That's `min(5 mm, range/8)` inside the rail opposite the **paddle's** X.
    3. Down to the lowest allowed Y.
  - Otherwise it makes one random interior move.
  - A leg that doesn't settle within `park_timeout_s` raises a `MotionFault`. Then the paddle holds 250 ms.
  - No reason is recorded beyond the commit message. The session report doesn't know why the far rail is chosen from the paddle's X.

**`67eb17b` (Karstan Bock, 12/7 17:27), "Camera can disconnect and we recover. Fixed stalling theoretically."** Pulled into this checkout. This is also what runs on the robot: the Jetson's `stall.py` (12/7 17:22) is byte-identical to the commit, and its `intercept.py` uses it. Its README states the rules. The commit message is the only recorded reason.

- **New trigger, `stationary_puck`:** the puck stays within 15 mm (`STILL_RADIUS_M`) for 1.5 s (`STILL_SECONDS`) while still being seen.
- **Loss detection:** "lost" now means more than half of the frames in the loss window (0.6 s or 1.0 s) had no puck. Before, it meant time since the last fix.
- **Thresholds:** the repeated-destination tolerance is 20 mm (git: 10 mm), and the U-route crossover Y is 75 mm (git: 100 mm).
- **Stationary-puck response** (`stationary_sweep=True`):
  - 2D: move to the far Y rail at the current X, then to the far X rail.
  - X-only models go to `far_x`.

**Evidence.**

- **[tested on hardware], old random version only.** In `benchmarking/results/2026-12-07/k3-jetson/run-01_1328/runner.jsonl` (90 s of play, 12/7 13:28, before both commits):
  - 8 `stall_recovery_queued` and 8 `stall_recovery_complete` events, all with reason `puck_lost`.
  - In 7 of the 8, the last puck Y was between 0.013 and 0.055 m, and the random targets went to Y between 0.238 and 0.525 m.
  - The log also has 50 `puck_tracking_lost` events.
- **[unit tests]**:
  - `f43cb38`: `test_low_stall_waypoints_use_the_opposite_rail_and_lowest_allowed_y`, `test_low_stall_resumes_policy_only_after_all_waypoints_settle`.
  - `67eb17b` adds:
    - `test_puck_loss_votes_over_the_window_for_the_last_reliable_puck_y`
    - `test_puck_loss_requires_a_majority_and_rearms_after_a_majority_of_fixes`
    - `test_stationary_stall_ignores_intermittent_misses_and_restarts_on_movement`
    - `test_stationary_stall_yields_to_tracking_loss_even_after_loss_is_handled`
    - `test_stationary_stall_retries_ordered_sweeps_after_settle_and_hold_at_low_y`
    - `test_stationary_sweep_changes_y_then_x_toward_the_farther_bounds`
  - All pass, both on an export of `origin/main` and on the merged checkout (§4.1).
- **[deployed on Jetson]**. The session report doesn't know whether it has been seen working on the table.
- Karstan's `.gitignore` adds `benchmarks/trajectory-benchmark-stalling.mp4`, which suggests a stalling video exists locally. It isn't in git, and I haven't seen it.

**Gap:** neither the U-route nor `stationary_puck` has been logged on the table.

### 2.2 Puck stuck in the robot's goal mouth (goal sweep)

**`575ed8e` (jak137, 12/6 15:39).** It added `refactor/refactor-intercept/goal_mouth.py`, plus hooks in `vision.observe()`, `worker.Controller.target(scripted=True)` and `intercept.run_trials()`.

- **Why** (`WORK_SUMMARIES/Dec6_LimitGoalMouthFixes_Jack.md`):
  - The RL export's rear-most action is Y = 62.245 mm, but the Pico's rear bound is 55.245 mm.
  - Normal vision also excludes puck centers on or behind the goal line.
- **Detection:**
  - A goal-mouth region `GOAL_MOUTH_M`: x 258.2–402.2 mm, y −28 to +28 mm.
  - Vision reports a goal-mouth puck only when exactly one candidate exists and it lies in the region.
  - The sweep fires when that puck stays within 10 mm for 1 s, with frame gaps of 0.15 s or less. Tracking loss alone can't trigger it.
- **Response:**
  1. Stage at `SWEEP_START` (250 mm, 57 mm) at 0.20 m/s.
  2. Sweep to `SWEEP_END` (410 mm, 57 mm) at 0.75 m/s peak.
  - Each move lasts `min(5 s, max(0.02 s, 1.5·distance/speed))`.
  - The moves are checked against the Pico workspace and the `min_motion_y_mm` floor, not the model's trained bounds.
  - One sweep per stall. It re-arms after the puck is seen outside the region.
  - A move that doesn't settle within `park_timeout_s` raises a `MotionFault`.
- **Bench tool:** `refactor/goal_sweep.py` previews by default and needs `--execute` to move. Its default is 60 mm/s; Jack's summary says the Jetson copy was set to 90 mm/s.
- **`30cd791`** (another agent, per the session report): sweep Y is 56 mm instead of 57.

**On the robot.**

- The Jetson's `goal_mouth.py` (deployed 18:41 on 12/7 by the other agent, per the session report) equals `origin/main`'s (`67eb17b`) except that the sweep Y is 56 mm.
- It also has Karstan's `CameraGoalSweep` (§2.4).
- The Jetson's `intercept.py` uses `GoalSweep`.

**Evidence.**

- [deployed on Jetson].
- Jack's summary: "Camera detection and puck clearance still need a repeatable table test".
- No `goal_sweep_*` event appears in the 12/7 13:28 gameplay log. In 5 of its 8 stall recoveries, the last puck fix was inside `GOAL_MOUTH_M`, but each had reason `puck_lost`, and a lost puck can't trigger the sweep.
- No repo unit tests cover the sweep. The session report hasn't seen it clear a puck.

**Gap:** never seen to clear a puck on the table, and no tests.

### 2.3 Limit-switch trip (no re-home; `backoff_or_pause`)

**Before (briefing §5).** The firmware stopped dead, ran a full HOME once (`limit_recovery: "home_only"`), and the runner parked.

**`575ed8e` (jak137, 12/6), "no re-home after limit switch hit".** In `gantry.ino`, `motion.cpp`/`.h`, `movement.py`, `transport.py` and `intercept.py`.

- **Detection** (unchanged): core 1 stops on a qualified switch edge. Core 0 holds at the stopped step position.
  - New: it records whether the Pico was homed.
- **Response:** after the switch inputs settle, a **backoff only** runs if all of these hold:
  - the Pico was homed;
  - the trip and settled inputs map to exactly one endpoint of one axis;
  - there are no step-timing faults.
  - The axis backs away until the switch releases, then 5 mm more (`clearance_mm`).
  - Otherwise the recovery fails with `unstable_switch_inputs`, `ambiguous_limit_reference` or `cannot_start_recovery`.
  - **Code observation:** a trip while *not homed* is also reported as `ambiguous_limit_reference`.
- **Backoff failures:** a switch from another endpoint gives `limit_backoff_reference_changed`. Ending with a switch still pressed, or outside `XMIN..XMAX`/`YMIN..YMAX`, gives `limit_backoff_outside_workspace`.
- **Recovery:**
  - The position stays the step count. Jack: "Recovery never assigns the nominal switch coordinate".
  - The phase becomes `backoff_complete`.
  - The Jetson checks that the switches are clear. In continuous 2D play, if the backed-off Y is at or above `min_motion_y_mm`, it resumes from there (`resuming_after_limit_backoff`). Otherwise it parks.
  - On failure the runner pauses. MOVEs are refused (`recovery_requires_home`) until a HOME, for example from the touchscreen Re-home button (§2.8).
  - CONFIG reports `limit_recovery: "backoff_or_pause"`.

**`a776f34` (Karstan Bock, 12/6 19:49).** The title is about trajectory footage, but it also changed the firmware:

- The backoff now uses the *latched* trip mask, so a switch that released during settling still works. CONFIG reports `limit_backoff_reference: "latched_switch"`.
- Failure events carry `switch_mask` and `settled_switch_mask`.
- The Jetson's own ±0.1 mm workspace checks were removed (`worker.validate_state`, `movement.idle_state`). Code comment: "Use the Pico's fault state for travel limits."
- Trips are logged as `trajectory_limit_trip`.
- A simulated test records that "Five millimetres of backoff from the physical +Y switch cannot reach the new ceiling". So with Y max below the switch, a +Y trip whose step count agrees with the switch ends in `limit_backoff_outside_workspace` and a **pause**, not a resume.

**On the robot.**

- **[flashed on Pico]**: the Pico flashed at about 18:55 on 12/7 was built from the repo working tree (session report), whose homing settings are now committed in `30cd791` with the same digest. That build includes both commits.
- The 12/7 sweep CONFIG had also reported `backoff_or_pause` and `latched_switch` (K3, K5 and K6 `meta.json`).
- The Jetson's `~/refactor/refactor-movement/gantry/gantry.ino` source has `backoff_or_pause` but **not** `latched_switch` or the benchmark timing code. So it is older than the flashed image.
  - The session report says this source "lacks the backoff_or_pause recovery". My check found that string twice in it. It lacks only `a776f34`'s latched-switch change.
- Present gameplay Y max is 624.55 mm, while the switch is at 639.445 mm. So the +Y pause case above applies.

**Evidence.**

- [flashed on Pico].
- [unit tests]: C++ `test_home_motion.cpp`, which Jack's summary says passed (not run here: no compiler), and the Python recovery tests. No Python test covers the resume branch.
- **A physical trip → backoff → resume has never been verified** (Jack's summary; the session report doesn't know of one). No log has `backoff_complete` or `resuming_after_limit_backoff`.
- The one hardware trip outcome on record is a failure path. On 12/7 the Pico booted on the y-min switch, and recovery failed with `ambiguous_limit_reference` (`benchmarking/README.md:127-130`).
- **Why:** the trigger was a +Y trip (`last_limit_mask = 8192`, GP13). Jack: "It did not establish the exact cause."

**Gaps.**

- No physical trip test.
- No one has said whether a pause after every +Y trip is intended.

### 2.4 Camera feed loss (camera recovery)

**Before (briefing §7).** A stale frame (over 120 ms) or a capture change raised `CameraFault`. The runner reopened the camera and recalibrated before playing again.

**In git.**

- **`a776f34` (Karstan):** after a `MotionFault`, the runner also checks for a fresh camera frame, and reopens and recalibrates if there isn't one. Trajectory video keeps recording through recovery.
- **`faa481f` (Karstan) and `7bc0615` (Patrick):** opening fails clearly if the camera doesn't negotiate the requested format, size and fps. The negotiated mode is recorded.

**`67eb17b` (Karstan Bock, 12/7 17:27), "Camera can disconnect and we recover."** Pulled into this checkout. It adds `camera_recovery.py`, plus changes in `intercept.py`, `goal_mouth.py`, `vision.py` (`has_fresh_frame()`, `close(timeout=...)`) and `home_screen.py`.

**On the robot.** The Jetson's `camera_recovery.py` (12/7 16:51) is byte-identical to the commit. Its `intercept.py` is that commit merged with Patrick's session's changes, with two differences from `origin/main`:

- It **lacks** git's newer wait for a blocked camera read outside scoreboard games (`CAMERA_CLOSE_RETRY_S = 10`, event `camera_recovery_waiting`).
- It still has the old 30 fps video help text and the first-iteration K2 `DetectionTiming` code.

- **`CameraReconnect`** reopens and recalibrates the camera **on a background thread**. It closes the old capture with a 0.20 s timeout, then retries every 0.25 s on errors.
- **In a scoreboard game, a camera fault no longer stops play.** The runner (`recover_game_camera()`):
  - restarts the motion worker from the Pico's idle state;
  - keeps sending heartbeats;
  - while no fresh frames arrive, runs **`CameraGoalSweep`**: the mallet sweeps back and forth across the goal using Pico telemetry only.
- **Sweep details** (`goal_mouth.py`):
  - The ends are the goal sweep's X range, kept 10 mm inside the X bounds, at Y = max(56 mm, Y floor + 12 mm).
  - Staging is at 0.50 m/s; sweeps use the goal sweep's 0.75 m/s.
  - Each move's duration also respects the model's speed and X/Y acceleration limits, plus 5 ms. The sweep suspends if a move would take more than 5 s, or if the Pico rejects one.
- **Back to play:** when the new camera is calibrated, play resumes (`ready_for_next_trial`).
- **Touchscreen:** the runner emits `camera_warning`, and the touchscreen replaces the model name with a gold **"Camera feed lost"** box.
- **Events:** `camera_recovery_retry`, `camera_recovery_sweep`.

**Evidence.**

- [deployed on Jetson].
- [unit tests] in `67eb17b`, which pass on an export of `origin/main` and on the merged checkout: `test_game_sweeps_at_the_goal_while_the_camera_reopens`, `test_camera_goal_sweep_uses_faster_speeds_and_respects_axis_acceleration`. The touchscreen test `test_camera_warning_keeps_gameplay_controls_and_clears_on_return` fails on Windows on `origin/main` (no `SIGUSR1`). On the merged checkout (`30cd791`) it failed earlier, because the warning text was cut in the narrower box at the test's `char_width=13` (§4.1). **Fixed after `30cd791` (Patrick's session, 12/7 19:21, uncommitted):** the warning box may now wrap to two lines, and the test checks that the whole message is drawn. On the panel's 9 px font it still fits on one line.
- No hardware log of a camera loss. The session report doesn't know whether it has been seen working.

**Gaps:** never seen on hardware.

### 2.5 Soft walls (Y and X upper bounds)

The values are in `homing_settings.json` → `measured_safe_workspace_mm` and `homing_config_generated.h`. The firmware enforces them after homing. The measured +Y switch stays at 639.445 mm.

| When | Source | Who | X max (mm) | Y max (mm) | Stated reason |
|---|---|---|---|---|---|
| to 12/6 | briefing §4 | n/a | 608.076 | 639.445 | equal to the switches |
| 12/6 15:39 | `575ed8e` | jak137 | 608.076 | 634.445 | the GP13 +Y trip. Jack: the model could request up to 632.445 mm, but "its trajectory can pass the requested endpoint when replanning from forward velocity" |
| 12/6 19:49 | `a776f34` | Karstan Bock | 608.076 | 629.445 | not recorded |
| 12/7 13:50 | `d37ebd5` | Patrick Zheng | 608.076 | 624.55 | not recorded |
| 12/7 | `30cd791` | Patrick's session | **598.076** | 624.55 | Patrick asked for 10 mm less (session report); no further reason given |

**Flash history (digests are SHA-256 prefixes of the settings JSON).**

1. 12/6: 634.445 per Jack's summary. The final 12/6 image had digest `94bbaeb6555ab7eb`.
2. 12/7 sweep, until about 18:55: `142f63a450fb0b11` (Y max 629.445), per the K3, K5 and K6 `meta.json` and the session report. Who flashed it after Jack's image is unknown.
3. **About 18:55 on 12/7: `dae03f6e3d105e0b`, verified by the session report** (X max 598.076, Y max 624.55, homing 40/20 mm/s).
   - So `b32fbc5…` (624.55 alone) was never flashed.
   - The Jetson's `homing_settings.json` and header (18:48) match `30cd791` exactly. My check: no diff.

**Runner side.**

- `a776f34`: a 2D model's `y_max` is cut to the firmware's instead of refusing to start.
- **`30cd791` (Patrick's session), deployed:** the same for `x_max`. Session report: without it every game would refuse to start, because "all 15 models on the Jetson were trained to 601.076, and the deterministic controller is configured to 603.076". A 1D policy still refuses, and none are deployed.
- Test: `test_lower_firmware_x_max_narrows_play_instead_of_refusing`.

**Gap:** no reason is recorded for 629.445, 624.55 or the 10 mm X cut.

### 2.6 Pico resets and serial loss

- **Unchanged:** the 12/3 USB-reconnect path. `rehome_after_reset()` still re-homes when the same Pico reconnects.
- **`a776f34`:** the host no longer cross-checks positions against the workspace. It relies on the Pico.
- **`30cd791`, deployed (Patrick's session):** after a reconnect, and at every game start, the scoreboard is never left waiting (§2.7).
- **Debounce mismatch:**
  - Repo `refactor-movement/settings.json`: `limit_debounce_us: 2000`, `scoreboard_power_adc: null`.
  - Jetson: 5000 µs, the commissioned scoreboard cutoffs (off 3400 / on 1500 counts on both channels) and `usb_reconnect_timeout_s: 30`.
  - The flashed Pico reported 5000 µs before and after the 18:55 flash. Session report: it was kept on purpose, by building with the Jetson's `movement_config_generated.h`.
  - **Building from the repo's `settings.json` would flash 2000 µs and drop the scoreboard calibration.**
- **Flashing tip** (Jack's summary): a flash that fails with a USB I/O error worked on retry from BOOTSEL with `--port auto`, with motor power off.
  - **The 18:55 flash repeated this** (Patrick's session):
    - Over SSH, `movement.py flash` needs sudo to mount the BOOTSEL drive (UDisks refuses), so it was run in a terminal where Patrick typed the password.
    - The first run wrote the image. The new firmware enumerated, then dropped back to BOOTSEL 0.44 s later (kernel log), and the script ended with a raw `(5, 'Input/output error')`.
    - The second run, starting from BOOTSEL, verified: CONFIG showed `dae03f6e3d105e0b`, x_max 598.076, y_max 624.55 and motor pull-downs on.
    - Suspected cause, not confirmed: the 1200-baud BOOTSEL touch leaves `ttyACM0` at 1200 baud, and the first reopen looks like another touch to the Arduino-Pico core.

### 2.7 Scoreboard state faults (`30cd791`; deployed)

Patrick's session did this, in `intercept.py`, `worker.py`, `home_screen.py`, their tests and `touchscreen/README.md`. The Jetson's `worker.py` matches `30cd791` exactly. Its `intercept.py` and `home_screen.py` contain these changes merged with Karstan's `67eb17b` camera and stall work. `30cd791` contains the same merge; its `home_screen.py` is identical to the Jetson's (§1).

**Behavior.**

- **Game start and recovery:**
  - If the Pico rebooted with the display on (`awaiting_restore`), restore the saved score, or zero the board if none is saved.
  - If the display still shows the last game's win, zero it.
  - Failures are reported, and play continues.
- **Display power returns mid-game:** the worker zeroes the board itself (`scoreboard_auto_reset`).
- **Reset score button:**
  - Two taps within 3 s. The second sends SIGUSR2, and the worker sends `SCORE_RESET`.
  - The worker gives up after 1 s with no reply. The panel gives up waiting for 0–0 after 8 s.
  - A failed reset does not fault play. An accepted reset is written to the journal, so a later reboot doesn't restore the old totals.
- **Score titles:** Live score, Last score, Scoreboard off, Syncing score, Scoreboard error.

**Why** (session report): it fixes likely causes of the score mismatch:

- the Pico ignored goals while stuck "waiting", and nothing got it out without a tap;
- after a win, the next game could restore the old score;
- "Resetting..." could finish before the reset happened.

**Evidence.**

- [unit tests]: five tests in `refactor/tests/test_pipeline.py` (§4.1), plus touchscreen tests.
- **[tested on hardware]**, first version: the Reset score button took 1–5 to 0–0 at 16:37 on 12/7 (session report).
- **[deployed on Jetson]**, cleaned-up version: deployed at 18:48–18:51. `model-picker.service` became active at 18:54:28 (my check), after that deploy, so the cleaned-up version is the one loaded.
- **Not yet run on the table:** resume, new game after a win, display power cycle, Pico reboot.

**False "Reset failed" after a game start (found and fixed 12/7 evening, Patrick's session; after `30cd791`, uncommitted).**

- **Symptom:** Patrick saw "Reset failed" on the panel now and then.
- **Logs** (the `model-picker` journal, which holds the runner's JSON lines, 18:54–19:16):
  - Zero `score_reset_failed` events all day.
  - Every Reset score tap (18:56, 18:59, 19:09:53) was accepted, and the Pico's `reset` event (0–0) followed about 0.2 s later.
  - The two false failures followed game starts that zeroed a board still showing the last win: 19:09:24 (2–9) and 19:15:13. Each time the runner logged `scoreboard_auto_reset`, then a direct read showing `playing` 0–0.
- **Cause:** the panel marked "Resetting..." on `scoreboard_auto_reset` and cleared it only on a streamed `"kind": "reset"` event. A game-start reset is confirmed by a direct read (`"kind": "snapshot"`), and the Pico's reset event is then dropped as older than that read. So the panel waited its 8 s and showed "Reset failed" next to a correct 0–0.
- **Fix** (`touchscreen/home_screen.py`):
  - "Resetting..." also clears on a snapshot showing `playing` 0–0.
  - While resetting, `scoreboard_read_failed` (which is how a failed game-start reset is reported) now shows "Reset failed".
  - Test: `test_game_start_reset_of_a_won_board_is_not_reported_as_failed`, which replays the 19:09 sequence.
- **Evidence:** [unit tests] (46 touchscreen tests pass on Windows with `SIGUSR1`/`SIGUSR2` stubbed). **Copied to the Jetson at 19:21, but not loaded:** `model-picker.service` has run since 18:54:28 and needs a restart (sudo) between games.

**Gap:** those four table checks, and the restart that loads the fix.

### 2.8 Touchscreen, runner and audio process faults

- **Manual Re-home: `2dd9620` (jak137, 12/6).**
  - **Re-home** sits beside Playlists, and on the Motion paused screen. The tap sends SIGUSR1.
  - The runner stops, waits for idle, runs HOME, and resumes the match with the score kept.
  - `paused()` now waits for a re-home request instead of looping forever.
  - Evidence: [unit tests], [deployed on Jetson] (SIGUSR1 support is in the deployed `home_screen.py`). Not checked on the panel (Jack's summary; session report).
- **Duplicate PulseAudio: `6a742b8` (Patrick, 12/7).**
  - Commit message: ALSA's PulseAudio hook in each `gst-launch` autospawned a second daemon, which "held the USB speakers for several seconds and made songs fail as 'Speaker is busy'".
  - Fix: `autospawn = no` through `PULSE_CLIENTCONFIG`.
  - Evidence: [unit tests], [deployed on Jetson] (the Jetson's `music_player.py` matches the commit), **[tested on hardware]** (songs played on the panel; session report).
- **Import dependency: `9a5beee` + `575ed8e` (jak137).**
  - The repo's `controller_picker.py` imports `music.py` and `scoreboard_power.py` at module level, and `home_screen.py` imports `controller_picker`.
  - The Jetson has neither file and keeps an older `controller_picker.py` that doesn't import them, so it boots fine.
  - **Deploying the repo's `controller_picker.py` alone would break the boot touchscreen.**

### 2.9 Other fault handling

- **Disk space for trajectory video** (`faa481f`, Karstan, 12/6; `f687eb4`, 12/7):
  - The recorder refuses to start unless free space ≥ (seconds × fps + 1) × estimated frame size + 64 MB. The frame estimate at 720p is 200,000 bytes for YUYV and 262,008 for MJPEG.
  - It stops writing below the 64 MB reserve.
  - The Jetson's `intercept.py` still uses the older 30 fps recorder.
- **MOVE ordering in the Pico** (`2dd9620`): MOVE is dispatched before the generic `homing_busy` gate, and rejects `homing_busy` itself. The behavior is the same; the change was made for K3 timing.

---

## 3. Other system changes

**Vision and camera (YUYV).**

- **`faa481f` (Karstan, 12/6)** added YUYV capture and `--camera-format`.
  - Its `WORK_SUMMARIES/Dec6_yuy2-k2-results.md` reports mean detection latency of 32.74 ms with MJPEG against 12.84 ms with YUYV, and P95 of 38.73 against 17.41 ms.
- **`7bc0615` (Patrick, 12/6)** put the default in `refactor-vision/settings.json` (`"format": "YUYV"`) and `vision.DEFAULT_CAMERA_FORMAT` (YUYV, or MJPG on macOS), and records the negotiated mode.
- **The `e385773` merge (Karstan)** set the constant to `'YUYV'` unconditionally. That edit is only in the merge commit.
- **On the robot:** the Jetson's vision `settings.json` has no `format` key, so YUYV comes from `DEFAULT_CAMERA_FORMAT` in the Jetson's `vision.py`. The 12/7 runs recorded YUYV 1280×720 at 120 fps. [tested on hardware]
- **`420a9f3` (Karstan):** opponent-paddle tracking is now opt-in per launch.

**Jetson runtime (Python 3.6).** `b284d55` (Patrick, 12/6) removed dataclasses from `tools/compare_trajectories.py` and `tools/trajectory_video_overlay.py`. The Jetson runs Python 3.6.9, which has no dataclasses module. [tested on hardware]: the K6 analysis ran on the Jetson.

**Limit-switch config.**

- `c0d3283` (Patrick, 12/7) marked `bottom_left` (GP10) as not installed and regenerated the header. The digest became `142f63a450fb0b11`, equal to the Pico's CONFIG at the time.
- Installed switches: top_left, top_right, top_middle, bottom_middle.

**Homing (`30cd791`; another agent, per the session report; flashed 18:55).**

| Setting | Before | After |
|---|---|---|
| Seek speed | 30 mm/s | 40 mm/s |
| Backoff speed | 15 mm/s | 20 mm/s |
| Latch speed | 3 mm/s | 3 mm/s |
| Phase timeout | x 30 s, y 31 s | x 25 s, y 26 s (formula `ceil(seek travel / 40 + 10 s)`) |
| `validate_homing.py` speed cap | 30 mm/s | 40 mm/s |

- The only reason recorded is the JSON note "raised to 40/20 mm/s".
- That note also says "Bounds … unchanged", but the X bound was changed separately (§2.5).
- The JSON's `workspace_source` text still says "HOME-only recovery", which has been out of date since `575ed8e`.
- `validate_homing.py` on the Jetson is dated 18:41 (other agent). Whether it holds the 40 cap wasn't checked.

**Touchscreen UI.**

- Re-home (§2.8) and Reset score with score titles (§2.7).
- The "Camera feed lost" box (§2.4; Karstan, `67eb17b`).
- `home_screen.py` (Patrick's file per the briefing) now has edits from:
  - Jack: `2dd9620`, `3ce7ecc`;
  - Karstan: `420a9f3`, and before this window `20f7438` and `3651c1b` on 12/5;
  - Karstan: the camera warning in `67eb17b`.

**Trajectory video (Karstan).**

- **`a776f34`:** recording continues through faults, and limit trips appear in the overlays and `limit_trips.csv`.
- **`faa481f`:** the recorder saves at most 30 fps, as JPEG.
- **`f687eb4`:** the cap is raised to 60 fps.

**RL (Karstan; training code only). No new models were committed, and none is known to be deployed.**

- **`1d1938a` (12/6), "Took Jonah's model and fine-tuned it on bank shots that increased in speed over the training".** Adds `train_jonah_banks.py`, `train_task533_speed_caps.py` (forward-speed reward caps 3–6), `offense_curriculum.py` and tests.
- **`027ad5b` (12/7), "Add full-rail bank defense curriculum".** Adds `full_rail_curriculum.py`, `train_full_rail.py`, the cluster submit script and tests.
- **Dashboard (`aa54461`, 12/7):** shows total training time and includes local results. It is read-only.
- Evidence: [code only].

**Other.**

- `refactor/repeat_axes.py` (jak137): repeated back-and-forth or square moves.
- `9a5beee` (jak137) added a `SCOREBOARD_POWER` command to the top-level `gantry/gantry.ino`. Session report: the Pico runs `refactor/refactor-movement/gantry/`, and nothing running uses the top-level sketch. [code only, unused]

---

## 4. Table of every change

Dates are 2026. "WT + Jetson" means the change was in the working tree only, uncommitted, when it was deployed, and is now committed as `30cd791`. "Jetson" means only on the Jetson, not in git.

| Date | Author | Area | Summary | Evidence | Ref |
|---|---|---|---|---|---|
| 12/6 13:34 | jak137 | Touchscreen / orig. firmware | Picker Music tab and scoreboard pulse; `SCOREBOARD_POWER` in top-level `gantry.ino` | code only (unused) | `9a5beee` |
| 12/6 15:39 | jak137 | Firmware + runner | Limit trip → backoff or pause instead of HOME | flashed on Pico; unit tests; physical trip never verified | `575ed8e` |
| 12/6 15:39 | jak137 | Runner + vision | Goal-mouth detector and sweep | deployed on Jetson; no tests; not seen clearing a puck | `575ed8e` |
| 12/6 15:39 | jak137 | Soft wall | Y max 639.445 → 634.445 | flashed 12/6 (summary) | `575ed8e` |
| 12/6 16:44 | jak137 | Touchscreen + runner | Manual Re-home (SIGUSR1) | unit tests; deployed; not checked on the panel | `2dd9620` |
| 12/6 17:51 | Karstan Bock | RL | Speed-cap fine-tune of Jonah's model; offense curriculum | code only | `1d1938a` |
| 12/6 19:49 | Karstan Bock | Firmware + runner | Latched-switch backoff; failure masks; host workspace checks removed; camera checked after motion faults; Y cap for 2D | flashed on Pico; unit tests | `a776f34` |
| 12/6 19:49 | Karstan Bock | Soft wall | Y max 634.445 → 629.445 | flashed (12/7 sweep CONFIG) | `a776f34` |
| 12/6 20:26 | Karstan Bock | Vision | Opponent tracking opt-in | code only | `420a9f3` |
| 12/6 21:12 | Karstan Bock | Vision / video | YUYV capture; 30 fps JPEG recorder; disk checks | tested on hardware (YUY2 summary) | `faa481f` |
| 12/6 22:22 | Patrick Zheng | Jetson runtime | Trajectory tools on Python 3.6 | tested on hardware | `b284d55` |
| 12/6 22:22 | Patrick Zheng | Vision | YUYV default in settings; negotiated mode recorded | tested on hardware | `7bc0615` |
| 12/7 10:14 | Patrick Zheng | Limit config | `bottom_left` off; repo matches flashed digest | flashed (CONFIG match) | `c0d3283` |
| 12/7 11:44 | Karstan Bock | RL | Full-rail bank defense curriculum | code only | `027ad5b` |
| 12/7 11:46 | Karstan Bock | Video | 60 fps trajectory video | code only (the Jetson runs 30 fps) | `f687eb4` |
| 12/7 13:50 | Patrick Zheng | Soft wall | Y max 629.445 → 624.55 | flashed 18:55 together with the WT changes | `d37ebd5` |
| 12/7 13:52 | Karstan Bock | Dashboard | Total training time; local results | code only | `aa54461` |
| 12/7 13:59 | Karstan Bock | Merge | Merge-only edits (YUYV constant, GPIO 10 test) | n/a | `e385773` |
| 12/7 14:10 | Karstan Bock | Stall | X-only recovery move | unit tests | `ab6c6fc` |
| 12/7 14:35 | Karstan Bock | Stall | 0.6 s loss below Y 150 mm; U-route | unit tests; superseded on the Jetson | `f43cb38` |
| 12/7 16:18 | Patrick Zheng | Audio | No second PulseAudio | unit tests; deployed; tested on hardware | `6a742b8` |
| 12/7 17:27 | Karstan Bock | Camera | `CameraReconnect` + `CameraGoalSweep` + "Camera feed lost" panel box | deployed (identical file on Jetson); unit tests; not seen on hardware | `67eb17b` |
| 12/7 17:27 | Karstan Bock | Stall | `stationary_puck` trigger; majority-missed loss rule; 20 mm repeat tolerance; 75 mm crossover | deployed (identical file on Jetson); unit tests | `67eb17b` |
| 12/7 17:28 | Karstan Bock | Merge | Brings his branch up to date with `main`; no conflict edits | n/a | `66b992b` |
| 12/7 | Patrick's session | Scoreboard | Never leave the board waiting; auto-reset on power return; Reset score button | unit tests; first version tested on hardware 16:37; deployed 18:48–18:51 | WT + Jetson |
| 12/7 | Patrick's session | Soft wall + runner | X max 608.076 → 598.076; 2D `x_max` cut to firmware | flashed 18:55 (`dae03f6e3d105e0b`); deployed; unit tests | WT + Jetson |
| 12/7 ~17:27 | another agent | Homing | Seek/backoff 40/20 mm/s; timeouts 25/26 s; validator cap 40 | flashed 18:55 | WT + Jetson |
| 12/7 ~17:27 | another agent | Goal sweep | Sweep Y 57 → 56 mm | deployed 18:41 | WT + Jetson |
| before 12/7 | unknown | Config | Jetson `settings.json`: debounce 5000 µs, scoreboard cutoffs 3400/1500, `usb_reconnect_timeout_s` 30 | flashed (5000 µs in CONFIG) | Jetson |
| 12/7 19:21 | Patrick's session | Touchscreen | No false "Reset failed" after a game-start reset; a failed game-start reset is reported | unit tests; copied to the Jetson, loads on the next `model-picker` restart | WT + Jetson |
| 12/7 19:21 | Patrick's session | Touchscreen | "Camera feed lost" wraps to two lines instead of being cut; Karstan's camera-warning test fixed | unit tests; copied to the Jetson, loads on the next restart | WT + Jetson |

### 4.1 Test runs (12/7, this PC: Windows, Python 3.13)

"HEAD" is the old commit `3f4402e`, exported with `git archive`. "WT" is the old working tree (`3f4402e` plus the uncommitted work). "origin/main" is `66b992b`, exported with `git archive` (it includes Karstan's `67eb17b`, without the uncommitted work). **"Merged"** is the checkout after the pull: `66b992b` plus the uncommitted work, with the conflicts resolved. That tree was then committed unchanged as `30cd791`.

| Suite | HEAD | WT | Notes |
|---|---|---|---|
| `pytest refactor/tests` | 15 failed, 78 passed, 7 skipped | 16 failed, 82 passed, 7 skipped | 15 on both are `test_launcher.py`: bash's `python3` on this PC has no `cv2` (environment). The extra WT failure is `test_match_v4_maps_two_actions_to_xy_motion`. |
| `refactor/tests` without the launcher tests | 1 failed, 77 passed | 1 failed, 82 passed | The failure is `test_match_v4…` ("Policy/camera watchdog expired"). It passes alone on HEAD and WT (3/3 each). In full-suite runs it failed 1 of 2 times on HEAD and 3 of 3 on WT. It's timing-sensitive, so the WT changes can't be blamed for it. **origin/main:** 1 failed (the same test), 84 passed. `test_pipeline.py` alone: 70/70. The 13 stall and camera tests: 13/13. **Merged:** 1 failed (the same test), 89 passed, 7 skipped. `test_pipeline.py` alone: 75/75. |
| `pytest touchscreen` | 2 failed, 40 passed | 4 failed, 41 passed | origin/main: 3 failed, 40 passed (adds `test_camera_warning_keeps_gameplay_controls_and_clears_on_return`, which fails for the same reason). All failures are Windows-only: `signal.SIGUSR1`/`SIGUSR2` don't exist, plus the pre-existing `test_controller_picker` bash failure (briefing §11). Not run on Linux. **Merged:** 5 failed, 41 passed. Four are Windows-only: the `test_controller_picker` bash failure, and the Re-home and both Reset score tests, which fail for lack of `SIGUSR1`/`SIGUSR2`. The fifth, `test_camera_warning_keeps_gameplay_controls_and_clears_on_return`, now fails earlier, at its `"Camera feed lost"` text check. The merge moved the warning into the narrower `RUN_MODEL` box (164 px of text width). The test fixture uses `char_width=13`, at which the text estimates to about 199 px and is cut to "Camera feed...". At the default `--char-width 9`, which is what the Jetson's `model-picker.service` runs (no flag), it estimates to about 138 px and fits. **After the 19:21 fix** (Windows, `SIGUSR1`/`SIGUSR2` stubbed, the `test_controller_picker` bash test deselected): 46 passed, 0 failed, including the camera-warning test and the new false-"Reset failed" test. |
| `decision_making/tests/test_full_rail_curriculum.py` | not run | not run | `mujoco` isn't installed |
| `tools/campaign_dashboard/test_dashboard.py` | 9 failed, 16 passed | same | Needs `--import-mode=importlib`. Failures include a Windows symlink-privilege error. Not diagnosed. |
| C++ (`test_home_motion.cpp`, etc.) | not run | not run | no compiler on this PC |

---

## 5. Corrections to report-briefing.md

| § | Briefing says | Correct statement now |
|---|---|---|
| 2 | "Camera (USB, MJPEG)" | YUYV (YUY2) 1280×720 at 120 fps by default since 12/6. |
| 4 | "The repo's `homing_settings.json` is out of date: it still marks bottom_left as installed." | Fixed 12/7 (`c0d3283`). |
| 4 | "Measured safe workspace (mm)… x 54.864–608.076, y 55.245–639.445" | Those are still the switch endpoints. The flashed travel bounds since about 18:55 on 12/7 are **x 54.864–598.076, y 55.245–624.55** (`dae03f6e3d105e0b`). Y max went 639.445 → 634.445 (12/6) → 629.445 → 624.55. |
| 5 | "On a trip, the firmware stops immediately and attempts HOME once." | Since 12/6 (flashed): it stops, backs off the latched switch (release + 5 mm), keeps the step-count position, and the runner resumes in continuous 2D play. If the trip is ambiguous, the Pico wasn't homed, or the result is outside the bounds, it pauses until a HOME. With Y max below the +Y switch, a +Y trip with accurate step counts pauses. Physical trip and resume never verified. |
| 5 | "Debounce: 2 ms in normal motion" | The flashed Pico uses **5 ms** (5000 µs, built from the Jetson's settings). The repo still says 2000 µs. |
| 5 | "seeks at 30 mm/s, latches at 3 mm/s, backs off at 15 mm/s" | Flashed since 12/7 18:55: **40 / 3 / 20 mm/s**, with phase timeouts of 25 s (X) and 26 s (Y). Committed in `30cd791`. |
| 7 | "Camera: 1280×720 MJPEG requested at 120 fps." | YUYV by default. |
| 7 | "a camera reopen forces recalibration" | Still true. Since `67eb17b` (Karstan, 12/7; deployed), during a scoreboard game the reopen runs in the background while the mallet sweeps the goal, and the panel shows "Camera feed lost". |
| 8 | "Stall recovery: after 1 s without a reliable puck, or 1 s of repeated targets with a still puck, it makes one random recovery move, then holds 250 ms." | Git (`f43cb38`): 0.6 s loss timeout below Y 150 mm, and a 3-leg U route when the paddle or puck is low. `67eb17b` (Karstan, 12/7 17:27; deployed): additionally a `stationary_puck` trigger (puck within 15 mm for 1.5 s), loss judged as most frames missing over the window, 20 mm repeat tolerance and a 75 mm crossover. Only the old random version is logged on hardware. |
| 8 | (no mention) | The runner also has the goal-mouth sweep (§2.2), manual Re-home (§2.8), resume after backoff (§2.3), and the camera-loss goal sweep (§2.4, `67eb17b`). It cuts a 2D model's X and Y limits to the firmware's instead of refusing to start. |
| 10 | "the touchscreen code was kept 3.6-compatible" | The trajectory and benchmark tools are now 3.6-compatible too (Python 3.6.9). |
| 10 | (new) | The Jetson's `~/refactor` and `~/touchscreen` are not git checkouts. They hold teammates' uncommitted edits, plus repo changes deployed on top. Their `refactor-movement/gantry/` source is older than the flashed image. |
| 11 | page list; "The picker's code was reused unchanged." | Added: Re-home, Reset score (two-tap), score status titles, and "Camera feed lost" (Karstan, `67eb17b`). The repo's `controller_picker.py` was changed by Jack and now needs `music.py` and `scoreboard_power.py`. The Jetson keeps an older picker. |
| 11 | music playback | "Speaker is busy" failures at boot came from a second, autospawned PulseAudio. Fixed in `6a742b8`; songs played on the panel afterwards. |
| 11 | "16 pytest tests … pass on Windows" | 42 tests at HEAD, 45 with WT. The Re-home and Reset score tests fail on Windows only (no SIGUSR1/2). |
| 12 | "Neither is implemented." | **Before this window:** the win screen with Play again and Menu, plus restoring saved totals after a Pico reboot, were committed 12/5 by Karstan Bock (`20f7438`). On 12/7 Patrick's session added auto-resolution of a waiting scoreboard and a Reset score button (deployed; Reset worked on hardware at 16:37). |
| 13 | "Update the repo's `homing_settings.json` to the 4 installed switches." | Done (`c0d3283`). |
| 13 | "score display, win screen, score restore" | Implemented (12/5, 12/7). The table checks (resume, new game after a win, display power cycle, Pico reboot) are still open. |
| 14 | timeline ends at 12/5 | **12/6:** limit backoff, goal sweep, Re-home (Jack); YUYV; Y max 634.445 then 629.445. **12/7:** K1–K6 sweep; switch config matched; stall recovery redesigned (Karstan; another version on the Jetson); camera-loss recovery on the Jetson; PulseAudio fix; Reset score; X max 598.076 and Y max 624.55 flashed with homing at 40/20 mm/s (about 18:55). |

---

## 6. Open questions for Patrick

1. **Reasons:** what are the reasons for Y max 629.445 (`a776f34`) and 624.55 (`d37ebd5`), and for the 10 mm X cut? The report should give them or say "reason not recorded".
2. **+Y trips:** is a pause after every +Y trip (Y max 624.55, below the switch at 639.445) intended? Has a physical trip → backoff → resume been run?
3. **Debounce:** which value is intended, 5 ms (flashed) or 2 ms (repo)? Should the Jetson's `settings.json` (with the scoreboard cutoffs) be committed so a repo build doesn't drop the calibration?
4. **Other agent:** who ran the "other agent" that changed the homing speeds and sweep Y? (The camera recovery and `stationary_puck` code is Karstan's, `67eb17b`.)
5. **Seen working?** Have the goal sweep, the camera-loss sweep, `stationary_puck` recovery or Re-home been seen working on the table?
6. **Table checks:** will the four score checks be run before the demo?
7. **Repo state:** the scoreboard and Reset score changes, the X bound, homing 40/20 and sweep Y 56 mm are committed and pushed as `30cd791`, on top of Karstan's `66b992b`. The stash `pre-pull uncommitted work 2026-12-07` is kept as a backup. The 19:21 touchscreen fixes (false "Reset failed", camera warning wrap and its test) are uncommitted and not yet loaded on the panel (§2.7).
8. **Pico flash history:** who flashed the Pico between Jack's 12/6 image (`94bbaeb6…`) and the 12/7 sweep image (`142f63a4…`)?
9. **RL:** will any model from the speed-cap or full-rail campaigns be on the Jetson for the demo?

# Lost-puck recovery and goal-mouth changes, 12/7 night – 12/8: delta on top of report-changes-dec6-7.md

## 1. Summary and how to use this file

Read `report-briefing.md`, then `report-changes-dec6-7.md`, then this file. Where they disagree, this file is newer. It replaces §2.1 (stall recovery) and §2.2 (goal sweep) of `report-changes-dec6-7.md` for the lost-puck case, and adds a Y-floor remeasurement to §2.5.

In one paragraph: a lost puck used to get one recovery move and then nothing. Now the runner keeps searching until the camera sees the puck again. If the puck was last seen low (or the mallet is low), it alternates a short "n"-shaped pass along the back of the robot's half with four fast sweeps across the goal mouth at the lowest Y the gantry can reach. If both are high, it repeats a random recovery move. It checks for the puck on every camera frame, and needs 0.2 s of steady sightings before it hands control back to the policy. Everything here was done in Patrick's Claude session on the night of 12/7 – 12/8, deployed to the Jetson, and run on the table.

Evidence tags are the same as in `report-changes-dec6-7.md` §1.

Sources: the repo diff of this session's commit, the `model-picker` journal on the Jetson (`jetson@192.168.137.148`, read with `journalctl` over SSH), and offline tests run on this PC. Times are EST.

---

## 2. Why the bounds change didn't bring the mallet closer to the goal

**Patrick's report:** "even when we lower the y bounds (upper and lower), the gantry does not appear to move closer to its goal."

**Finding 1: the Y floor is defined by the y_min switch, so lowering it in software only relabels the same spot.**

- Homing sets the Y coordinate to the configured trigger value at the moment the y_min switch trips (`homing.cpp`, `setCoordinate` on the latch edge). The Y lower bound is the same number (`homing_config_generated.h`: `YMIN`).
- On 12/7 night another agent changed both from 55.245 mm to **51.4 mm** ("user remeasured the y_min trigger at 51.4 mm"), and moved Y max down by the same 3.845 mm to **620.705 mm** so the far limit stays at the same physical place. The goal sweep Y went from 56 to **52 mm**.
- Physically, the sweep moved from 0.755 mm above the switch trip point to 0.6 mm above it: about 0.15 mm closer. The closest the mallet can get is the switch trip point, whatever the number. A bound below it would press the switch and cause a limit trip.
- `Y_MIN` in `gantry/config.h` has no effect while homing is enabled: `setup()` overwrites it with the homing values.
- **[flashed on Pico]**, by inference: the Pico accepted goal-sweep MOVEs to y = 52 mm on 12/8 (zero `move_rejected` events since midnight). The runner's scripted-move check uses the Y min the Pico reports in CONFIG, so the Pico's Y min is at most 52 mm. The Jetson's `homing_settings.json` and `homing_config_generated.h` equal the committed ones. The CONFIG digest (`f2af3f200a84c884`) was not read directly, because the service holds the serial port.

**Finding 2: what Patrick watched was stall recovery, not the goal sweep.**

- The 12/7 journal (12 h before 23:47) has **zero** `goal_sweep_*` events. Every low move came from stall recovery (`stall_recovery_queued`, reasons `puck_lost` and `stationary_puck`).
- Stall recovery stays inside the **model's** trained workspace. The running model (`xy_i05_seed202.npz`, metadata `y_min: 0.062245`) bottoms out at **62.245 mm**, about 7–11 mm above the switch trip point. That matches the roughly 8 mm gap Patrick saw, and no Pico bound change could move it.
- The goal sweep needs the puck seen **still** in the goal mouth for 1 s. A puck under or behind the low mallet is "lost", not "still", and `puck_lost` fires first (0.6 s). So the sweep almost never ran.
- Two of the 12/7 `puck_lost` recoveries with the last fix in the goal mouth came about 1–2 s after an opponent goal on the scoreboard (22:58:30 and 23:26:32). The puck had gone into the goal.

**Also checked:** `CameraGoalSweep` (camera recovery, §2.4 of the Dec 6–7 doc) is used for every policy, not only the deterministic one. It sweeps at max(52 mm, model Y min + 12 mm), so about 74 mm with this model. It runs only while the camera is being reopened.

---

## 3. The lost-puck retry loop

**Code:** `refactor/refactor-intercept/goal_mouth.py` (`LostPuckSearch`, constants `SEARCH_WAIT_S = 2.0`, `SEARCH_SWEEP_PASSES = 4`, `FOUND_S = 0.2`), hooks in `intercept.py` (`run_trials`, `start_lost_search`, `lost_low_puck`), and `stall.py` (`recovery_waypoints`). Author: Patrick's Claude session, at Patrick's request.

**Trigger (unchanged, Karstan's `67eb17b`):** `puck_lost` = more than half the frames in the last 0.6 s (puck last seen below 150 mm) or 1.0 s (otherwise) had no puck.

**"Low" (unchanged rule, now also used by the loop):** the puck was last seen below 150 mm (`LOW_Y_M`) **or** the mallet is below 150 mm.

**Loop:**

1. **First recovery**, as before:
   - Low: the "n" (Karstan's U route). Up to y = 75 mm (or the current Y if higher), across to 5 mm inside the far X bound, down to the model's Y min. Each leg settles before the next.
   - High: one random move inside the model's workspace.
2. **Wait 2 s** (`lost_puck_search_waiting`, with `low: true/false`).
3. If the puck is still lost:
   - **Low:** stage at (250, 52) mm at 0.20 m/s, then **4 sweeps** between x = 250 and 410 mm at y = 52 mm, 0.75 m/s peak (`lost_puck_search_sweep`, `sweep_pass` 1–4; `lost_puck_search_sweeps_done`). These are "scripted" moves, checked against the Pico workspace, not the model's, which is how they get below 62.245 mm.
   - **High:** `lost_puck_search_retry`, no extra motion.
4. **Recovery again** (back to step 1). Low/high is re-evaluated each time from the current mallet Y and the last puck fix, so a random move that ends low leads to the n and sweeps.
5. This repeats until the puck is found.

**Checking for the puck:** on every camera frame, so between and during every move. A puck counts as found when it is seen (on the table, or in the goal-mouth region) on every frame for 0.2 s (`lost_puck_search_found`). One stray frame does not end the search. After that, normal play runs. If the puck disappears again for 2 s before loss detection has re-armed, the search restarts (`lost_puck_search_lost_again`).

**Every way a recovery can fail now feeds back into the loop.** Before, these left the gantry idle until the puck reappeared:

| Case | Before | Now |
|---|---|---|
| High loss after the one random move | idle | random move every ~2.4 s |
| The Pico rejects the n or random move (`stall_recovery_rejected`) | idle | wait 2 s, then sweep (low) or retry |
| No recovery path from the current position (`stall_recovery_unavailable`) | idle | wait 2 s, then sweep (low) or retry |
| The Pico rejects a sweep move (`lost_puck_search_rejected`) | n/a | back to recovery |
| Sweep line outside the Pico workspace (`lost_puck_search_unavailable`) | n/a | back to recovery |
| One false puck frame during the search | n/a (one frame cancelled it) | ignored (0.2 s rule) |

**Bugs found on the table and fixed (same session):**

- **No n between rounds of sweeps** (23:47 run). After the sweeps the mallet is at 52 mm, below the model's 62.245 mm floor, and `recovery_waypoints` refused to plan from below the floor (`stall_recovery_unavailable` after every round). Fix: plan as if starting at the floor; the first leg still climbs from the real position.
- **Search not started when only the mallet was low.** The first version checked only the puck's Y. Fix: same "puck or mallet below 150 mm" rule as the n.
- **Planner refused a mallet a hair outside a bound.** Telemetry can read slightly past a bound the mallet was sent to: y = 62.2449 mm vs 62.245 at the floor, or just past the X or Y max after play (00:07:44 – 00:07:50, `low: false`, unavailable every 2 s). Fix: a mallet within 1 mm outside a bound (`BOUND_SLACK_M`) plans from the bound. Further outside still returns no path.

**Evidence.**

- **[tested on hardware]**, final loop version, 12/8 00:06 – 00:13 (service started 00:06:03, files deployed 00:04): 53 `stall_recovery_queued` (50 `puck_lost`, 4 `stationary_puck`, counted since midnight), 33 single-waypoint random moves, 34 `lost_puck_search_retry`, 6 rounds of 4 sweeps, 16 `lost_puck_search_found`, 0 `move_rejected`, 0 `goal_sweep_queued`. Every `stall_recovery_unavailable` was followed by `lost_puck_search_waiting`, so the loop never stopped.
- **[tested on hardware]**, earlier versions, 12/7 23:47 – 23:59: the sweeps ran (`sweep_pass` 1–4 at y = 52 mm, 0.32 s each), and the n bug above shows in the log.
- **[deployed on Jetson]**, bound-slack fix: copied 12/8, after the 00:06 – 00:13 run. **It loads on the next `model-picker` restart; it has not run on the table.**
- **[unit tests]**: the repo's 18 recovery/stall/sweep tests pass. The full `refactor/tests` suite has the same 15 failures as before the change (`test_launcher.py`, no `cv2` for bash's `python3` on this PC), plus the known timing-sensitive `test_match_v4_maps_two_actions_to_xy_motion`, which passes alone.
- **Offline loop tests** (fake camera and gantry driving the real `run_trials`; not in the repo): high loss for 12 s gives a random move about every 2.4 s; a one-frame flicker doesn't end the search; found for 0.4 s then gone gives `lost_again` after 2 s and a new n; a puck that returns for good hands back to the policy.

---

## 4. Goal sweep (still puck in the goal mouth) now repeats

`GoalSweep` in `goal_mouth.py` used to make one pass and stop. Now, after each pass, it sweeps back the other way as long as the puck was seen in the goal mouth within the last 1 s (`MOUTH_SEEN_S`; the mallet hides the puck as it passes). It stops when the puck is seen on the table outside the mouth, or after 10 passes (`MAX_SWEEP_PASSES`, in case a static mark in the mouth looks like a puck). `goal_sweep_queued` now carries `sweep_pass`, and `goal_sweep_complete` carries `passes`.

**Evidence:** [deployed on Jetson]; offline test (puck in the mouth until 3 s → 4 passes; never leaves → 10). **Not seen on the table**: the trigger (puck seen still in the mouth for 1 s) has not fired in any log (§2, Finding 2). In practice the lost-puck loop's sweeps (§3) are what sweep the goal mouth.

---

## 5. How this fits with the rest of the fault tolerance

Order of precedence inside one frame of `run_trials` (continuous play, 2D model):

1. **Goal sweep** (§4) runs first, but only when the puck is seen still in the mouth. When it starts, it resets stall detection and cancels any lost-puck search: the puck has been found.
2. **A stall recovery in progress** (n, random or stationary-puck legs) runs to completion. Each leg must settle within `park_timeout_s`, or a `MotionFault` is raised.
3. **The lost-puck search** (§3), if active, owns motion and blocks the policy until the puck is found.
4. **Stall detection** (`puck_lost`, `stationary_puck`, `repeated_destination`) queues new recoveries.
5. Otherwise the **policy** plays.

**Pico soft walls and planner (unchanged):** every MOVE from the search, n or sweeps is still checked by the Pico's planner against its walls, speed and acceleration limits. A refused MOVE comes back as `move_rejected` and now restarts the loop instead of leaving it idle. The sweeps run 0.6 mm above the y_min switch trip point (§2). If the step count drifts by more than that, the y_min switch will trip and the limit recovery below takes over.

**Limit-switch trips (`backoff_or_pause`, Dec 6–7 doc §2.3):** a trip raises `MotionFault` in the runner ("Firmware owns limit recovery; trial stopped"), which ends `run_trials`. The Pico backs off the latched switch on its own, and the runner resumes play from there (`resuming_after_limit_backoff`) or restarts the game. Stall and search state start fresh in the new `run_trials`. The search doesn't remember the lost puck across a trip. If the puck is still missing, it is detected as lost again and the loop restarts.

- **Observed 12/8:** two X-min trips (`top_middle`, GP16, mask 65536) at 00:08:50 and 00:11:29. Both were on the n's fast leg toward x = 66.9 mm, which is 12 mm inside the switch at 54.864 mm. Both backed off automatically (`limit_recovery_complete`, `homed: true`). The second resumed directly (`resuming_after_limit_backoff` at x 75.95, y 79.4 mm). After the first, the game restarted and was playing again within about 12 s. **These are the first physical trip → backoff → resume runs on record** (the Dec 6–7 doc §2.3 says none had been verified).
- The trips are not new: the 12/7 journal (12:00 – 24:00) has 16 `limit_switch` errors, before any of this session's changes. The cause (lost steps on fast X moves, or the switch actuating early) is **not established**. The loop makes more fast crossings toward the X-min side, so it may raise the trip rate.

**Camera loss (Dec 6–7 doc §2.4):** a camera fault also ends `run_trials`. During a scoreboard game, `recover_game_camera()` runs Karstan's `CameraGoalSweep` (at about 74 mm with this model) until the camera is back, then play restarts with fresh stall and search state. Observed 12/8 00:09:55 – 00:10:03: "Camera capture stalled", the camera reconnected, and play resumed (`ready_for_next_trial`).

**Pico or USB reset (unchanged):** handled outside `run_trials` by the reconnect and re-home path. The search starts fresh afterwards.

**Scoreboard goals:** after a goal the puck leaves the table, so the loop keeps cycling (n, 4 sweeps, n, …) until the puck is put back. This is intended ("until we see the puck"). It doesn't affect scoring. Patrick was told that a pause after a scoreboard goal is a small addition, if wanted.

---

## 6. Changes table

"Loaded" is when `model-picker.service` restarted with the change (`ActiveEnterTimestamp`), which is when it started running on the table.

| Date | Author | Area | Summary | Evidence | Ref |
|---|---|---|---|---|---|
| 12/7 night | another agent | Homing / soft wall | y_min trigger and Y min 55.245 → 51.4 mm; Y max 624.55 → 620.705 mm (same physical place) | flashed (inferred, §2); Jetson files equal the commit | this commit |
| 12/7 night | another agent | Goal sweep | Sweep Y 56 → 52 mm | deployed; sweeps at 52 mm run on the table 12/7–12/8 | this commit |
| 12/7, loaded 23:47 | Patrick's session | Goal sweep | Repeat passes while the puck is in the mouth (max 10) | deployed; offline test; trigger never fired on the table | this commit |
| 12/7, loaded 23:47 | Patrick's session | Stall | Lost low puck: n, wait 2 s, 4 sweeps at y = 52 mm, repeat | tested on hardware 23:47 – 23:59 | this commit |
| 12/7, loaded 23:52 | Patrick's session | Stall | n plans from the model floor when the mallet is below it; search also starts when only the mallet is low | tested on hardware from 23:52 | this commit |
| 12/8, loaded 00:06 | Patrick's session | Stall | Retry loop for every lost puck (high: repeat random move); 0.2 s found rule; re-lost watch; rejected/unavailable recoveries feed the loop | tested on hardware 00:06 – 00:13 | this commit |
| 12/8, copied after 00:13 | Patrick's session | Stall | 1 mm slack at bounds in `recovery_waypoints` | deployed; loads on next restart; unit and offline tests | this commit |

---

## 7. Open questions for Patrick

1. **X-min trips:** two on 12/8 and 16 on 12/7, mostly on fast moves toward the X-min side. Has the cause been looked at? Should the n's far-X margin (5 mm inside the model's X min, 12 mm inside the switch) be larger?
2. **Y floor margin:** sweeps run 0.6 mm above the y_min trip point. Is that intended, given that a few tenths of a millimetre of step drift will trip the switch?
3. **Pause after a goal:** should the loop pause briefly after a scoreboard goal, instead of searching until the puck is put back?
4. **Repo vs Jetson `intercept.py`:** the Jetson's copy is its own older merge plus this session's patch. It lacks git's `CAMERA_CLOSE_RETRY_S` wait and still has the first-iteration `DetectionTiming` code (Dec 6–7 doc §2.4). The repo's copy has this session's change on top of git. The lost-puck logic is the same in both.

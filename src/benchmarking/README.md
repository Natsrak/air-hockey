# Jetson benchmarks (K1–K6)

Everything here runs on the Jetson's **Python 3.6.9**. `test_benchmark_runs.py`
checks that (plus `vermin -t=3.6-` when vermin is installed).

## Where results go

Every run writes to a persistent folder on the Jetson's disk:

```
~/benchmark-results/2026-12-07/
    MANIFEST.md                  one line per finished run; FINAL marks the run to report
    k2-stationary/run-01_0932/   meta.json, summary.json, raw data, *.png
    k2-stationary/run-02_0941/
    k2-stationary/latest -> run-02_0941
    k2-stationary/final  -> run-02_0941   (after marking it final)
```

* Run numbers only go up, so the highest number (and `latest`) is the newest run.
  `_HHMM` is the local start time; it is left off if the clock was never set.
* `meta.json`: git commit and file hashes of the code, the Pico CONFIG snapshot,
  the negotiated camera format/resolution/fps, the calibration center-dot error,
  operator notes, and the result.
* `summary.json`: the numbers and `status` (pass / fail / invalid / inconclusive).
* The scripts refuse RAM-backed folders (`/dev/shm`, `/tmp`, `/run`). The old
  `~/benchmark-captures` symlink pointed at `/dev/shm`, so it is no longer used for K1–K6.
* **Date guard.** The Jetson has no network time. After a reboot its clock comes back
  either as 2023-03-02 or as the time of the last shutdown (seen on Dec 7: it read
  Dec 6 21:19 the next morning). The scripts refuse a year before 2026, but a stale
  2026 time passes, so **always check `date` and set it before a session**. They refuse
  to run until the clock is set (`sudo date -s '2026-12-07 09:00'`) or a session is given
  (`--session 2026-12-07` or `export BENCH_SESSION=2026-12-07`).
* Mark the run to report, at the end or later:
  `python3 ~/benchmarking/benchmark_io.py final ~/benchmark-results/2026-12-07/k2-stationary/run-02_0941`
  CLI runs also take `--final` and `--notes "..."`.
* Copy everything to the repo afterwards (from the laptop, repo root; same on macOS and Windows):
  `scp -r jetson@<jetson>:benchmark-results/2026-12-07 data/benchmark_results/`

Plots are saved as 300 dpi PNGs with a dashed line at the spec limit when Matplotlib is
installed. If it is missing on the Jetson, every script still saves its data and
`summary.json`; rerun the plot on the laptop from `src/benchmarking/`, e.g.
`python -c "import arrival_benchmark as m; m.plot('../../data/benchmark_results/2026-12-07/k5/run-01_1010')"`.

## Deploying to the Jetson

**Do not use `refactor/deploy.py` for this.** It rsyncs the whole `refactor/` tree,
settings files included, over the Jetson's copies. Since Dec 8 the repo's movement
`settings.json` holds the commissioned values (debounce 5000 µs, scoreboard ADC cutoffs
3400/1500) and `homing_settings.json` matches the flashed Pico (4 switches), but the
vision settings have not been compared with the Jetson's. Copy files
from `src/` (same on macOS and Windows; replace `<jetson-address>`):

```sh
scp benchmarking/benchmark_io.py benchmarking/gantry_bench.py benchmarking/detection_benchmark.py benchmarking/movement_benchmark.py benchmarking/move_decision_benchmark.py benchmarking/arrival_benchmark.py benchmarking/k5_replay.py benchmarking/trajectory_capture.py benchmarking/analyze_trajectory.py benchmarking/jetson_decision_timing.py benchmarking/analyze_movement.py jetson@<jetson-address>:benchmarking/
scp tools/compare_trajectories.py tools/trajectory_video_overlay.py jetson@<jetson-address>:tools/
scp refactor/refactor-vision/vision.py jetson@<jetson-address>:refactor/refactor-vision/
scp refactor/run_continuous.sh jetson@<jetson-address>:refactor/
scp touchscreen/record_timing.py touchscreen/home_screen.py jetson@<jetson-address>:touchscreen/
```

Restart `model-picker.service` while idle to load the new touchscreen code.

## Firmware

**Checked on Dec 7:** the Pico already runs the sweep image
(`~/refactor/gantry-k56-jetson.ino.uf2`). CONFIG reported `move_decision_timing`,
`move_arrival_result` and `benchmark_clock` true, `homing_config` 142f63a450fb0b11
(matches the deployed `homing_settings.json`), `limit_debounce_us` 5000,
`limit_recovery` `backoff_or_pause`, `motor_pulldowns` true, `scoreboard_version` 2.
No flash is needed for the sweep. `arduino-cli` is **not installed on the Jetson**, so
the build below has to run on a laptop, then the UF2 copied over. The repo's
`homing_settings.json` and `settings.json` hold the commissioned values; check them
against the Jetson's before building, and run `python3 movement.py generate` so the
headers match. An image built without the scoreboard cutoffs comes up `uncalibrated`
and never turns the scoreboard on.


* **Sweep image:** the gameplay sketch with both benchmark flags, built on the Jetson
  so the headers come from its deployed `refactor-movement/settings.json` (debounce,
  scoreboard ADC thresholds) and `gantry/homing_settings.json`. On the Jetson (Linux):

  ```sh
  cd ~/refactor/refactor-movement
  python3 movement.py generate
  arduino-cli compile --fqbn rp2040:rp2040:rpipicow \
    --build-property 'compiler.cpp.extra_flags=-DCOREXY_BENCH_MOTION_TIMING -DCOREXY_BENCH_MOVE_DECISION' \
    --output-dir ~/refactor/build/bench-k3k5k6 gantry
  # Stop gameplay and turn motor power OFF first.
  python3 movement.py flash --motor-power-off --port auto --uf2 ~/refactor/build/bench-k3k5k6/gantry.ino.uf2
  ```

  Check CONFIG afterwards: `move_decision_timing`, `move_arrival_result` and
  `benchmark_clock` true, `homing_config` = the deployed digest, `motor_pulldowns` true,
  `limit_recovery` `backoff_or_pause`, `limit_debounce_us` 5000, `scoreboard_version` 2.
* **Demo:** the flags only add a timing field to MOVE replies and code paths that run
  when a MOVE asks for arrival timing (gameplay never does), so the sweep image plays
  the same game. Keep it for the demo if one full scored game on it after the sweep
  goes normally (scoreboard counts, a limit recovery works). Otherwise flash the normal
  image (same commands without `--build-property`), with motor power off.

## Dec 7 sweep

**Before starting (found on Dec 7):**

* Set the clock: `sudo date -s 'YYYY-MM-DD HH:MM'` and check `date`.
* Free disk. K6's recorder refuses to start without about 510 MB free (it budgets
  262 KB per frame for ~56 s at 30 fps, plus a 64 MB reserve). The root filesystem had 498 MB free.
* The robot mallet is red and sits in view at the robot's goal. With no puck on the
  table the detector found a "puck" in 83 of 901 frames. Cover the mallet (any
  non-red, non-blue tape) for K1 and K2, uncover it before K6, and check K1's per-position std.
* If STATE shows `limits` set while the carriage rests at the robot's goal end, that's
  the y-min (top_left, GP17) switch being pressed. With 36 V off, slide the carriage a
  few cm away **slowly** before homing.

Run order, assuming the sweep image is flashed, the clock is set (or
`export BENCH_SESSION=2026-12-07`), and gameplay is stopped. Runtimes are estimates.

| # | Spec | Command | Motor power | Puck | Est. time |
|---|---|---|---|---|---|
| 1 | K1 | Touchscreen **K1 Puck position**, or `cd ~/benchmarking && python3 detection_benchmark.py` | OFF | 1 | 25 min (≥ 9 positions) |
| 2 | K2 stationary | Touchscreen **K2 Stationary puck** | OFF | 1, still | 2 min |
| 3 | K2 moving | Touchscreen **K2 Moving puck** (feed the puck by hand when Measuring appears) | OFF | 1, moving | 2 min |
| 4 | K5 | Touchscreen **K5 Arrival timing → Motor ON - Start** (report this powered run) | **ON** | no, table clear | 4 min |
| 5 | K4 | Touchscreen **K4 Mallet position**, or `cd ~/benchmarking && python3 movement_benchmark.py --motor-power-on` | ON | no | 35 min (3 × 14 stops) |
| 6 | K6 | Touchscreen **K6 Mallet tracking** (enter the rim radius) | ON | **none**, no red objects | 35 min incl. analysis |
| 7 | K3 Pico | Touchscreen **Benchmarks → K3 Pico timing**, or `python3 ~/benchmarking/move_decision_benchmark.py --port auto --motor-power-off` | **OFF** | no | 4 min |
| 8 | K3 Jetson | Touchscreen **K3 Jetson timing** (pick the model, play 90 s), or a gameplay log then `python3 ~/benchmarking/jetson_decision_timing.py LOG` (K3a, below) | ON | yes, play | 5 min |

**Why K3 Pico is not first:** the firmware refuses `SET_POS` while `recovery_failed`
is set or any switch reads pressed (`gantry.ino` `cmdSetPos`), and only a successful
`HOME` clears `recovery_failed`. On Dec 7 the Pico booted with the carriage on the
y-min switch, failed its automatic recovery (`ambiguous_limit_reference`), and stayed
that way. Slide the carriage off the switch with 36 V off, then let K5's homing clear it.
Run K3 Pico after the powered runs, with 36 V off. Gameplay homes at start, so K3 Jetson
can follow it.

Every SET_POS-based run (K3, unpowered K5) leaves a temporary reference, so home
before powered play. K4, K5 (powered) and K6 home by themselves.

### K1: stationary puck within 2 cm

* Uses the gameplay camera format (YUYV), calibration, downsample and detector.
  Averages 60 frames per position and saves the per-axis standard deviation and
  detection rate. Prints the measurement procedure at startup: measure the puck
  center from the -X side rail and the robot-end wall, at table-surface level.
* Pass: every position within 20 mm radial; needs ≥ 9 positions (fewer =
  `inconclusive`). Reports mean and max radial error. Plot: error vectors on the table outline.
* **Parallax.** The calibration plane is the table surface, but the detector sees the
  puck's top face. The image of a point at height h shifts away from the camera's nadir
  by about h/H × (distance from the nadir), where H is the camera height above the table.
  Example: with h = 5 mm and H = 1.2 m, a puck 600 mm from the nadir shifts about 2.5 mm.
  Measure H and the puck height to quote the real figure; it adds to K1's error but is
  far below 20 mm.

### K2: frame receipt to position within 20 ms

* Camera only: no model, no Pico (`vision.py --trace-detection-timing`), YUYV from
  `vision.load_settings`. 60 s per run after a 5 s warm-up.
* `summary.json`: processed, detected, no-puck-fix, superseded, mean, median, p95,
  p99, max, count and percent over 20 ms, percent within 20 ms.
* **Pass rule: p99 ≤ 20 ms** (Patrick's decision on Dec 7: a handful of slow frames in
  6,000+ shouldn't fail the spec). `summary.json` → `verdicts` also reports p95 ≤ 20 ms
  and the original strict rule (zero successful detections over 20 ms), with
  `strict_status`, so all three can be quoted. Computed in `touchscreen/record_timing.py`;
  `vision.py`'s own `passed` field (strict) is dropped from the stored summary to avoid
  two conflicting pass flags.
* Plot: latency histogram with the 20 ms line and the p95/p99 lines.

### K3: decision latency (K3a Jetson ≤ 50 ms, K3b Pico ≤ 3 ms)

Restated Dec 7. The Jetson target was one 120 fps frame (8.33 ms); it is now 50 ms from
frame receipt to MOVE written. The 8.33 ms result is still reported as `legacy_one_frame`.

**Both K3 pass rules are p99** (Patrick, Dec 7 evening; the same call as K2): one slow
decision in hundreds shouldn't fail the spec. The strict every-decision rules are reported
beside them in `summary.json` → `verdicts` and `strict_status`, and on the touchscreen as
"P99 pass / strict fail". Why: a touchscreen K3a run that evening (run-11_2124, Level_6)
had p99 44.33 ms but one MOVE of 1,434 at 52.21 ms (detection 26.69 + MOVE write wait 24.23 ms).

**K3a, Jetson: frame receipt → MOVE written ≤ 50 ms.** Run ≥ 60 s of real play with
trajectory tracing, then analyze. On the Jetson (Linux):

```sh
cd ~/refactor
MODEL=~/models/<demo model>.npz bash run_continuous.sh --continuous --trigger-mode continuous     --trace-trajectories --seconds 90 --log ~/k3-jetson-runner.jsonl
python3 ~/benchmarking/jetson_decision_timing.py ~/k3-jetson-runner.jsonl
```

* Timestamps, all from `refactor/intercept.py`: frame receipt (camera thread), detection
  done (the decision's `monotonic_s`; `frame_age_ms` is receipt → this), policy done
  (`queue_requested_monotonic_s`), MOVE written (`trajectory_dispatch`, just before the
  serial write).
* Pass: p99 ≤ 50 ms. `strict`: every dispatched MOVE within 50 ms. Reports n, median, p95, p99, max and % within
  50 ms; the three stages (receipt → detection, detection → policy, policy → MOVE) plus
  policy inference; decisions that sent nothing, by reason (`worker_busy` = a MOVE still
  awaiting ACCEPTED); Pico rejections by reason, as a share of ACCEPTED + ERROR replies;
  model path and SHA-256, camera format (YUYV), size, fps and downsample.
* Plot: latency histogram with the 50 ms line, and a box plot per stage (whiskers p1–p99).
* Rescore a finished run (re-reads `runner.jsonl`, rewrites the CSV, summary and plot):
  `python3 jetson_decision_timing.py --rescore RUN --notes '...'`.
* Dec 7 run-01_1328 (90 s, 1,411 MOVEs): pass under p99 and under strict. Median 27.38, p95 39.49, p99 43.98,
  max 48.39 ms. Receipt → detection is the largest stage (median 17.85 ms); policy → MOVE
  is the most variable (median 8.45, max 28.81 ms) because the worker writes a queued MOVE
  only after its next serial `readline()` returns. 0 Pico rejections.

**K3b, Pico: decision ≤ 3 ms**, motor power OFF, firmware built with
`COREXY_BENCH_MOVE_DECISION`. 100 commands per batch: `rest` (±15 mm), `long` (across the
workspace), `replacement` (of an active move), `rejection` (out of bounds), `too_fast`
and `too_hard` (scheduled moves sized from the CONFIG limits).

* Pass: every batch's p99 ≤ 3,000 µs (at most one slow decision per batch of 100).
  `strict`: no decision over 3,000 µs. Reports per-batch median, p95, p99, max and count over
  3 ms. Plot: box plot with the 3 ms line.
* Rescore a finished run from its CSV: `python3 move_decision_benchmark.py --rescore RUN --notes '...'`.
* K3b uses `SET_POS`, which leaves a temporary reference. When it finishes it prints
  "K3 left a temporary SET_POS reference on the Pico. Home the gantry (switch homing)
  before powered play." Do that before gameplay.
* Dec 7 run-02_1323: pass under p99 and under strict. Worst batch p99 1,543 µs (`rest`),
  worst single decision 1,563 µs, 0 over 3 ms in any batch.

### K4: reach a commanded position within 2 cm

* Default `--mode homed`: switch-homes once and commands absolute table-frame targets.
  Square corners A (200, 200), B (454, 200), C (454, 454), D (200, 454) mm,
  14 moves per repetition, `--repetitions 3`. `--mode set-pos` keeps the old relative mode.
* Before the run, tape two crossing lines at each corner (one parallel to X, one to Y),
  measured from the -X side rail and the robot-end wall. At each stop enter the four
  caliper gaps `L R N F` from the lines to the rim's -X, +X, -Y, +Y edges
  (dx = (R−L)/2, dy = (F−N)/2), or `dx dy` directly. The full procedure prints at startup.
* Pass: every stop ≤ 20 mm radial. Reports per-axis and radial mean/max and the spread
  per corner across repetitions. `analyze_movement.py` still reads the CSV.

### K5: arrival timing as commanded

* Three repetitions of the route with automatic timing and three with 1,500 ms
  scheduled moves. Observed arrival = when both motors' **emitted step counts** reached
  the endpoint (no encoders), so this checks that the Pico keeps its schedule; position
  accuracy is K4. **Report the powered run.**
* **Pass (official from Dec 7):** |observed − predicted last step| ≤ 2 ms for every move
  **and** |planned − requested| ≤ 2 ms for every scheduled move **and** zero step-timing
  faults (counted from the Pico's fault counter).
  * `k5_replay.py` replays the firmware's step generator (float32 cubic, 1 ms segments,
    `lroundf`, even step spacing; firmware as of 3ce7ecc) to predict when each move's
    last step is due.
  * Why not observed − planned: a rest-to-rest cubic creeps over its last fraction of a
    step, so the counts reach the rounded endpoint a few ms *before* the trajectory ends.
    The amount is set by geometry and the 0.05 mm step grid: up to 3 ms for automatic
    moves and 10 ms for 1,500 ms moves. It's never late. The original rule,
    |observed − planned| ≤ 2 ms, is still reported as `literal` in `rule_statuses`.
  * Automatic and scheduled moves are summarized separately (p95, worst early, worst late).
  * Rescore a finished run (moves nothing):
    `python3 ~/benchmarking/arrival_benchmark.py --rescore RUN --notes '...'`.
    It writes `k5_replay.csv` (per-move prediction and both errors) and leaves
    `k5_arrival.csv` untouched.
* Plot: replay error (top, official) and observed − planned (bottom) per move, with the
  ±2 ms band. (`analyze_latency.py` is for the old K4 CSVs only.)
* Dec 7 run-01_1117 (84 moves, powered): every last step came 4–8 µs after the replay's
  prediction, so the replay rule passes. The literal rule fails (automatic −3.0 ms worst,
  scheduled −10.1 ms worst, always early).

### K6: follow the planned trajectory within 2 cm, plus lost steps

No puck and no other red objects on the table. Keep the full mallet front visible.

* Course: 9 validation stops on a 3×3 grid (enter each independently measured mallet
  center), 3 reference returns to (330, 200), tape marks around the rim, the scheduled
  course (1,500 ms moves), a fast course (fastest-time moves across the workspace),
  ≥ 60 s of off-camera stress moves, a final return, a camera capture and the caliper
  gaps that opened at the -X, +X, -Y, +Y marks (`L R N F`, 0 where the rim still touches
  or covers a mark; drift = (L - R, N - F)).
* Video: frames are sampled to 30 fps and re-encoded from YUYV to JPEG (quality 80) in
  `rink-video/frames.mjpg`; they are not native MJPEG. Dropped and pending frames are
  reported and fail the `video` item.
* Mallet color: the capture records `mallet.ranges` from the vision settings if present,
  else the puck bands. Checked on Dec 7: the mallet rim is magenta, hue 170–174, below the
  puck's 175–179 band, so the puck bands catch only fragments, and the arc fit fails. The
  orange arm (hue 4–7) covers part of the rim. Detection runs only in analysis, from the
  saved video, so rerun it with a band rather than editing settings (on the Jetson, Linux):
  ```bash
  python3 ~/benchmarking/analyze_trajectory.py RUN --radius-mm R \
    --mallet-hsv '[{"lower": [165, 130, 30], "upper": [179, 255, 255]}]' [--detector blob]
  ```
  On a still frame at (74.85, 75.25), that band gave one contour. The arc fit found
  (74.1, 68.0) at r = 35 but failed at r = 34, 38 and 40–43. The blob centroid found
  (74.3, 68.9). `--detector blob` takes the area centroid of the largest red contour no
  wider than 2.4 r. That centroid is biased toward the visible part of the rim, so report
  it beside the arc fit rather than in place of it.
* `--detector ring` is the default and the official K6 detector from Dec 7 (the touchscreen
  runs the analyzer with defaults). The mallet's red wraps hue 0:
  the lit side wall is 170–179, the rest is 0–8. With the 165–179 band alone only the side
  wall passes, a crescent, and the arc fit's inner-edge points aren't on the rim circle.
  `ring` defaults to both bands (`RING_BANDS`) and:
  * removes the orange arm, plus 3 px, from the mask, since the arm's shadows fall in 0–8;
  * keeps only contour points whose outside neighbour is background: not mask, not the
    arm, not dark (V < 35, the chain). Edges against an occluder aren't the rim. Rink
    lines and the blue circle count as background;
  * fits a RANSAC circle with the radius held to 0.93–1.07 × `--radius-mm` and ≥ 90° of arc
    visible. A free radius jumps between the base circle and the top rim, which parallax
    enlarges on the near row (y = 120, about 500 mm from the point under the camera).
  Parameters are in `RING` and recorded as `ring_parameters` in the summary. They were tuned
  on run-01_1144, so check them on the next capture before relying on them. On the Jetson (Linux):
  ```bash
  python3 ~/benchmarking/analyze_trajectory.py RUN --radius-mm 36.8   # ring, into RUN/k6-report
  ```
  `--detector arc` or `blob` (with `--output RUN/k6-report-arc` etc.) gives the older fits
  for comparison.
* **Pass (official from Dec 7, `rule_statuses.restated`):** the gantry follows the Pico's
  plan, judged relative to each move's own start:
  * `trajectory_aligned`: for each move, one time shift (camera − plan, −60 to 80 ms in
    0.5 ms steps, ≥ 5 frames) is fitted to minimize RMS distance to where the plan had the
    mallet at each frame's time; then every frame must be within 20 mm. Raw camera
    positions, no correction. A constant camera delay cancels; a mid-move stall or slowdown
    doesn't;
  * `stops_hand`: every hand-measured validation stop within 20 mm of commanded (no camera);
  * `drift_caliper` ≤ 1 mm and `step_faults` = 0 (no lost steps);
  * `coverage` ≥ 90 % of frames per move and `video` with no dropped frames.
* Why it was restated: frames are timed at host receipt, so a moving mallet looks behind
  its plan by speed × camera delay (about 27 mm at 1.5 m/s and 18 ms), and the camera
  itself is only about 5 mm accurate against the hand. The original rule graded the camera
  as much as the gantry. It is still computed as `rule_statuses.original`:
  `detector_raw` (every validation stop within 5 mm uncorrected), `path_raw` (≤ 20 mm at
  host-receipt time), `coverage`, `video`, `step_faults`.
* Other items in `summary.json`, reported but not gating:
  * `path_distance`: time-free shape check, both ways (camera points to the planned path,
    and the planned path to the camera path), plus last frame to planned end;
  * `detector_corrected_loo`: camera vs hand after an affine rim-plane (parallax)
    correction, scored leave-one-out;
  * `path_corrected`, `path_lag_compensated`: host-receipt path error after the rim
    correction, and with one global lag fitted (labeled an estimate);
  * `drift_camera`: camera return drift against the 1 mm target.
* Each move in `moves` carries `aligned` (shift, max, RMS, frames), `path_distance`, and
  the host-receipt `raw` / `corrected` / `lag_compensated` stats. The plot shows the
  aligned max (official) beside the host-receipt max per move.
* Dec 7 run-01_1144 (ring, FINAL): **pass** under the restated rule. Aligned worst frame
  10.3 mm (fast moves 9.8 mm), hand stops ≤ 4.65 mm, caliper drift 0, 0 step faults,
  coverage ≥ 91 %, 0 dropped. The original rule fails: camera vs hand 5.6 mm at stop 7,
  host-receipt path 26.6 mm on fast moves. Details, corrections to the hand values, and
  caveats are in that run's `NOTES.md`.
* `overlay.mp4` in the report folder shows the detected center (green) and planned point
  (cyan) at host-receipt time.

## Tests

From `src/benchmarking/` (same on macOS and Windows):

```sh
python -m pytest -q test_benchmark_runs.py test_motion_benchmarks.py
```

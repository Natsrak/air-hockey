# Prompt for the report agent: K1–K6 benchmark results (Dec 3 and Dec 7)

Benchmarking for the air hockey robot is complete. Your briefing (`docs/report-briefing.md`)
stops at Dec 5 and has no benchmark results. This prompt covers the final K1–K6 results,
what happened during the Dec 7 sweep, every correction made to the data, and every pass
rule that was restated. Read the files listed below before writing. Take every number from
those files, not from this prompt, and don't add numbers that aren't in them.

All paths are relative to the repo root. Everything is on `main`.

## 1. What to read, in order

1. `benchmarking/README.md`: the method and pass rule for each test (sections "K1" to
   "K6"), plus "Dec 7 sweep" (run order and the problems found before starting) and
   "Firmware" (the benchmark image the Pico ran).
2. `benchmarking/results/2026-12-07/MANIFEST.md`: one line per finished run. The newest
   line for a run wins. **Report only the runs marked FINAL.**
3. `benchmarking/results/2026-12-03/MANIFEST.md` and `benchmarking/results/2026-12-03/k4/run-01/NOTES.md`
   for K4.
4. For each FINAL run: `summary.json` (numbers, `status`, and where there are two rules
   `rule_statuses` or `verdicts`), `meta.json` (operator notes, code hashes, Pico CONFIG,
   camera format) and the PNG figures.
5. `benchmarking/results/2026-12-07/k3-jetson/run-01_1328/NOTES.md`: K3a stage breakdown.
6. `benchmarking/results/2026-12-07/k6/run-01_1144/NOTES.md` and `cleanup.json`: K6 in
   full, including the ground-truth corrections, the restated rule, per-move results, the
   detector comparison and the caveats. **Read this one carefully.**

## 2. The final runs and their figures

| Test | Spec | Final run folder (under `benchmarking/results/`) | Figure |
|---|---|---|---|
| K1 | Stationary puck position within 2 cm | `2026-12-07/k1/run-03_1046` | `k1_detection_error.png` (raw, before cleanup: `raw_k1_detection_error_before_cleanup.png`) |
| K2 | Frame receipt to puck position within 20 ms | `2026-12-07/k2-stationary/run-02_1102`, `2026-12-07/k2-moving/run-01_1108` | `k2_latency_histogram.png` in each |
| K3a | Jetson: frame receipt to MOVE written, p99 within 50 ms (restated) | `2026-12-07/k3-jetson/run-01_1328` | `k3_jetson_latency_histogram.png` |
| K3b | Pico: MOVE decision, p99 of each batch within 3 ms (restated) | `2026-12-07/k3/run-02_1323` | `k3_decision_time.png` |
| K4 | Reach a commanded position within 2 cm | `2026-12-03/k4/run-01` | `movement_square_offsets.png` |
| K5 | Arrive on schedule within 2 ms | `2026-12-07/k5/run-01_1117` | `k5_arrival_error.png` |
| K6 | Follow the planned trajectory within 2 cm, plus lost steps | `2026-12-07/k6/run-01_1144` | `k6-report-ring/k6_path_error.png` |

All seven are **pass** under the rules now in force. Five tests (K2, K3a, K3b, K5, K6) had
their rule restated on Dec 7 by Patrick. For each of those, the original rule's verdict is still
computed and stored next to the official one. **The report must give both** and say why
the rule changed (section 4). A restated rule was never presented as the original.

Runs that are not final, so don't report them as results (you may mention them as
restarts):
- K1 run-01_1030 and run-02_1032: started and abandoned (0 and 1 positions).
- K2 stationary run-01_1102: interrupted (`exit_code` 130), `invalid`.
- K3 run-01_1322: stopped after the first batch (`rest` only), `invalid`.
- No K4 run was recorded on Dec 7. The reported K4 is the Dec 3 run, marked final by
  Patrick on Dec 7.

## 3. Test by test: method, result, corrections

### K1: stationary puck within 2 cm (camera only, motor power off)

- Method: puck placed at hand-measured positions (measured from the −X side rail and the
  robot-end wall with a rule, at table level). 60 frames averaged per position. The
  gameplay camera format (YUYV), calibration, downsample and detector are used.
- Pass rule: every position within 20 mm radial, at least 9 positions.
- Result: **pass**. 10 positions, mean radial 3.54 mm, max 7.63 mm, max frame-to-frame std
  0.42 mm, min detection rate 98%.
- Correction: position 5 was excluded. The operator typed the measured x as 13.557
  instead of 344.359; the camera mean at position 5 matches position 6, where the corrected
  measurement was re-entered. The raw CSV and the raw plot are kept beside the cleaned ones
  (`summary.json` → `excluded_positions`).
- Caveats: hand measurement error of a few mm is included in the errors. Parallax: the
  camera sees the puck's top face, not the table plane (README K1 section). Before K1 and
  K2 the red robot mallet had to be covered, because the detector found a "puck" in it in
  83 of 901 frames with no puck on the table.

### K2: frame receipt to puck position within 20 ms (camera only)

- Method: `vision.py --trace-detection-timing`, YUYV, 60 s after a 5 s warm-up. One run
  with a stationary puck, one with the puck fed by hand.
- **Rule restated (Dec 7): p99 ≤ 20 ms.** Original rule: zero successful detections over
  20 ms ("strict"). A p95 ≤ 20 ms verdict is also stored. All three are in
  `summary.json` → `verdicts`. Reason (Patrick): a handful of slow frames in 6,000+ shouldn't
  fail the spec.
- Results:
  - Stationary: 6,399 of 6,399 detected; median 12.44, p95 16.63, p99 17.92, max 22.56 ms;
    4 frames over 20 ms (0.063%). p99 pass, p95 pass, strict **fail**.
  - Moving: 6,104 of 6,431 detected (327 without a puck fix); median 12.47, p95 17.40,
    p99 18.22, max 23.72 ms; 4 over 20 ms (0.066%). p99 pass, p95 pass, strict **fail**.
  - "Superseded" frames (650 and 639) are frames replaced by a newer frame before
    processing; they aren't latency samples.

### K3: decision latency

**K3 pass rules are p99 (Patrick, Dec 7 evening, the same call as K2).** One slow decision in
hundreds shouldn't fail the spec. Each run's strict every-decision verdict is kept beside it
(`summary.json` → `verdicts`, `strict_status`). Both final runs pass under both rules, so the
change doesn't alter either verdict. Why it was made: a later touchscreen K3a run that evening
(`~/benchmark-results/2026-12-07/k3-jetson/run-11_2124` on the Jetson, model Level_6, not the
reported run) had p99 44.33 ms but one MOVE of 1,434 at 52.21 ms (detection 26.69 ms plus
MOVE write wait 24.23 ms).

**K3a, Jetson: frame receipt to MOVE written, p99 ≤ 50 ms (restated).**
- Original target: one 120 fps frame, 8.33 ms. The run failed that (0% within) and that
  result is kept in `summary.json` as `legacy_one_frame`. Restated by Patrick on Dec 7 to
  50 ms from frame receipt to MOVE written for every MOVE, then that evening to p99 ≤ 50 ms
  with the every-MOVE rule kept as `strict`. The run was rescored each time; `runner.jsonl`
  is unchanged.
- 90 s of continuous play, 1,411 MOVEs, model `xy_i05_seed202.npz`. Median 27.38, p95
  39.49, p99 43.98, max 48.39 ms; 100% within 50 ms; 0 Pico rejections. **Pass** (p99), and
  pass under strict.
- Stage breakdown (NOTES): receipt → detection is the largest stage (median 17.85 ms).
  Policy → MOVE written is the most variable (median 8.45, max 28.81 ms), because the
  movement worker only writes a queued MOVE after its next serial `readline()` returns.
  The max is only 1.6 ms under the limit, and most of that margin is this serial wait. A fix
  (wake the worker when a target is queued) was identified but **not** made, since it would
  change gameplay code. Report it as future work.
- 1,869 decisions sent nothing (1,862 `worker_busy`, etc.). These are not failures.

**K3b, Pico: MOVE decision, every batch's p99 ≤ 3 ms (restated).** Original rule: no decision
over 3 ms in any batch, now reported as `strict`.
- Motor power off; firmware built with `COREXY_BENCH_MOVE_DECISION`. Six batches of 100:
  rest, long, replacement, rejection (out of bounds), too fast, too hard.
- Worst batch p99 1,543 µs (rest); worst single decision 1,563 µs; 0 over 3 ms in any batch.
  **Pass** (p99), and pass under strict. Per-batch medians, p95s, p99s and maxima are in
  `summary.json` (rescored from `move_decision.csv`; no measurement changed).
- Run-01 was stopped after the first batch and is invalid. K3b leaves a temporary
  `SET_POS` reference, so the gantry was re-homed before powered play.

### K4: reach a commanded position within 2 cm (Dec 3)

- Run on Thursday Dec 3 with an older `movement_benchmark.py`: `SET_POS` origin at corner
  A, not switch-homed; square side 254 mm, route ABCDADCBACABDBA, 1 repetition (14 stops);
  offsets entered by hand against tape marks. The file was found on the Jetson on Dec 7
  under a 2023 timestamp (the Jetson's reset clock) and renamed.
- 14 stops, radial mean 3.09, median 2.57, max 5.61 mm. **Pass.**
- Y always positive (mean +3.06 mm) and about 3.2 mm larger on the far row. Either Y
  travels about 1.3% long, or the far tape line is off; the data can't tell which. No clear
  lost-step drift. The DONE-reply timing columns are host-side and are not a motion-timing
  result (K5 covers that). See the K4 NOTES.

### K5: arrival timing as commanded

- Method: route run 3 times with automatic timing and 3 times with 1,500 ms scheduled
  moves, motor power on (84 moves). "Observed arrival" = when both motors' emitted step
  counts reach the endpoint (there are no encoders), so K5 checks that the Pico keeps its
  own schedule. Position accuracy is K4 and K6.
- **Rule restated (Dec 7): |observed − predicted last step| ≤ 2 ms**, where the prediction
  comes from `k5_replay.py`, a replay of the firmware's step generator (float32 cubic,
  1 ms segments, `lroundf`, even step spacing). Also required: |planned − requested| ≤ 2 ms
  for every scheduled move, and zero step-timing faults.
- Original ("literal") rule: |observed − planned| ≤ 2 ms. Why it was replaced: a
  rest-to-rest cubic creeps over its last fraction of a 0.05 mm step, so the step count
  reaches the rounded endpoint a few ms before the trajectory formally ends. That is set by
  geometry and the step grid (up to 3 ms automatic, 10 ms scheduled), and it's always
  early, never late.
- Results: replay rule: every last step 0–8 µs after its prediction, 0 over 2 ms.
  **Pass.** Plan − request max 0. Step faults 0. Literal rule **fail**: automatic p95
  2.98 ms (worst −2.98 ms), scheduled p95 9.91 ms (worst −10.12 ms), always early.

### K6: follow the planned trajectory within 2 cm, plus lost steps

Course: 9 validation stops on a 3×3 grid (mallet center measured by hand at each), 3
returns to a reference point, a scheduled course (14 moves of 1,500 ms), a fast course (10
fastest-time moves), at least 60 s of stress moves, a final return, and caliper gaps at
four tape marks to measure return drift. Video at 30 fps from the overhead camera; each
move's exact planned trajectory is traced from the Pico.

**Corrections to the hand ground truth (all recorded in `cleanup.json`; the raw capture is
kept as `raw_capture_before_cleanup.jsonl`):**
1. Rim radius: converting edge measurements to the mallet center, the operator used
   1.085 mm instead of the 36.8 mm rim radius (and added it instead of subtracting on stop
   3's X). Every center moved by 35.715 mm per axis.
2. Stops 1 and 4 were mis-entered during the run and were remeasured after it, at the same
   commanded positions with the gantry still switch-homed. Stop 3 was remeasured as a check
   (within 0.1 / 1.3 mm) and kept.
3. Wall offsets: the small offsets from the walls were left out of every hand measurement.
   All hand X values were under by 12.4 mm and all Y by 5.8 mm (Patrick, Dec 7); added to all
   9 stops. This removed an apparent ~12 mm X disagreement between camera and hand.
4. Stop 7, where the camera disagreed most (5.1 mm in X), was remeasured after re-homing:
   (107.6, 579.4) against (107.3, 580.7). It keeps its original value. The disagreement is
   on the camera side.

**Analysis corrections:**
- The touchscreen run entered 73.5 mm (the diameter) as the rim radius and the analysis
  crashed with no detections. Fixed in the analyzer; rerun with r = 36.8 mm.
- Mallet color: the puck's HSV bands caught only fragments of the magenta mallet rim.
  Analysis is rerun from the saved video with a mallet band.
- **Detector.** The original arc fit failed on the crescent the robot arm leaves visible
  (38% coverage). A new "ring" detector fits a circle only to the rim's outer edge,
  ignoring edges against the arm and chain. Made the official K6 detector on Dec 7
  (Patrick). Arc and blob reports are kept for comparison (NOTES, "Detector comparison").
  The ring parameters were tuned on this run; that is a caveat.

**Rule restated (Dec 7, Patrick).** K6 asks whether the gantry follows the trajectory the
Pico planned. The original rule graded the camera as much as the gantry:
- It compared each frame with the plan at the frame's host-receipt time. Frames are
  timestamped when they arrive at the Jetson, not when they're exposed, so a fast-moving
  mallet appears behind its plan by speed × camera delay (about 27 mm at 1.5 m/s and
  18 ms).
- It required the camera to agree with the hand stops within 5 mm. The camera's own error
  is up to 5.6 mm.

Patrick's restatement: "check that the paddle reaches where it should be when it should be
there, relative to the starting point of the motion, and overlaying that onto the Pico's
intended motion."

Official (restated) rule, `rule_statuses.restated`:
1. **Trajectory, aligned per move**: for each move, one time shift (camera time − plan
   time, searched −60 to 80 ms in 0.5 ms steps) is fitted to minimize RMS error. Then every
   frame must be within 20 mm of where the plan had the mallet. Raw camera positions, with
   no calibration correction and no lag estimate. A constant camera delay cancels; a
   mid-move stall doesn't (a unit test with a 200 ms pause fails it).
2. **Hand-measured stops** within 20 mm of commanded (no camera involved).
3. **No lost steps**: caliper return drift ≤ 1 mm and zero Pico step-timing faults.
4. **Data quality**: coverage ≥ 90% of frames per move and no dropped video frames.

The 20 mm tolerance is unchanged. What changed is the time reference (each move's own start
instead of host receipt), and the camera is no longer graded against the hand at 5 mm.

Results (ring detector):
- Aligned trajectory: worst frame **10.3 mm** (scheduled move CD); fast moves 9.8 mm; 0 of
  24 moves have any frame over 20 mm. Worst-move RMS 7.1 mm. **Pass.**
- Hand stops vs commanded: 9 of 9, max 4.65 mm. **Pass.**
- Caliper drift 0 at all 4 marks (below what calipers resolve); step faults 0. **Pass.**
- Coverage min 91%; 1,313 frames, 0 dropped. **Pass.**
- **Overall: pass under the restated rule. Fail under the original rule**: camera vs hand
  5.6 mm at stop 7 (limit 5 mm, over by 0.6 mm); host-receipt path error 26.6 mm on the
  fast moves (scheduled moves 12.8 mm).
- Supporting, not gating:
  - time-free two-way path distance: camera → plan 9.9 mm, plan → camera 10.4 mm;
  - camera vs hand: raw 5.6 mm, 3.4 mm after a leave-one-out rim-plane (parallax)
    correction. State this as the camera's measurement uncertainty;
  - one global camera lag fitted to the host-receipt data: 18.5 ms, all moves ≤ 8.0 mm.
    This is an estimate, not a measurement;
  - camera return drift 1.15 mm against a 1.24 mm allowance, inconclusive.

Interpretation and caveats to state:
- The ~10 mm residual includes the camera's own error (a static offset of about −0.5,
  −2.7 mm and up to 5.6 mm at one stop), so the gantry's tracking error is at most 10.3 mm.
- The fitted per-move shifts (fast 9 to 23 ms; scheduled −5 to 49 ms) are fit
  parameters, not latency measurements. On slow moves a few ms of shift trades against the
  camera's static offset along the direction of travel.
- The check is relative to each move's start, so it says nothing about absolute
  command-to-motion latency. K5 covers the Pico's step timing.
- The criterion was restated after seeing this run's data, the ring detector was tuned on
  this run, and the hand stops carry human measurement error. Both verdicts are kept.
- Videos (235 MB) are not in git. They are in `../benchmark-videos/2026-12-07/k6/run-01_1144/`
  next to the repo, and on the Jetson.

## 4. Summary table for the report

| Test | Official rule | Result | Original rule (if restated) |
|---|---|---|---|
| K1 | every position ≤ 20 mm | pass: max 7.63 mm, mean 3.54 mm (10 positions) | — |
| K2 stationary | p99 ≤ 20 ms | pass: p99 17.92 ms | strict (none over 20 ms): fail, 4 of 6,399 |
| K2 moving | p99 ≤ 20 ms | pass: p99 18.22 ms | strict: fail, 4 of 6,104 |
| K3a | receipt → MOVE p99 ≤ 50 ms | pass: p99 43.98 ms | every MOVE ≤ 50 ms: pass, max 48.39 ms; one frame (8.33 ms): fail, 0% within |
| K3b | every batch's p99 ≤ 3 ms | pass: worst batch p99 1,543 µs | no decision over 3 ms: pass, worst 1,563 µs |
| K4 (Dec 3) | every stop ≤ 20 mm | pass: max 5.61 mm (14 stops) | — |
| K5 | \|observed − replay\| ≤ 2 ms | pass: ≤ 8 µs | \|observed − planned\| ≤ 2 ms: fail, up to −10.1 ms (always early) |
| K6 | aligned trajectory ≤ 20 mm + stops + no lost steps + data quality | pass: 10.3 mm | 5 mm raw detector + host-receipt path: fail (5.6 mm, 26.6 mm) |

## 5. Other things that happened during the Dec 7 sweep (methods / lessons learned)

- **Jetson clock**: no network time. After a reboot the clock read the last shutdown time
  (Dec 6 21:19 the next morning). It had to be set by hand before each session; the scripts
  now refuse to run until it is set (README "Where results go", date guard).
- **Disk**: K6's recorder needs about 510 MB free; the root filesystem had 498 MB.
- **Limit switch at boot**: the Pico booted with the carriage on the y-min switch, failed
  its automatic recovery (`ambiguous_limit_reference`), and refused `SET_POS` until a
  successful `HOME`. That's why K3b ran after the powered runs (README "Why K3 Pico is not
  first").
- **Firmware**: the sweep image has the benchmark build flags
  (`COREXY_BENCH_MOTION_TIMING`, `COREXY_BENCH_MOVE_DECISION`); CONFIG was checked before
  the sweep (README "Firmware"). The flags only add timing fields and code paths gameplay
  never uses.
- **Results layout**: every run writes `meta.json` (code hashes, Pico CONFIG, camera
  format), `summary.json` and a MANIFEST line; FINAL marks the reported run.
- **Raw data is always kept** beside any cleaned version (K1 `raw_detection_before_cleanup.csv`,
  K6 `raw_capture_before_cleanup.jsonl`), and every rescore is a new MANIFEST line.

## 6. Rules for writing this up

- Use only numbers from the files above. Don't round in a way that changes a verdict (for
  example, K3a's 48.39 ms against 50 ms).
- For K2, K3a, K3b, K5 and K6, present the official verdict, then the original rule's verdict,
  then one or two sentences on why the rule changed. Say that Patrick made each change on
  Dec 7.
- Label estimates as estimates (the K6 global lag fit, the per-move shifts).
- Say that human measurement error is included in K1, K4 and the K6 stops.
- Credit: K1 and K2 measure the vision pipeline (Jack's) and K3a measures the gameplay
  runtime (teammates' code). Check authorship of anything else against your briefing's
  ownership notes and `git log` before crediting it.

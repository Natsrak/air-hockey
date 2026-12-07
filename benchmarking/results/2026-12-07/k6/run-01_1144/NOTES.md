# K6 run-01_1144 (Dec 7), cleaned, FINAL: pass under the restated rule

## What was changed (raw kept)

* `raw_capture_before_cleanup.jsonl` is the capture as recorded. `capture.jsonl` has the
  validation ground truth recomputed, and `cleanup.json` lists every stop (with the value
  before the wall offset).
* Rim radius: when converting edge measurements to the mallet center, the operator
  subtracted 1.085 mm on both axes (added it on stop 3's X) instead of 36.8 mm. Every
  center moves by 35.715 mm on each axis.
* Wall offsets: the small offsets from the walls were left out of every measurement, so
  every hand X was under by 12.4 mm and every Y by 5.8 mm (Patrick, Dec 7). Added to all
  9 stops.
* Stops 1 (110, 120) and 4 (110, 345) were mis-entered during the run. They were
  remeasured after the run at the same commanded positions, with the gantry still
  switch-homed. Stop 3 (550, 120) was remeasured as a check: within 0.1 / 1.3 mm of the
  original, which it keeps. Stop 7 (110, 580) was remeasured the same way after re-homing,
  because the camera disagreed with it most (5.1 mm in X): 107.6, 579.4 against 107.3,
  580.7, so it keeps its original value and the disagreement is camera-side.
* After both fixes, hand-measured center − commanded averages (−1.9, −2.3) mm over the 9
  stops.

## Analysis settings

* **Ring detector, official** (the run's `summary.json` and MANIFEST line), in
  `k6-report-ring/`. Added after the run: red bands 165–179 and 0–8, fit to the rim's
  outer edge only (`--detector ring`), r = 36.8 mm. Its settings were chosen while looking
  at this run's validation stops and missed frames, so a second capture is needed to show
  they generalize.
* Arc detector, `k6-report/`: the original analysis, kept for comparison. Mallet HSV band
  165–179, r = 36.8 mm. The touchscreen run had 73.5 mm, the diameter, and crashed with no
  detections (fixed in e12a46a).
* Blob detector, `k6-report-blob/`: for comparison only, HSV 165–179. Its centroid is pulled
  toward the arm and chain (validation raw 27.6 mm).
* Videos aren't in git (235 MB): `../benchmark-videos/2026-12-07/k6/run-01_1144/` next to
  the repo (rink-video/frames.mjpg, k6-report*/overlay.mp4), and on the Jetson.

## Pass rule: restated Dec 7 (Patrick), original reported beside it

K6 asks whether the gantry follows the trajectory the Pico planned. The original rule
compared every frame with the plan at the frame's host-receipt time, and checked the camera
against the hand stops at 5 mm. Both of those grade the camera as much as the gantry: the
camera timestamp is taken when the frame arrives, not when it was exposed, and the camera's
own error against the hand is up to 5.6 mm. Patrick restated it as: check that the mallet
is where it should be when it should be there, relative to the start of each move, overlaid
on the Pico's intended motion.

**Restated rule (official, `rule_statuses.restated`):**

1. **Trajectory, aligned per move** (`trajectory_aligned`): for each move, one time shift
   (camera time − plan time, searched −60 to 80 ms in 0.5 ms steps, at least 5 frames) is
   fitted to minimize the RMS distance from each camera point to where the plan had the
   mallet at that moment. Every frame must then be within 20 mm. Raw camera positions: no
   rim-plane correction, no offset removal, no lag estimate.
2. **Stops, hand-measured** (`stops_hand`): every hand-measured stop within 20 mm of the
   commanded position. No camera involved.
3. **No lost steps**: caliper return drift ≤ 1 mm (`drift_caliper`) and no Pico step-timing
   faults (`step_faults`).
4. **Data quality**: coverage ≥ 90% of frames per move (`coverage`), no dropped frames
   (`video`).

**Original rule (`rule_statuses.original`), still computed:** every validation stop within
5 mm of the hand value, uncorrected (`detector_raw`); every frame within 20 mm of the plan at
its host-receipt time (`path_raw`); coverage ≥ 90%; no dropped frames; no step faults.

The 20 mm tolerance is unchanged. What changed is the time reference (each move's own start
instead of host receipt) and that the camera is no longer graded against the hand at 5 mm.
Its 5.6 mm disagreement is reported as measurement uncertainty instead.

## Results (ring, official)

| Item | Result | Status |
|---|---|---|
| **Trajectory, aligned per move** (≤ 20 mm) | worst frame 10.3 mm (S CD); fastest moves 9.8 mm (F F23); worst-move RMS 7.1 mm; 0 of 24 moves have a frame over 20 mm | **pass** |
| **Stops, hand vs commanded** (≤ 20 mm) | 9 of 9, max 4.65 mm (stop 6), 2.4–4.7 mm | **pass** |
| **Caliper return drift** (≤ 1 mm) | 0 at all 4 checks (below what calipers resolve) | **pass** |
| **Step-timing faults** | 0 | **pass** |
| **Coverage** (≥ 90% per move) | min 91% (CD and DC) | **pass** |
| **Video** | 1,313 frames, 0 dropped | **pass** |
| Supporting: two-way path distance (time-free) | camera → plan 9.9 mm, plan → camera 10.4 mm (F F01), last frame → planned end 10.4 mm | not gating |
| Supporting: camera vs hand (measurement uncertainty) | raw max 5.6 mm (stop 7), leave-one-out corrected 3.4 mm | not gating |
| Supporting: camera return drift | 1.15 mm, allowance 1.24 mm | inconclusive, not gating |
| Original rule: detector raw (≤ 5 mm) | 5.6 mm, 1 of 9 stops over (stop 7, by 0.6 mm) | fail |
| Original rule: path at host-receipt time (≤ 20 mm) | 26.6 mm (F F23); scheduled moves 12.8 mm | fail |
| Original rule: path, one global lag fitted (estimate) | 18.5 ms; every move ≤ 8.0 mm | estimate only |

**Overall: pass under the restated rule; fail under the original rule.** Both are in
`summary.json` (`rule_statuses`).

### Per move (ring)

S = 1,500 ms scheduled moves, F = fastest moves (no arrival time). Shift = camera time −
plan time for that move.

| Move | Frames | Shift (ms) | Aligned max (mm) | Aligned RMS (mm) | Host-receipt max (mm) | Path distance cam→plan / plan→cam (mm) |
|---|---|---|---|---|---|---|
| S AB | 44 | +43.0 | 8.4 | 7.1 | 11.9 | 8.4 / 8.2 |
| S BC | 42 | +49.0 | 7.6 | 3.2 | 11.0 | 8.3 / 6.5 |
| S CD | 39 | +2.0 | 10.3 | 5.0 | 10.4 | 9.9 / 9.3 |
| S DA | 45 | −5.0 | 5.8 | 5.1 | 5.9 | 6.1 / 5.4 |
| S AD | 44 | +44.5 | 6.6 | 5.1 | 11.1 | 6.4 / 6.6 |
| S DC | 40 | +39.5 | 9.2 | 5.6 | 11.0 | 8.8 / 8.4 |
| S CB | 44 | −3.5 | 7.0 | 3.2 | 7.8 | 5.1 / 5.7 |
| S BA | 44 | +4.5 | 7.6 | 6.4 | 7.7 | 7.6 / 7.5 |
| S AC | 44 | +42.0 | 6.9 | 3.1 | 12.8 | 7.4 / 7.0 |
| S CA | 44 | −2.0 | 6.1 | 3.0 | 6.1 | 6.0 / 6.3 |
| S AB | 45 | +40.0 | 7.9 | 6.7 | 10.6 | 7.8 / 7.7 |
| S BD | 44 | +25.0 | 8.0 | 6.3 | 11.1 | 7.9 / 6.8 |
| S DB | 45 | +16.5 | 8.1 | 6.9 | 9.5 | 8.1 / 8.0 |
| S BA | 45 | +3.0 | 8.2 | 6.8 | 8.2 | 8.2 / 8.0 |
| F F01 | 14 | +19.5 | 6.3 | 4.3 | 26.3 | 6.0 / 10.4 |
| F F12 | 19 | +22.0 | 6.0 | 2.4 | 24.3 | 5.7 / 3.6 |
| F F23 | 14 | +14.5 | 9.8 | 4.8 | 26.6 | 5.3 / 5.3 |
| F F30 | 19 | +13.5 | 8.0 | 6.4 | 17.1 | 7.5 / 7.5 |
| F F02 | 26 | +23.0 | 4.4 | 2.2 | 24.1 | 4.5 / 3.3 |
| F F24 | 14 | +12.5 | 5.0 | 3.5 | 13.9 | 4.5 / 3.7 |
| F F41 | 15 | +15.0 | 6.8 | 5.9 | 15.7 | 6.6 / 6.6 |
| F F13 | 28 | +18.5 | 7.2 | 6.3 | 21.7 | 6.5 / 6.5 |
| F F34 | 15 | +21.5 | 8.4 | 7.1 | 22.5 | 7.7 / 7.7 |
| F F40 | 15 | +9.0 | 5.7 | 2.2 | 9.5 | 3.0 / 7.4 |

No move's best shift sits at the edge of the search window.

### What the remaining ~10 mm is, and caveats

* The aligned error uses raw camera positions, so it includes the camera's own error: a
  static offset of about (−0.5, −2.7) mm and up to 5.6 mm at one stop (table below). The
  gantry's own tracking error is at most the 10.3 mm measured, likely less.
* The fast moves' shifts (9 to 23 ms) are consistent with a camera delay of tens of ms. The
  scheduled moves' shifts are spread from −5 to 49 ms because at 1,500 ms the mallet moves
  slowly, so a few ms of shift trades against the camera's few-mm static offset along the
  direction of travel. The shifts are fit parameters, not latency measurements.
* The check is relative to each move's start. It shows the shape and timing of the motion
  within a move, not absolute latency from command to motion (K5 covers the Pico's step
  timing against its own plan, within microseconds).
* A single shift per move can't hide a mid-move stall or slowdown: a 200 ms pause halfway
  through a 1 s move leaves over 20 mm of error at the best shift, while the time-free path
  distance stays under 1 mm (unit test `test_aligned_check_catches_a_mid_move_pause_the_path_check_misses`).
* The ring detector's settings were tuned on this run. The hand stop values carry human
  measurement error (stops 1 and 4 were mis-entered during the run and remeasured, see
  above).
* The criterion was restated after seeing this run's data. The original rule's verdict is
  kept beside it so the report can show both.

### Detector comparison (same capture, same ground truth)

| Item | Ring (official) | Arc (`k6-report/`) | Blob (`k6-report-blob/`) |
|---|---|---|---|
| Validation stops with ≥ 30 detections | 9 of 9 | 6 of 9 (y = 120 row: 2, 4, 20) | 9 of 9 |
| Camera vs hand, raw max | 5.6 mm | 6.7 mm | 27.6 mm |
| Camera vs hand, LOO corrected | 3.4 mm | 3.2 mm | 29.3 mm |
| Coverage, min per move | 91% | 38% | 100% |
| Trajectory, aligned per move | 10.3 mm | 55.8 mm | 35.7 mm |
| Path at host-receipt time | 26.6 mm | 46.9 mm | 47.8 mm |
| Restated / original rule | pass / fail | fail / fail | fail / fail |

The arc fit fails on the crescent the arm leaves visible; the blob centroid is pulled
toward the arm and chain. The ring fits only the rim's outer edge.

### Camera accuracy: ring, camera − hand per stop (mm)

| Stop | commanded | X | Y | radial |
|---|---|---|---|---|
| 1 | (110, 120) | +0.3 | −3.6 | 3.6 |
| 2 | (330, 120) | +1.0 | −4.2 | 4.3 |
| 3 | (550, 120) | +1.1 | −1.2 | 1.6 |
| 4 | (110, 345) | −3.2 | −2.1 | 3.8 |
| 5 | (330, 345) | −0.1 | −3.9 | 3.9 |
| 6 | (550, 345) | +1.7 | −2.1 | 2.7 |
| 7 | (110, 580) | −5.1 | −2.3 | **5.6** |
| 8 | (330, 580) | +0.1 | −3.6 | 3.6 |
| 9 | (550, 580) | −0.0 | −1.0 | 1.0 |

* Mean (−0.5, −2.7), std (2.1, 1.1). With the wall offsets, hand and camera agree in X. The
  earlier ~12 mm "X datum" disagreement was the missing wall offset.
* X: the x = 110 column reads low by 0.3 → −3.2 → −5.1 as y grows; the other columns are
  within ±1.7. That trend is camera-side (calibration or rim parallax near the −X edge) and
  is the only thing over 5 mm.
* Y: the camera reads 2.7 mm low on average, about the same at every stop. A constant
  offset like this is what the leave-one-out correction removes, which is why the
  corrected check passes.

### Why the original time-matched path check fails on fast moves

* Frames are timed at host receipt (`time.monotonic()` right after `cap.read()` returns).
  The image was exposed earlier, so a moving mallet looks behind its plan by speed × lag:
  about 27 mm at 1.5 m/s for 18 ms.
* Ring lag fit (RMS over interior motion frames): 8.35 mm at 0 ms, 2.30 mm at 18.5 ms,
  5.49 mm at 30 ms, one clear minimum. This is exposure-to-receipt delay plus any
  Pico-host clock error. It is a fit, not a measurement. A Pico-driven LED in view of the
  camera would measure it directly.
* Arc F23 has one frame at 46.9 mm, likely a misdetection; the ring detector has no such
  outlier.
* The restated rule doesn't need the lag fit: aligning each move to its own start cancels
  any constant delay, whatever its value.

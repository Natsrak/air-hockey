# K6 run-01_1144 (Dec 7), cleaned

## What was changed (raw kept)

* `raw_capture_before_cleanup.jsonl` is the capture as recorded. `capture.jsonl` has the
  validation ground truth recomputed, and `cleanup.json` lists every stop.
* When converting edge measurements to the mallet center, the operator subtracted a rim
  radius of 1.085 mm on both axes (added it on stop 3's X) instead of 36.8 mm. Every
  center moves by 35.715 mm on each axis.
* Stops 1 (110, 120) and 4 (110, 345) were mis-entered during the run. They were
  remeasured after the run at the same commanded positions, with the gantry still
  switch-homed. Stop 3 (550, 120) was remeasured as a check: within 0.1 / 1.3 mm of the
  original, which it keeps.
* After the fix, hand-measured center − commanded is (−14.5, −7.6) mm on average at all
  9 stops. Y drifts from about −9 at y = 120 to −5 at y = 580, the same direction as K4's
  "Y travels long".

## Analysis settings

* Mallet HSV band 165–179 (magenta rim; the puck band 175–179 + 0–4 misses it).
* Arc detector, r = 36.8 mm. The touchscreen run had 73.5 mm, the diameter, and the
  analysis crashed with no detections (fixed in e12a46a).
* Blob detector, reported for comparison in `k6-report-blob/`: worse at every check
  (corrected validation max 29.3 mm).
* Ring detector (added after the run, `k6-report-ring/`): red bands 165–179 and 0–8, fit to
  the rim's outer edge only. See "Ring detector" below. `summary.json` here still holds the
  arc result.
* Videos aren't in git (235 MB): `../benchmark-videos/2026-12-07/k6/run-01_1144/` next to
  the repo (rink-video/frames.mjpg, k6-report*/overlay.mp4), and on the Jetson.

## Results (arc detector), overall **fail** under the original rules

| Item | Result | Note |
|---|---|---|
| Detector, rim-plane corrected (leave-one-out) | **pass**, max 3.2 mm (≤ 5) | 6 of 9 stops |
| Detector, raw | fail, max 16.7 mm | camera − hand: Y 0.6–2.9 mm, X +6.4 to +16.5 mm |
| Coverage | fail, min 38% | arc fit fails at the y = 120 row (stops 1–3: 2, 4, 20 detections) and during F01 |
| Path, 1,500 ms scheduled moves | max 14.5 mm raw (all 14 ≤ 20) | |
| Path, fastest moves | max 46.9 mm raw, 6 of 10 over 20 | |
| Path, single global lag estimate (18 ms) | all moves ≤ 9.2 mm except F23 | estimate, not a pass item |
| Return drift, camera | 1.14 mm, allowance 1.08 → inconclusive | target 1 mm |
| Return drift, caliper | 0, but below what calipers could resolve | operator couldn't see a gap |
| Step-timing faults | 0 | |
| Video | 0 dropped frames | |

* Fast-move path error fits camera latency. Frames are timed at host receipt, and an
  18 ms lag at up to 1.5 m/s is about 27 mm. Compensating with one global lag brings
  every move but F23 under 10 mm.
* F23 has one frame at 46.9 mm; its other 13 are ≤ 22.7 mm. Likely a single
  misdetection, not checked in the overlay video.
* The raw detector X error (+6 to +16 mm, growing with x) is a constant ~+12 mm offset
  plus a slope. A slope like that is consistent with rim-height parallax. The constant
  part is between the camera's table frame and the hand X measurements, so the X datum
  of the hand measurements may differ from the camera's. The leave-one-out affine
  correction removes it, which is why the corrected check passes.

## Ring detector (`k6-report-ring/`), overall still **fail** under the original rules

`--detector ring` in `analyze_trajectory.py`, r = 36.8 mm, analyzed offline from the saved
video.

| Item | Arc (above) | Ring |
|---|---|---|
| Validation stops with ≥ 30 detections | 6 of 9 | 9 of 9, 100% of frames |
| Validation spread (p95 per stop) | | 0.3–1.0 mm |
| Detector, rim-plane corrected (LOO) | pass, 3.2 mm | **pass, 3.4 mm** |
| Detector, raw | fail, 16.7 mm | fail, 14.6 mm |
| Coverage, worst move | fail, 38% | **pass, 91%** (CD and DC; the cable chain hides the rim near x = 280–370, y = 470) |
| Path, scheduled moves | 14.5 mm | 12.8 mm |
| Path, fast moves | 46.9 mm, fail | 26.6 mm, fail |
| Path, one global lag (18.5 ms) | ≤ 9.2 mm except F23 | ≤ 8.0 mm, every move |
| Return drift, camera | 1.14 mm, inconclusive | 1.15 mm, allowance 1.24, inconclusive |

* The detector settings were chosen while looking at this run's validation stops and
  missed frames, so a second capture is needed to show they generalize.
* Fitted radius: median 36.75 mm across frames (prototype), matching the caliper 36.8.
* Lag fit: RMS path error over interior motion frames is 8.35 mm at 0 ms, 2.30 mm at
  18.5 ms and 5.49 mm at 30 ms, a single clear minimum. Frames are timed at host receipt
  (`time.monotonic()` after `cap.read()` returns), so this is the exposure-to-receipt
  delay plus any Pico-host clock error. It is a fit, not a measurement.

### Raw detector: hand X vs camera X

Per stop, from `k6-report-ring/summary.json` (mm, minus commanded):

| Stop | commanded | hand X | camera X | hand Y | camera Y |
|---|---|---|---|---|---|
| 1 | (110, 120) | −14.5 | −1.8 | −8.5 | −6.3 |
| 2 | (330, 120) | −14.0 | −0.6 | −9.2 | −7.6 |
| 3 | (550, 120) | −13.1 | +0.4 | −9.3 | −4.7 |
| 4 | (110, 345) | −14.1 | −4.9 | −10.1 | −6.4 |
| 5 | (330, 345) | −13.7 | −1.4 | −7.9 | −6.0 |
| 6 | (550, 345) | −14.6 | −0.5 | −9.9 | −6.2 |
| 7 | (110, 580) | −15.1 | −7.8 | −5.1 | −1.6 |
| 8 | (330, 580) | −15.0 | −2.5 | −5.6 | −3.4 |
| 9 | (550, 580) | −14.3 | −1.9 | −7.2 | −2.4 |

* Hand X is a constant offset, not scatter: −13.1 to −15.1 at all 9 stops, across 440 mm
  of X travel. Stop 3 was measured on the opposite rim edge (center = edge + r) and
  agrees, so it isn't a rim-radius error. K4 also found no X scale error. So the gantry's X steps are consistent, and hand and camera disagree on
  where x = 0 is, by 11.9 ± 2.1 mm.
* This run can't say which X datum is right. The hand values use the operator's reference
  edge; the camera's use the table-origin point clicked in its calibration. One stop
  measured both ways against a known physical edge would settle it.
* Camera X at the x = 110 column drifts with y (−1.8, −4.9, −7.8). That part is camera-side
  (calibration or parallax near the −X edge), not hand.
* Y: hand and camera agree to 3.1 ± 1.1 mm, and both get less negative toward the far
  row (hand −9 → −6, camera −6 → −2.5), the same direction as K4's "Y travels long".

# K6 run-01_1144 (Dec 7), cleaned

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
* Blob detector, `k6-report-blob/`: for comparison only. Corrected validation max 29.3 mm.
* Videos aren't in git (235 MB): `../benchmark-videos/2026-12-07/k6/run-01_1144/` next to
  the repo (rink-video/frames.mjpg, k6-report*/overlay.mp4), and on the Jetson.

## Results, overall **fail** under the original rules (both detectors)

| Item | Arc (`k6-report/`) | Ring (official) |
|---|---|---|
| Validation stops with ≥ 30 detections | 6 of 9 (y = 120 row: 2, 4, 20) | 9 of 9, 100% of frames |
| Validation spread (p95 per stop) | | 0.3–1.0 mm |
| **Detector, raw** (≤ 5 mm, original rule) | fail, 6.7 mm, 3 of 6 stops over | fail, 5.6 mm, 1 of 9 over (stop 7) |
| Detector, rim-plane corrected (LOO) | pass, 3.2 mm | pass, 3.4 mm |
| **Coverage** (≥ 90% per move) | fail, 38% | pass, 91% (CD and DC) |
| **Path, raw** (≤ 20 mm, original rule) | fail, 46.9 mm | fail, 26.6 mm |
| Path, 1,500 ms scheduled moves | 14.5 mm | 12.8 mm |
| Path, one global lag (estimate) | 18.0 ms; F23 64.8 mm, others ≤ 9.2 mm | 18.5 ms; every move ≤ 8.0 mm |
| Return drift, camera | 1.14 mm, allowance 1.08, inconclusive | 1.15 mm, allowance 1.24, inconclusive |
| Return drift, caliper | 0, below what calipers resolve | same |
| Step-timing faults | 0 | 0 |
| Video | 0 dropped frames | same |

Only path, raw fails because of motion. The ring's raw-detector miss is one stop by 0.6 mm.

### Ring, camera − hand per stop (mm)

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

### Fast-move path error is camera lag

* Frames are timed at host receipt (`time.monotonic()` right after `cap.read()` returns).
  The image was exposed earlier, so a moving mallet looks behind its plan by speed × lag:
  about 27 mm at 1.5 m/s for 18 ms.
* Ring lag fit (RMS over interior motion frames): 8.35 mm at 0 ms, 2.30 mm at 18.5 ms,
  5.49 mm at 30 ms, one clear minimum. This is exposure-to-receipt delay plus any
  Pico-host clock error. It is a fit, not a measurement. A Pico-driven LED in view of the
  camera would measure it directly.
* Arc F23 has one frame at 46.9 mm, likely a misdetection; the ring detector has no such
  outlier.

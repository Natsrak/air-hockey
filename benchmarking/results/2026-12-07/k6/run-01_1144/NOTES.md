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
* Videos aren't in git (185 MB): `../benchmark-videos/2026-12-07/k6/run-01_1144/` next to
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

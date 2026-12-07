# Benchmark runs, 2026-12-07

The newest line for a run wins. Report the runs marked **FINAL**.

| Finished (host clock) | Spec | Run | Result | Final | Headline | Notes |
|---|---|---|---|---|---|---|
| 2026-12-07 16:00:01Z | k1 | run-03_1046 | fail |  | 11 positions; radial mean 33.23 max 330.12 mm; max frame std 0.42 mm; min detection 98% |  |
| 2026-12-07 16:01:02Z | k1 | run-03_1046 | pass |  | 10 positions; radial mean 3.54 max 7.63 mm; max frame std 0.42 mm; min detection 98% | Cleaned: position 5 excluded (typo, re-measured as position 6). Raw CSV kept. |
| 2026-12-07 16:02:36Z | k2-stationary | run-01_1102 | invalid |  | incomplete K2 run |  |
| 2026-12-07 16:03:47Z | k2-stationary | run-02_1102 | fail |  | 6399/6399 detected; mean 12.68 median 12.44 p95 16.63 p99 17.92 max 22.56 ms; 4 over 20 ms (0.063%); superseded 650 |  |
| 2026-12-07 16:03:56Z | k1 | run-03_1046 | pass | **FINAL** | 10 positions; radial mean 3.54 max 7.63 mm; max frame std 0.42 mm; min detection 98% | Cleaned: position 5 excluded (typo, re-measured as position 6). Raw CSV kept. |
| 2026-12-07 16:06:20Z | k2-stationary | run-02_1102 | pass | **FINAL** | 6399/6399 detected; mean 12.68 median 12.44 p95 16.63 p99 17.92 max 22.56 ms; 4 over 20 ms (0.063%); superseded 650; p99 rule pass, p95 rule pass, strict rule fail | Rescored with the K2 pass rule p99 <= 20 ms (Patrick, Dec 7); p95 and the original strict rule reported beside it. |
| 2026-12-07 16:09:24Z | k2-moving | run-01_1108 | pass |  | 6104/6431 detected; mean 12.82 median 12.47 p95 17.40 p99 18.22 max 23.72 ms; 4 over 20 ms (0.066%); superseded 639; p99 rule pass, p95 rule pass, strict rule fail |  |
| 2026-12-07 16:09:56Z | k2-moving | run-01_1108 | pass | **FINAL** | 6104/6431 detected; mean 12.82 median 12.47 p95 17.40 p99 18.22 max 23.72 ms; 4 over 20 ms (0.066%); superseded 639; p99 rule pass, p95 rule pass, strict rule fail |  |
| 2026-12-07 16:18:41Z | k5 | run-01_1117 | fail |  | automatic p95 2.982 ms, -2.983/+0.000 ms; scheduled p95 9.912 ms, -10.122/+0.000 ms, /plan-request/ max 0.000 ms; 0 faults |  |
| 2026-12-07 17:22:08Z | k6 | run-01_1144 | invalid |  | analysis failed: axis 1 is out of bounds for array of dimension 1 |  |
| 2026-12-07 17:46:06Z | k5 | run-01_1117 | pass |  | replay /obs-pred/ p95 0.008 ms, +0.000/+0.008 ms, 0 over 2 ms; automatic literal p95 2.982 ms, -2.983/+0.000 ms; scheduled literal p95 9.912 ms, -10.122/+0.000 ms, /plan-request/ max 0.000 ms; 0 faults; replay rule pass, literal rule fail | Rescored with the official K5 rule: observed vs firmware-replay predicted last step, +/-2 ms (Patrick, Dec 7). Literal observed - planned reported beside it. |
| 2026-12-07 17:58:52Z | k5 | run-01_1117 | pass | **FINAL** | replay /obs-pred/ p95 0.008 ms, +0.000/+0.008 ms, 0 over 2 ms; automatic literal p95 2.982 ms, -2.983/+0.000 ms; scheduled literal p95 9.912 ms, -10.122/+0.000 ms, /plan-request/ max 0.000 ms; 0 faults; replay rule pass, literal rule fail | Rescored with the official K5 rule: observed vs firmware-replay predicted last step, +/-2 ms (Patrick, Dec 7). Literal observed - planned reported beside it. |
| 2026-12-07 18:04:07Z | k6 | run-01_1144 | fail |  | fail; validation raw max 16.7 / LOO 3.2 mm; min coverage 38%; path max raw 46.9 corrected 47.9 mm; lag est 18.0 ms -> 64.8 mm; drift cam 1.1 caliper 0.0 mm; faults 0; dropped 0 | Cleaned: validation ground truth recomputed with rim radius 36.8 mm (1.085 mm was used); stops 1 and 4 remeasured after the run. Analysis: mallet HSV 165-179 (magenta rim), arc detector, r = 36.8 mm. Raw capture kept as raw_capture_before_cleanup.jsonl; see cleanup.json. |
| 2026-12-07 18:23:16Z | k3 | run-01_1322 | invalid |  | invalid:  |  |
| 2026-12-07 18:24:44Z | k3 | run-02_1323 | pass |  | worst 1563 us; Rest med 1419 p95 1458 max 1563 us; Long med 1428 p95 1459 max 1541 us; Replace med 1004 p95 1059 max 1177 us; Out of bounds med 384 p95 427 max 441 us; Too fast med 335 p95 373 max 404 us; Too hard med 351 p95 389 max 510 us |  |
| 2026-12-07 18:28:12Z | k3-jetson | run-01_1328 | fail |  | 1411 MOVEs over 90 s; receipt->MOVE median 27.38 p95 39.49 max 48.39 ms; 0.0% within 8.33 ms; Pico rejections 0.0% |  |
| 2026-12-07 19:01:04Z | k3-jetson | run-01_1328 | pass |  | 1411 MOVEs over 90 s (1869 decisions sent nothing); receipt->MOVE median 27.38 p95 39.49 p99 43.98 max 48.39 ms; 100.0% within 50 ms; Pico rejections 0.0% | Rescored with the restated K3a rule: every MOVE within 50 ms of frame receipt (Patrick, Dec 7). The 8.33 ms one-frame rule is reported as legacy_one_frame. |

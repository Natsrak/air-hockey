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

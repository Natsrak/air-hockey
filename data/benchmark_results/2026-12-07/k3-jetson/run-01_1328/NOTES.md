# K3a Jetson run-01_1328 (Dec 7): where the time goes

90 s of continuous play, 1,411 MOVEs written, 0 Pico rejections.

* Model `xy_i05_seed202.npz` (sha256 0751a0ee…e1cc), YUYV 1280×720 at 120 fps, downsample 2.
* Rule (Patrick, Dec 7 evening): p99 of frame receipt to MOVE written ≤ 50 ms. Result:
  **pass**, p99 43.98 ms. The every-MOVE rule from earlier on Dec 7 is reported beside it
  as `strict`: also pass, max 48.39 ms, 100% within.
* The run was first scored against one 120 fps frame (8.33 ms) and failed, 0% within. That
  result is kept in `summary.json` as `legacy_one_frame`. Rescoring didn't change
  `runner.jsonl`.

| Stage (from k3_jetson.csv) | median | p95 | p99 | max |
|---|---|---|---|---|
| Frame receipt → detection done (`frame_age_ms`) | 17.85 | 22.38 | 25.88 | 30.52 ms |
| Detection done → policy done | 0.67 | 0.94 | 1.09 | 4.09 ms |
| of which policy inference | 0.17 | 0.30 | 0.45 | 2.04 ms |
| Policy done → MOVE written | 8.45 | 20.73 | 24.54 | 28.81 ms |
| **Frame receipt → MOVE written** | **27.38** | **39.49** | **43.98** | **48.39 ms** |

* Receipt → detection is the largest stage. K2 measured frame receipt → puck position
  alone at 12.5 ms median.
* Policy → MOVE is the most variable stage. `refactor-movement/worker.py` queues the
  target, and its thread writes it in `_service()` only after the next serial line
  arrives (`readline()`, 0.1 s timeout; the state stream is 20 Hz, plus Pico replies).
  So every MOVE waits for the next incoming line. Waking the worker when a target is
  queued would remove most of that wait. That would be a gameplay change, and it wasn't
  made here.
* The max (48.39 ms) is 1.6 ms under the limit. The margin is thin, and most of it is that
  serial wait.
* 1,869 decisions sent nothing: 1,862 `worker_busy` (a MOVE was still awaiting ACCEPTED or
  queued), 6 `puck_tracking_lost`, 1 `worker_stopped_before_dispatch`.
* Pico replies: 1,411 ACCEPTED, 1,351 PREEMPTED, 59 DONE, 0 ERROR.

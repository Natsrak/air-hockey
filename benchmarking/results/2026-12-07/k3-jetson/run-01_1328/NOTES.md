# K3 Jetson run-01_1328 (Dec 7): where the time goes

90 s of continuous play, 1,411 MOVEs written, 0 Pico rejections. Target: frame receipt
to MOVE written within one frame (8.33 ms). Result: **fail**, 0% within.

| Stage (from k3_jetson.csv) | median | p95 | max |
|---|---|---|---|
| Frame receipt → decision (`frame_age_ms`) | 17.85 | 22.38 | 30.52 ms |
| of which policy inference | 0.17 | 0.30 | 2.04 ms |
| Decision → MOVE written | 9.27 | 21.41 | 29.34 ms |
| Frame receipt → MOVE written | 27.38 | 39.49 | 48.39 ms |

* The 8.33 ms target can't be met as the pipeline stands. K2 measured frame receipt →
  puck position alone at 12.5 ms median, before any decision is made.
* Decision → MOVE: `refactor-movement/worker.py` queues the target, and its thread
  writes it in `_service()` only after the next serial line arrives (`readline()`, 0.1 s
  timeout; the state stream is 20 Hz, plus Pico replies). So every MOVE waits for the
  next incoming line. Waking the worker when a target is queued would remove most of
  that wait. This is a gameplay change, not made here.
* 1,862 decisions were skipped as `worker_busy` (a MOVE was still awaiting ACCEPTED or
  queued), 6 as `puck_tracking_lost`.

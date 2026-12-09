# Dec 6 benchmark and deployment handoff

The repository implementation is in commit `2dd9620` (`Added K2, K3 benchmarks, touchscreen compatibility`). It adds a **camera-only K2 benchmark**, a **Pico-side K3 benchmark**, and touchscreen launch and results pages for both. The Jetson’s running Pico firmware was rebuilt with its commissioned homing and scoreboard settings. Firmware verification succeeded. A completed physical K2 or K3 result was not captured in this session.

## K2 · Jetson puck detection within 20 ms

- Runs the refactor vision diagnostic with **no model selection, policy inference, or Pico connection**. The stationary and moving entries use the same detector and differ in how the operator presents the puck. Keep motor power off.
- The clock starts when the Jetson camera reader receives the frame and stops when the calibrated detector returns a table-coordinate puck position or a miss. The interval includes host waiting, image decode, detection, and coordinate projection. It starts after camera exposure and transport to the host.
- After calibration and a 5-second warm-up, each touchscreen run measures 60 seconds. Samples are buffered during collection. JSONL contains per-frame timestamps and status, misses, skipped camera sequences, p95, maximum, and the number of successful detections over 20 ms. A valid timing pass requires at least one successful detection and zero successful detections over 20 ms. Misses and skipped sequences are separate coverage counts.
- The first iteration ran the model alongside vision. The final repository version measures the camera pipeline directly. Some README examples and the last confirmed Jetson touchscreen deployment still reflect that first iteration. To deploy the final model-free K2 flow, sync `touchscreen/home_screen.py`, `touchscreen/record_timing.py`, and `refactor/refactor-vision/vision.py` to their corresponding Jetson directories, then restart `model-picker.service` while idle.

The current vision-only CLI supports both stationary and moving trials. Use a new directory per trial. On the Jetson (Linux):

```bash
cd ~/refactor
capture=$(mktemp -d "$HOME/benchmark-captures/k2-stationary.XXXXXX")
python3 refactor-vision/vision.py --two-dimensional --trace-detection-timing \
  --seconds 60 --log "$capture/detection.jsonl"
```

## K3 · Pico MOVE decisions within 3 ms

- The benchmark build uses the same refactor gantry sketch as gameplay, with `COREXY_BENCH_MOVE_DECISION` enabled. A timestamp at receipt of the complete JSON line precedes parsing. The end timestamp is taken immediately after an accepted trajectory is submitted for motor step scheduling, or when a rejection is selected. An active move’s preemption response can occur before the new submission, so its cost is included.
- The existing reply carries `decision_elapsed_us`. This measures Pico parsing, checks, planning, and submission or rejection. Camera timing, Jetson dispatch, USB transit, and mechanical arrival are outside this interval. The earlier host one-frame target has no verification in this benchmark.
- The collector runs 100 scored commands each from rest, replacing an active move, and requesting an out-of-bounds target. It validates command IDs, expected outcomes, the temporary position reference, and Pico state. The touchscreen shows overall pass/fail and each batch’s maximum. The CSV has individual replies, batch p95/max/over-limit counts, and before/after state. Missing data, unexpected replies, a detected reset, or step-timing faults invalidate the run.
- Start **Benchmarks → K3 Pico timing** with **motor power off** and Pico USB connected. The benchmark supplies simulated `MOVE` commands, so no puck is needed. The temporary `SET_POS` reference requires homing before the next powered game.

## Verified Jetson and Pico state

- Final verified UF2 on the Jetson is `~/refactor/gantry-k3-scoreboard.ino.uf2` with SHA-256 `b6cd6152ff5ed6640a6cecc01844079a092e044baf70167913a762d6b9d213ed`.
- The final flash was built from the Jetson’s commissioned `homing_settings.json` **and** `refactor-movement/settings.json`. The Pico reported homing digest `94bbaeb6555ab7eb`, `move_decision_timing: true`, `motor_pulldowns: true`, `scoreboard_version: 2`, and `limit_recovery: "backoff_or_pause"`. Limit-hit recovery retains the existing backoff or pause behavior. Full homing is a separate operation.
- The first image used the Mac homing digest `78463ef9c683f0e7`. The UF2 wrote successfully, but the verifier caught the mismatch. A later image preserved homing settings but omitted the Jetson’s scoreboard ADC thresholds, producing `uncalibrated` and **Waiting for score**. The final image incorporates both commissioned configs. Its scoreboard snapshot reported `power: on` and `awaiting_restore`. The game runner can restore saved totals, or the physical scoreboard Reset button establishes 0–0 for a fresh game. A full scored game after this last flash was not verified.
- If a flash reports USB I/O error and the same Pico reappears as the sole `RPI-RP2` BOOTSEL drive, a retry from BOOTSEL using `--port auto` worked with motor power off. Verify the rebooted CONFIG before play. `model-picker.service` was restarted and confirmed active.
- `~/benchmark-captures` is a symlink to `/dev/shm/benchmark-captures`. The target was missing, which caused the “File exists” error. The target was recreated, and both the running Jetson recorder and final local code resolve the symlink before creating the directory. The recorder creates a unique subdirectory per run. Copy out captures before reboot because the target is RAM-backed.

## Files changed

| Area | Files and rationale |
|---|---|
| Vision | [`refactor/refactor-vision/vision.py`](../../src/refactor/refactor-vision/vision.py) adds opt-in camera-only timing. The associated [interception runner diff](../../src/refactor/refactor-intercept/intercept.py) also contains manual re-home behavior from the working tree. Final K2 collection lives in vision. |
| Firmware | [`refactor/refactor-movement/gantry/gantry.ino`](../../src/refactor/refactor-movement/gantry/gantry.ino) adds build-gated timing to the deployed MOVE handler and advertises the capability through CONFIG. |
| Collection | [`benchmarking/move_decision_benchmark.py`](../../src/benchmarking/move_decision_benchmark.py) drives K3 using existing serial transport. [`benchmarking/benchmark_io.py`](../../src/benchmarking/benchmark_io.py) supports directing CSV output to a capture folder. |
| Touchscreen | [`touchscreen/home_screen.py`](../../src/touchscreen/home_screen.py) adds benchmark entries, power-off confirmation, progress, and results. [`touchscreen/record_timing.py`](../../src/touchscreen/record_timing.py) launches the collectors and returns their results. |
| Tests and docs | [`refactor/tests/test_pipeline.py`](../../src/refactor/tests/test_pipeline.py) and [`touchscreen/test_home_screen.py`](../../src/touchscreen/test_home_screen.py) cover timing and menu behavior. [Benchmark README](../../src/benchmarking/README.md) and [touchscreen README](../../src/touchscreen/README.md) describe deployment and operation. Use the vision-only K2 instructions above in place of any model-based README example. |

## Existing evidence and remaining measurements

- **K1:** [`benchmarking/detection_benchmark.py`](../../src/benchmarking/detection_benchmark.py) already measures stationary puck localization against manually measured table coordinates. No saved K1 detection CSV was found in either benchmark folder.
- **K4:** The [saved caliper run](../../data/benchmark_results/2026-12-03/k4/run-01/movement_square.csv) covers 14 endpoints on a 254 mm square and its diagonals. All 14 were within 20 mm, with a worst radial error of **5.61 mm** across those waypoints.
- The K4 CSV’s host dispatch-to-acknowledgement values include communication and host handling. The [trajectory overlay videos](../../videos/hardware_runs/README.md) illustrate gameplay and scheduled paths. Neither supplies the K2 or Pico-side K3 timing result.
- The final pipeline test module passed **52 tests**, including synthetic vision and serial cases. The deployed gantry sketch compiled with and without K3 timing. The handoff still needs final camera-only K2 deployment and saved physical K2/K3 runs.

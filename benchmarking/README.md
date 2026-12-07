# Jetson benchmarks

From the Mac, copy this folder alongside the Jetson's existing `~/refactor` tree. Substitute your Jetson SSH destination.

```sh
scp -r /Users/jackkugler/ECE459/benchmarking jetson@192.168.55.1:~/
scp /Users/jackkugler/ECE459/refactor/refactor-movement/{movement,transport}.py jetson@192.168.55.1:~/refactor/refactor-movement/
ssh jetson@192.168.55.1
cd ~/benchmarking
```

Use the Jetson Python environment that already runs the corresponding refactor hardware tools. The movement script uses pyserial. The detection script uses OpenCV and NumPy. Run either benchmark directly with its hardware available.

## Paddle movement

```sh
python3 movement_benchmark.py
```

Use `--port auto` or `--port /dev/serial/by-id/…` to override the configured Pico port.

Build and flash the updated gantry firmware using the [refactor firmware instructions](../refactor/README.md#transfer-and-pico-update). The movement benchmark checks for arrival-timing support before starting a run.

Place the paddle at the desired start before launching the script. Enter its paddle-center coordinates in the table frame, in millimeters. The Pico uses those coordinates for its travel limits. The benchmark uses that same point as local `(0, 0)` and performs no switch homing.

Type `run` to trace a 10-inch square in both directions, traverse both diagonals in both directions, and return to the start. The square extends in positive X across the table and positive Y toward the opponent. At each stop, enter signed `dx dy` in millimeters from the displayed target. Enter `-2 1` if the paddle center is 2 mm in negative X and 1 mm in positive Y relative to that target. The CSV stores the offsets as entered. Type `run` again for another CSV using the same reference, or `quit` to exit. New files are named `movement_square_*.csv`.

Both durations start when the Pico receives the complete MOVE command. The prediction includes the scheduled handoff delay. The measured arrival uses the time when both commanded motor step counts reached their target and stayed there through the scheduled arrival segment. The Pico reports that elapsed time in `DONE`. The manual offsets measure physical endpoint error.

## Puck detection

```sh
python3 detection_benchmark.py
```

Use `--source /dev/video1` to override the configured camera. Keep all five blue dots visible for startup calibration. Then place the puck and enter its measured center as `x y` in millimeters. Use the calibrated table origin at the near corner where both coordinates are zero. X increases across the table and Y increases toward the opponent. Keep the puck still until the average appears. If prompted to retry, enter the coordinates again. Type `quit` to exit.

Each script prints its timestamped CSV path in `~/benchmarking` and saves each completed measurement as you go.

## K2 detection timing on the Jetson

Leave motor power off. Set `model` to the deployed model and use the same camera
and downsample settings as gameplay. Keep the puck stationary during the first
run and feed moving pucks during the second. Each run calibrates, prints
`READY`, warms up for five seconds, then measures for 60 seconds.

```sh
cd ~/refactor
model="$HOME/models/xy_i05_seed202.npz"
MODEL="$model" bash run_continuous.sh --no-execute --continuous --trigger-mode continuous \
  --trace-detection-timing --seconds 60 --log "$HOME/k2-stationary.jsonl"
MODEL="$model" bash run_continuous.sh --no-execute --continuous --trigger-mode continuous \
  --trace-detection-timing --seconds 60 --log "$HOME/k2-moving.jsonl"
```

Use fresh log filenames on each run. The JSONL records one sample per observed
frame and a summary. The receipt timestamp is taken at the host camera reader.
Latency includes host queueing, decode, detection, and projection. The summary
counts misses, gaps between consumed camera sequence numbers, and consumed
frames where the control loop bypassed observation. P95 and maximum are for
successful detections. Exit code 2 means the completed run missed the timing
criterion.

## K3 MOVE decision timing on the Pico

Build the same gantry sketch used for refactor gameplay with timing enabled.
The benchmark checks that the Pico reports `backoff_or_pause` limit recovery.
From the repository root, using the Arduino CLI and the installed Pico W core
and ArduinoJson library, run the following.

```sh
arduino-cli compile --fqbn rp2040:rp2040:rpipicow \
  --build-property compiler.cpp.extra_flags=-DCOREXY_BENCH_MOVE_DECISION \
  --output-dir build/k3-gantry refactor/refactor-movement/gantry
```

Use the usual Jetson flash procedure with the resulting `gantry.ino.uf2`.
Stop the game runner, disconnect gantry motor power, and leave Pico USB
connected for the flash and benchmark. Then run:

```sh
cd ~/benchmarking
python3 move_decision_benchmark.py --port auto --motor-power-off
```

Use the gantry's explicit serial path when multiple Pico devices are connected.
The benchmark sets a temporary logical reference at the workspace center and
saves firmware configuration, before/after state, 100 measured replies per
batch, and the batch summaries in a timestamped CSV. The replacement batch
records one additional seed move to establish an active trajectory. Exit code
2 means at least one decision in the measured batches exceeded 3,000 µs. Exit
code 1 means the run was invalid. The timing build retains the gameplay
commands and limit recovery behavior. Home the gantry before powered play to
replace the temporary benchmark reference. The normal build is also available
for gameplay without the additional timing field.

## Analyze movement offsets on the Mac

Copy the movement CSVs back from the Jetson, then pass the file for the run you want to analyze. The analysis script uses Matplotlib.

```sh
cd /Users/jackkugler/ECE459/benchmarking
scp 'jetson@192.168.55.1:benchmarking/movement_square_*.csv' .
python3 analyze_movement.py movement_square_TIMESTAMP.csv
```

The script prints separate X and Y statistics and writes a 300 dpi plot and a summary CSV beside the input file. Offset signs follow the benchmark's measured-minus-target convention.

### Analyze move timing

```sh
python3 analyze_latency.py movement_square_TIMESTAMP.csv
```

The script writes a timing plot and summary CSV beside the input. The signed difference is Pico step-count arrival minus the Pico's predicted duration. A negative difference is possible because the step counts can reach the rounded endpoint before the continuous trajectory ends. Older CSVs contain Jetson stopwatch timings and require a new benchmark run for this comparison.

## K5 Pico arrival timing

Build the deployed refactor gantry sketch with
`COREXY_BENCH_MOTION_TIMING` and `COREXY_BENCH_MOVE_DECISION`. Generate the
homing and movement headers from the **deployed Jetson settings** before
compiling. The movement settings include the scoreboard ADC thresholds.
With both headers generated for the target, the Arduino CLI build property is:

```sh
--build-property 'compiler.cpp.extra_flags=-DCOREXY_BENCH_MOTION_TIMING -DCOREXY_BENCH_MOVE_DECISION'
```

Use the usual USB flash procedure with gantry motor power off. After reboot,
inspect CONFIG and check the homing digest, pull-downs, `backoff_or_pause`,
K3 `move_decision_timing`, K5 `move_arrival_result`, and K6 `benchmark_clock`.
Check scoreboard status with the scoreboard powered on before returning to play.

With gameplay stopped, open **Benchmarks → Next → K5 Arrival timing** on the
touchscreen. Choose **Motor OFF - Dry run** for the unpowered check or
**Motor ON - Start** for the powered run. Clear the gantry and table before
starting a powered run. The powered collector starts by homing.
The powered and unpowered runs use three automatic-timing and three
1,500 ms square-and-diagonal runs. The timestamped CSV includes requested,
committed, and observed times on the Pico clock in microseconds. The
observed time comes from emitted steps. Negative error means the rounded
endpoint was reached early. The timing threshold is **±2 ms**. A step
fault, unexpected reply, or incomplete measurement invalidates the run.
An unpowered run sets a temporary reference, so home before powered play.

## K6 camera trajectory and return drift

Use the same benchmark image. Stop gameplay, remove the puck and other red
objects, and open **Benchmarks → Next → K6 Mallet tracking**. Enter the measured
red rim radius on the touchscreen. Keep the full mallet front visible.
The collector calibrates the camera, homes once, and prompts for five
independently measured mallet centers in table X/Y millimeters. Clear the
camera view before submitting each measurement. Keep the camera and table
reference fixed throughout the run.

The collector records three reference returns at **(330, 200) mm**, the
timed motion course, and one final return. It saves native MJPEG, the frame
index, accepted Pico trajectories, bracketing clock queries, and gantry
state. The touchscreen waits for analysis and shows numeric trajectory,
coverage, and drift results. Copy the displayed capture directory to the Mac
to inspect the detailed report.

The new `k6-report` directory contains an overlay, per-frame CSV, and JSON
summary. The overlay marks the inferred mallet center in green and the
planned point in cyan. It is for review. Use the indexed CSV timestamps for
timing. The detector must agree with all five independent reference
measurements to within 5 mm. For each move the report includes 90% coverage
and 20 mm error checks, plus the position allowance attributable to clock
synchronization. Frame timestamps are from host receipt, so the report
labels the physical time-aligned result **inconclusive** until
exposure-to-host latency can be bounded. The separate reference comparison
reports absolute offsets, net drift, and the measured repeatability
allowance for evaluating the **1 mm** target.

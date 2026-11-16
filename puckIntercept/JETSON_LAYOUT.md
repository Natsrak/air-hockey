# Connecting to and running the Jetson interception code

From the Mac:

```sh
ssh -i /private/tmp/physicsStudy_jetson_20261108 jetson@192.168.55.1
```

This uses SSH's normal port 22, user jetson, the Jetson's USB-network address, and the existing private-key file on the Mac. The key is not a file on the Jetson. Automated calls add `-o BatchMode=yes -o ConnectTimeout=10` and pass one quoted remote command; they do not open a persistent terminal or require the Jetson to have Internet access. Host-key checking remains enabled. The temporary key file must exist on the Mac; if removed, another trusted key must be configured.

The deployed project is `/home/jetson/air-hockey-intercept/` (equivalently `~/air-hockey-intercept`). It is a selectively copied runtime tree, not a Git checkout. Maintained source lives in ECE459 on the Mac. `puckIntercept/deploy.py` stages files and both Pico UF2 images in the ignored local `puckIntercept/jetson/rootfs/`, transfers them with rsync over SSH, verifies remote SHA-256 checksums, and records the verified file set separately from flash receipts. Fetch copies generated calibration/benchmark/flash results back into `puckIntercept/jetson/fetched/`.

The usual command, once matching safety firmware is flashed and hardware ready, is:

```sh
cd ~/air-hockey-intercept
bash puckIntercept/run_continuous.sh
```

The shell script changes into the project root and starts:

```sh
python3 puckIntercept/intercept.py --execute --continuous --seconds 0 --port /dev/ttyACM0 --source /dev/video0 --config puckIntercept/jetson_camera.json
```

It runs in the foreground of your terminal. It does not install or launch a background service. Keep that session open; Ctrl+C requests an operator STOP and releases resources. Camera/video and Pico/dialout permissions are required; the jetson account currently has both groups. Do not run a recorder or serial monitor at the same time.

## Files

| Jetson file, relative to project root | Responsibility |
|---|---|
| puckIntercept/run_continuous.sh | Launcher, default options |
| puckIntercept/intercept.py | Startup, processing loop, command/arrival checks, trial rearming |
| puckIntercept/camera.py | Latest-frame native MJPEG capture thread, JPEG decode/downsampling |
| puckIntercept/processing.py | Coordinate/HSV-threshold scaling, trigger position |
| puckIntercept/predictor.py | Velocity fit, crossing prediction, feasibility calculation |
| puckIntercept/controller.py | Fresh controller state and verified runtime limits |
| puckTracking/auto_calibrate.py, calibration.py | Five-blue-dot automatic calibration and mm transform |
| puckTracking/nano/vision.py | HSV red-object detector |
| gantry/home_pico.py | Serial HOME and switch-query helper |
| trajectory_planning/serial_controller.py | JSON USB serial transport and safety-event handling |
| firmware/gantry.ino.uf2 | Interception controller firmware image, flashed separately |
| firmware/corexy_pico.ino.uf2 | Text demo image, sharing the same protected engine |

## Execution flow

At startup the Nano opens the camera while the Pico homes, calibrates the full 1280×720 image from five landmarks, verifies the Pico's safety capability/workspace, sets speed/acceleration limits, and explicitly parks at the defensive midpoint. It prints READY only after startup succeeds.

Acquisition is full-field MJPEG at requested/verified 120 FPS; default tracking is 640×360. The Jetson decoder currently falls back to full decode plus area downsampling. The processing loop selects the newest packet rather than accumulating stale frames. Measured tracking throughput is about 34 FPS, not 120 processed detections/s.

Each detection is transformed into table millimeters. A puck approaching from the opponent side crosses the velocity trigger at Y=877.570 mm, 203.2 mm beyond center. The predictor fits velocity from recent observations and estimates crossing of the defensive line at Y=207.645 mm. Targets use the measured Pico X workspace (currently 59.864–603.076 mm). Invalid/noisy observations, unreachable deadlines and out-of-workspace targets are rejected.

For a feasible target, the Nano sends one JSON MOVE over `/dev/ttyACM0`. The Pico owns step generation, acceleration/speed enforcement, limits and homing; Linux GPIO timing does not drive motor pulses. Current parking/interception limits are 1,500 mm/s and 11,000 mm/s² per motor. The paddle arrives stopped near its fastest feasible cubic duration, holds through predicted puck arrival, and the Nano clears history/rearms for the next trial. No normal trial rehomes; the paddle remains at its last target.

With updated safety firmware, any normal-motion limit trip immediately stops STEP pulses in the Pico IRQ, cancels the trajectory and starts one bounded HOME-only recovery attempt. The host test aborts while preserving firmware-owned recovery. It does not resume the puck shot or automatically park. Homing is now 30/3/15 mm/s seek/latch/backoff. See gantry/LIMIT_INTERRUPTS.md for failure cases and physical test requirements.

Copying the Python tree or UF2 files onto the Jetson is NOT flashing. A matching new Pico image must be written and verified before the new interrupt behavior is active. At the latest inspection, SSH was working but no Pico serial or RP2 boot device was attached, so the new images were deployed but not flashed.

Cartesian acceleration defaults are X=11,000 mm/s² and Y=7,000 mm/s². Startup verifies these settings, and arrival-time prediction checks them alongside the motor limits.

# Jetson interception refactor

Copy the whole `refactor/` folder (`src/refactor/` in this repo) to the Jetson and keep the selected `.npz` in your separate model directory. The four stages run together. The standalone commands are available for diagnostics if a full run reports a problem.

## Run on the Jetson

The runtime, Python modules, and Pico sketch are all included in this folder. The deployed Jetson needs Bash, Python 3.8 or newer, NumPy, pyserial, OpenCV with V4L2 MJPEG support, access to the camera and Pico, and a separately copied exported `.npz` model. Arduino tooling is only needed to build the Pico image.

1. Put the selected model in `~/models/` and edit the settings at the top of [run_continuous.sh](run_continuous.sh). The defaults are `xy_i05_seed202.npz`, automatic Pico detection, `/dev/video0`, and continuous RL control. If multiple Picos are connected, use `ls -l /dev/serial/by-id/` and set `PORT` to the gantry Pico’s full path. The runner checks gantry firmware and workspace before HOME.
2. Match `limit_debounce_us` in the Jetson's [movement settings](refactor-movement/settings.json) to the value reported by the gantry Pico's `CONFIG` response. The repository firmware and JSON default to **5000 µs**. If the runner reports a mismatch, update the movement JSON used by that launch to match the intended Pico. Camera mode, rink measurements, and HSV thresholds remain in [vision settings](refactor-vision/settings.json).
3. Clear the gantry travel, keep the five blue dots visible, and close other processes using the serial port or camera. From the copied `refactor/` folder, launch the full continuous RL run.

On the Jetson (Linux):

```sh
bash run_continuous.sh
```

For a device-free configuration check, run `bash run_continuous.sh validate`. Normal startup checks CONFIG and the workspace, homes, calibrates in the home corner, applies the model limits, and parks. The terminal shows startup progress, trial transitions, move acknowledgements, and faults. The launcher creates no log files with the shipped settings. Press Ctrl+C to request STOP.

On the Jetson, gameplay and trajectory benchmarks use `YUYV` (YUY2) by default, including games started by `model-picker.service`. Pass `--camera-format MJPG` to select JPEG capture. Trajectory video saves up to 60 fps while gameplay uses the full-rate camera stream. See the [Jetson K2 comparison](../../docs/work_summaries/Dec6_yuy2-k2-results.md).

During normal RL or deterministic play, the controller starts on a reliable puck estimate and stays at the last target between moves. After sustained tracking loss or repeated destinations with a stationary puck, the paddle follows a U-shaped recovery when either the paddle or the last puck fix is below 150 mm in Y. At higher Y positions it moves to a random point inside the workspace. Use `bash run_continuous_legacy.sh` for the previous launcher behavior. To pick another mode from the main launcher, pass `--trigger-mode` or set `TRIGGER_MODE` in the launcher. See the [interception README](refactor-intercept/README.md) for mode details.

## Configuration

| Settings | Owns |
| --- | --- |
| [Vision](refactor-vision/README.md) | Camera source and mode, packet age and stall limits, rink and blue-dot measurements, calibration convergence, red HSV filtering |
| [Homing](refactor-homing/README.md) | HOME timeout and optional expected firmware homing digest |
| [Movement](refactor-movement/README.md) | Serial device, stream and watchdog settings, movement and recovery timeouts, firmware board and normal-motion debounce |
| [Interception](refactor-intercept/README.md) | Model path, session duration, trigger behavior, preview, logging, tracking grace, and workspace clamping |
| [Pico homing settings](refactor-movement/gantry/homing_settings.json) | Physical switch mapping, homing phases and debounce, and measured workspace. Rebuild and flash after editing. |

Table X runs down across the width and Y runs right along the length from the upper-left inside corner. Calibration and firmware positions use millimeters. Policy observations use meters and meters per second. Packet timestamps use the host monotonic clock at receipt. Control cadence and trained motion limits come from model metadata.

## Transfer and Pico update

Run `python refactor/deploy.py user@jetson` from `src/` on the source machine to sync the runtime into `~/refactor` on the Jetson. `deploy.py` calls `rsync`, which Windows doesn't have: on Windows, use Git Bash or WSL, or copy with `scp -r refactor user@jetson:~/` from `src/`. The sync leaves model files separate and can replace files with matching names in the destination, including the Jetson's settings files. The repository's movement and homing settings hold the commissioned values; the vision settings have not been compared with the Jetson's, so back those up before a sync. Use a fresh remote directory with `--directory` for a separate deployment. To add the launcher to an existing test install, copy only `run_continuous.sh` into that install’s `refactor/` folder.

To test the Pico image after the first full run with the working firmware, turn motor power off and use the optional flash path. The source machine needs Arduino CLI, the Earle Philhower RP2040 board package, and ArduinoJson 7. The Jetson needs pyserial, `lsblk`, and either automatic BOOTSEL mounting or `udisksctl`.

If a prepared `gantry.ino.uf2` is already beside the launcher and `gantry/homing_settings.json` in the movement folder matches that build, stop the runner and run this on the Jetson (Linux).

```sh
bash flash_pico.sh
```

The script prompts for motor power-off confirmation and selects a single Pico automatically. For multiple Picos, set `PORT` in the script to the gantry Pico’s stable path. The Jetson only uploads and verifies the prepared binary. It does not need Arduino CLI for this path. The expected normal-motion debounce in the Jetson movement JSON must match the image.

If UDisks denies mounting `RPI-RP2`, the flasher requests `sudo` for the mount and cleanup. Run the script as your normal user. With `PORT="auto"`, rerun the same script if a failed attempt left the Pico in BOOTSEL. It can resume from a single Raspberry Pi BOOTSEL drive and verifies the rebooted Pico on the same physical USB connection.

To build, transfer, and flash in one step from the source machine, use the deployment helper. From `src/` (macOS, or Git Bash/WSL on Windows, since it needs `rsync`):

```sh
python refactor/deploy.py user@jetson --flash --motor-power-off
```

The command compiles on the source machine and transfers the UF2 with the runtime. The Jetson writes the image over USB and verifies the same Pico after USB re-enumeration, including normal-motion debounce, homing digest, firmware safety capabilities, and motor input pull-downs. USB update and re-enumeration require hardware verification. After the firmware is verified, restore motor power and repeat the same full-pipeline command. If the serial device number changes, update the movement JSON or use a stable `/dev/serial/by-id/` path.

The updated Pico sketch lets automatic STOP requests preserve a limit HOME even if the trip occurs before the host receives its safety telemetry. The host also skips automatic STOP when it observes an active limit HOME on the baseline firmware. An explicit operator STOP can still interrupt homing.

## Fault handling

| Fault | Existing source behavior | Refactored behavior |
| --- | --- | --- |
| Missing or ambiguous puck | The runner uses tracking grace and can return to center after losing a trial. | In continuous play, run stall recovery after sustained loss and resume on a reliable puck estimate. |
| Camera read failure, replaced capture, changed geometry, or stale frame | The runner raises on capture change or frame age above 120 ms, including frames that become stale during processing. | End the trial, pause policy moves, and recalibrate on capture or geometry changes. |
| Known planner rejection | A matching `no_solution`, `out_of_bounds`, `too_fast`, `too_hard`, `bad_time`, or `too_late` clears the pending move. The previous accepted trajectory remains active. | Preserve the accepted trajectory and summarize repeated rejections. |
| Lost MOVE acknowledgement, incomplete protocol sequence, stale telemetry, or malformed serial frame | The controller worker records an error, exits, and attempts STOP. DONE or PREEMPTED before ACCEPTED also fails the worker. | Report telemetry age and pending ID. Drop the interrupted move, attempt STOP, and require fresh idle, homed telemetry before parking. |
| USB disconnect | The serial device may disappear or change ACM number. | Wait for the same Pico to return. Resume only after revalidating the firmware and home reference. An idle Pico that rebooted and lost HOME can re-home automatically. |
| `Pico firmware must support move_y_floor to enforce min_motion_y_mm` | The interception settings require a Y floor and the selected Pico lacks the `move_y_floor` capability. | With the runner stopped, inspect the gantry Pico with `python3 refactor-movement/movement.py inspect --port auto` or use its explicit serial path. Build the sketch in `refactor-movement/gantry` using the deployed movement and homing settings, then flash with motor power off. Check that `CONFIG` reports `move_y_floor: true` before retrying. |
| Limit trip or lost home reference | The controller treats firmware-owned recovery and unsafe controller states as errors. The homing helper also raises on explicit HOME failure or timeout. | Wait for firmware recovery to complete and verify cleared switches, idle telemetry, and a valid home reference. Keep motion paused if recovery fails. |
| Return to center timeout | The runner raises after 10 seconds. | Keep diagnostics open with motion paused and report the final state and outstanding command. |
| Invalid model, workspace, or required firmware capability | Startup raises on incompatible settings, such as mismatched trained geometry, invalid workspace bounds, or missing homing safety capabilities. | Preserve the startup block and show the specific mismatch. |
| Goal-directed first MOVE | The runner passes `goal` and `arrival_speed` to a motion worker whose method accepts only a target. | The refactor passes the goal-directed arrival velocity through to the MOVE packet while respecting the trained motor-speed cap. |

The legacy paths are in `decision_making/hardware/run_policy.py`, `src/decision_making/hardware/controller.py`, and `gantry/home_pico.py`. `run_policy.py` and `gantry/` were removed; see [docs/ARCHIVE.md](../../docs/ARCHIVE.md). The [vision README](refactor-vision/README.md) details the standalone camera check's failure behavior.


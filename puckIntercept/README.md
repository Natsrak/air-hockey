# Puck interception on the Jetson Nano

Connection, paths and execution flow: [JETSON_LAYOUT.md](JETSON_LAYOUT.md).
Updated motion requires the shared GPIO-interrupt/HOME-only safety firmware;
see [../gantry/LIMIT_INTERRUPTS.md](../gantry/LIMIT_INTERRUPTS.md). Copying files
to the Jetson does not flash its Pico.

Tracking now defaults to 640×360 reduced JPEG decode while acquisition and
calibration remain full-field 1280×720 at 120 FPS. The trigger is 203.2 mm toward
the opponent beyond center. See [DOWNSAMPLING.md](DOWNSAMPLING.md) for experiments.

For repeated trials after one startup HOME/calibration, use
`bash puckIntercept/run_continuous.sh` on the Jetson; see [CONTINUOUS.md](CONTINUOUS.md).

Current powered single-intercept test: see [RUN_ONCE.md](RUN_ONCE.md).
The camera now captures full-frame 1280×720 native MJPEG at 120 FPS, matching
physicsStudy, and a successful MOVE ends the test after arrival.

For the local deployment mirror, transfer, dependency setup, and flashing the Pico
through the Jetson USB connection, see [DEPLOYMENT.md](DEPLOYMENT.md).

Run from the complete ECE459 checkout on the Nano. The USB camera and USB gantry controller both connect to the Nano. This uses the existing **Pico gantry firmware** in `gantry/`, which generates the DM542 motor pulses; the Nano performs vision and sends JSON commands over USB. A motor driver connected directly to Nano GPIO does not implement this serial interface.

Python 3.6+, NumPy, OpenCV, and pySerial are required (the Nano system packages `python3-numpy python3-opencv python3-serial` are suitable). No firmware changes are included. Use the configured switch-homing firmware and wiring already provided in `gantry/`.

From ECE459, first test the camera and predictions without opening a serial port:

```sh
python3 puckIntercept/intercept.py --source /dev/video0 --preview --seconds 60
```

Run with real homing, parking and interception:

```sh
python3 puckIntercept/intercept.py --execute --port /dev/ttyACM0 --source /dev/video0 --preview --seconds 120
```

Omit `--preview` for headless operation. Prefer stable `/dev/serial/by-id/…` and `/dev/v4l/by-id/…` paths. `--config` accepts the existing puckTracking diagnostics settings for camera mode and HSV thresholds. Keep other camera and serial applications closed.

Startup performs `gantry/home_pico.py`'s switch homing while the camera opens and automatically detects all five blue dots. It requires five consistent solutions (within 3 mm) and a center residual under 10 mm. Calibration times out after 60 seconds; homing retains the script's bounded firmware phases and host timeout. The startup snapshot is saved to `puckIntercept/last_calibration.json`. Each run recalibrates. Keep the puck still and all five landmarks visible during startup. The origin is the upper-left inner playing-surface corner; X runs down the width, Y runs toward the opponent, and the robot defends the **left** of the image, matching the current puckTracking measurements. The calibrated table frame and gantry frame are assumed identical, as in the existing identity table-to-gantry adapter.

After both startup operations succeed, the program reads the actual firmware workspace and motor limits, verifies the entire defensive segment is inside that workspace, and parks at the midpoint. Startup homing and the approach to this line necessarily occur away from the defensive line. Interception holds Y=207.645 mm and uses the complete measured firmware X range, currently 59.864–603.076 mm. The blue dots determine the line and initial parking midpoint; they do not constrain interception X. Firmware bounds constrain the **paddle center**. A normal shutdown requests STOP.

A short least-squares velocity window (or the two observations straddling the crossing) triggers immediately on the first observed defensive-side frame when a continuously observed puck crosses Y=674.37 mm toward defense. It predicts the straight-line crossing X and absolute monotonic arrival time. Lost/ambiguous detections, nonmonotonic timestamps, or observation gaps over 120 ms clear the velocity history. Red candidates within 100 mm of the defensive line are excluded so the parked red paddle is not selected. This first test freezes the prediction at center-line crossing; it does not chase subsequent estimates.

For each shot the host checks the rest-to-rest cubic velocity and acceleration requirements in CoreXY motor coordinates (A=X+Y, B=X−Y), using the current `CONFIG` limits. It sends a zero-arrival-speed `MOVE` with `t_ms` set to the minimum feasible rest-to-rest cubic duration plus a 10 ms planning margin, then holds for the puck. The firmware plans the final trajectory and independently enforces all limits. The move is not stretched to fill the puck arrival deadline. After homing, before parking, it applies and verifies v=1.5 (1,500 mm/s) and 11,000 mm/s² via LIMITS for parking and interception. It never declares a position with SET_POS. The target deadline includes a configurable conservative 50 ms allowance (`--latency-ms`) for camera/USB/command delay. Frame times are host receipt times, not sensor exposure timestamps: measure this allowance on the Nano before relying on timing accuracy.

JSON output reports `predicted` in dry run, `move_accepted`, `outside_workspace`, or `unreachable_in_time`. Out-of-workspace crossings are reported with a clamped target but no move is sent. Impossible deadlines are skipped. No side-wall rebounds, friction, collision radius compensation, or return-to-center motion are modeled. After a shot the paddle stays where it arrived. Firmware rejection, lost homing, fault, limit input, camera reconnection or resolution change aborts the session and requests STOP. Camera native calls can block; this is not a hardware watchdog. Controller position is a step-count estimate rather than camera-measured paddle feedback.

Validation without hardware:

```sh
python3 -m unittest puckIntercept.test_predictor
```

Hardware homing direction, camera orientation, frame latency, and successful physical interception must be verified on the Nano. Existing provisional gantry speed/clearance measurements retain their limitations.

Cartesian acceleration defaults are X=11,000 mm/s² and Y=7,000 mm/s². Startup verifies these settings, and arrival-time prediction checks them alongside the motor limits.

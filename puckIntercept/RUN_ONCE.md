# One interception on the Jetson

The Jetson and Pico are deployed and firmware CONFIG has been verified. The camera uses the same full-frame 1280×720 MJPEG, 120 FPS mode as physicsStudy. Native packet capture measured approximately 120 FPS on this Jetson. Automatic five-dot calibration has passed at this resolution. The latest-packet capture thread runs separately from JPEG decoding and puck tracking; vision processes only the newest packet and may run below 120 FPS. Frames are neither cropped nor resized before detection.

Keep the puck stationary and the five blue dots visible during startup. Connect motor power, keep the paddle travel clear, and in the Jetson terminal run:

```sh
cd ~/air-hockey-intercept
bash puckIntercept/run_once.sh
```

This actually requests switch homing and camera calibration, then parks the paddle at the defensive-dot midpoint. Wait for:

```text
PADDLE HOMED AND PARKED
READY: slide one puck from the opponent half toward the defensive dots
```

Slide the puck from the opponent half across center toward the defensive line. The program estimates velocity on the first observed frame at or beyond the center line, using the straddling observations and any existing short history; it does not wait for additional post-crossing frames. It sends one reachable near-fastest MOVE under the current motor limits (with a 10 ms planning margin), waits for DONE and verifies the stopped position, holds until the predicted puck arrival, then exits. It no longer stretches the paddle move across the entire puck arrival time. JSON reports observation age, remaining puck time and planned paddle move time in milliseconds. The paddle stays at its interception target. This confirms completion of the commanded move, not physical contact with the puck. Impossible deadlines and targets outside the firmware workspace print a reason and leave the test armed for another attempt. Start with a slower slide: the parking/interception limits are 1,500 mm/s and 11,000 mm/s², so fast pucks can be unreachable.

The run is headless by default. On a Jetson desktop, `bash puckIntercept/run_once.sh --preview` adds a preview. Ctrl+C requests STOP; the two-minute shot window begins after startup. Do not run a camera recorder or serial monitor at the same time. Do not reflash with motor power on.

ModemManager is stopped for this hardware session. If you reboot before installing the prepared Pico-specific udev rule, run `sudo systemctl stop ModemManager` before the test. To install the persistent rule, run `sudo -v` followed by `bash puckIntercept/setup_jetson.sh` in the Jetson terminal, then reconnect the Pico with motor power off. No reboot or persistent-rule installation is needed to run the current session.

Powered homing and physical interception remain to be tested. This command is the first powered trial of this interception runner.

## Workspace and repeated trial checks

The defensive dots define Y=207.645 mm and the initial parking midpoint only. Interception may use the full measured firmware X workspace, currently 59.864–603.076 mm. `outside_workspace` means the predicted puck crossing exceeds that travel. The target is clipped for reporting, but no out-of-workspace shot is commanded.

Unsolicited serial streaming is disabled before HOME so STATE queries cannot consume streamed snapshots. Transient moving reports are refreshed for up to 200 ms. Persistent unexpected movement or faults abort with the full controller state and request STOP rather than silently labelling future trials busy. Skipped shots do not carry a motion flag into a later trial. Successful interception still ends this single-intercept runner.

Crossing estimation uses the first defensive-side observation and the existing short history, with a two-observation fallback. A new trial must first be observed at least 5 mm into the opponent half; small center-line jitter cannot trigger repeated commands. Observation gaps over 120 ms or invalid detections reset history. Apparent speeds above 5,000 mm/s, fitted approach speed below 40 mm/s, or maximum regression residual above 8 mm reject the estimate. JSON includes sample count and maximum fit residual. These are initial test thresholds, not calibrated measurement uncertainty.

Cartesian acceleration defaults are X=11,000 mm/s² and Y=7,000 mm/s². Startup verifies these settings, and arrival-time prediction checks them alongside the motor limits.

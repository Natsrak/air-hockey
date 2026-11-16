# Continuous interception trials

On the Jetson, with the motor supply on and travel clear:

```sh
cd ~/air-hockey-intercept
bash puckIntercept/run_continuous.sh
```

Startup homes once, automatically calibrates once at full-frame 1280×720 MJPEG/120 FPS, and parks at the defensive-line midpoint. Wait for READY, then slide a puck across center from the opponent half. After an accepted move it waits for DONE, verifies the stopped position, holds through the predicted puck arrival, clears the old velocity history, and prints READY FOR NEXT TRIAL. Return the puck to the opponent half before the next slide. No HOME or SET_POS occurs between trials.

The paddle remains at its previous intercept position, so the next move uses its freshly queried actual starting position. It does not automatically return to center. The X range remains the full firmware workspace. Rejected shots stay armed for a fresh approach. JSON includes a trial_id for each crossing prediction; completion messages include a completed count. Real faults or unexpected persistent movement stop the test; homing reference is never ignored or fabricated.

Runs until Ctrl+C by default. Ctrl+C requests STOP and releases serial/camera resources. Use `--seconds 600` to stop after ten minutes after startup, or `--preview` on a Jetson desktop. Restarting the script still performs startup homing/calibration. For the earlier single-interception behavior, use `bash puckIntercept/run_once.sh`.

## Parking and interception speed

The runner sets and verifies protocol v=1.5 (1,500 mm/s) and acceleration 11,000 mm/s² after homing, before parking. Both parking and interception use these motor limits. Homing seek/latch/backoff speeds are unchanged. Gantry/config.h hard caps remain 2,500 mm/s and 40,000 mm/s². Flags --max-speed-mm-s and --max-accel-mm-s2 allow explicit overrides within those caps. These are maximum speeds; short moves may not reach the cap at the configured acceleration.

## Downsampling and earlier velocity measurement

Current default tracking is 640×360 (full field of view) with 1280×720 MJPEG/120 FPS acquisition and full-resolution calibration. The velocity trigger is now Y=877.570 mm, 203.2 mm toward the opponent from the old center trigger. Start the puck beyond this line for every trial. Use --downsample 1, 2 or 4 to compare. See DOWNSAMPLING.md for measured timings and accuracy limitations.

## Limit interruption update

The runner now requires CONFIG confirmation of interrupt-protected, home-only recovery firmware. On a limit trip it aborts the host trial and lets the Pico home once; it never resumes the shot or automatically parks after recovery. Startup parking still occurs for a normal new session. Updated images are in firmware/; copying Python files alone does not change the Pico. See gantry/LIMIT_INTERRUPTS.md.

Cartesian acceleration defaults are X=11,000 mm/s² and Y=7,000 mm/s². Startup verifies these settings, and arrival-time prediction checks them alongside the motor limits.

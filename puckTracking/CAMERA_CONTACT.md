# One camera-selected contact test

Close other camera apps and the serial monitor. Camera pose/calibration and physical motor initialization must remain valid. Each run sends SET_POS using the configured start X=348.05 mm, Y=342.9 mm. Physically place the stopped paddle center there before EVERY run; this does not discover its actual position. Run from ECE459:

```sh
puckTracking/.venv/bin/python puckTracking/camera_contact.py --port /dev/cu.usbmodem112401
```

Opening requires a stopped fault-free controller, declares the configured physical start, verifies initialized STATE and sets per-motor limits to the user-tested 1500 mm/s and 5000 mm/s². No paddle click or paddle tracking is used. Exactly one accepted red puck candidate is required; an additional accepted red paddle can cause ambiguity. Keep the puck stationary. Press p to preview the puck-center destination (magenta circle); inspect the printed coordinates and ensure the entire approach is clear. Enter commands one rest-arrival move to the detected puck center using a fresh observation, then exits after DONE. q exits without movement before Enter. No host displacement cap is imposed; target workspace checks and firmware trajectory validation still apply. Preview and submission print the controller start, target, and signed X/Y displacement. No repeated shots, host trajectory planning, homing, or camera-based paddle-center feedback. The initial-behind-contact restriction is disabled for this rest-arrival live test.

Puck movement exceeding 3 mm since preview, ambiguous detection, stale observations, changed controller position/limits, and controller faults block sending. Motor position/arrival remain step-count estimates. The serial wait blocks the preview during movement; use the hardware power switch for unexpected movement. Errors after submitting a MOVE request STOP. Limits persist until reset or changed. The calibrated playing plane and workspace remain assumed, not independently measured by this script.

At 50 mm/s, a roughly 114 mm diagonal was rejected with no_solution: the automatic C++ duration search samples up to approximately 4.14 seconds, skipping a feasible 4.5-second solution before its nominal 5-second cap. The camera test now uses 100 mm/s at unchanged 300 mm/s² acceleration. Firmware is unchanged. Regression: compile planner_contact_regression.cpp with ../gantry/trajectory.cpp.

Live target mode is now puck_center: the paddle-center destination equals the detected puck-center coordinates, without subtracting puck or paddle radius. The paddle can contact and push the puck before reaching that location. The shared dry-run contact geometry still uses radius offset; its behavior is unchanged.

The earlier 50/100 mm/s settings discussed above were superseded by the user-tested v_mm_ms=1.5 and a_mm_ms2=0.005. Long diagonals at 100 mm/s can exceed the automatic planner search horizon. Rest arrival remains zero, and no host distance cap is added.

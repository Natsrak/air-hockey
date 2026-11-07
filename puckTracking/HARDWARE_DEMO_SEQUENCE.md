# Rewiring check, homing, camera calibration, stationary puck test

These are instructions for a future hardware session. No commands were run against hardware while preparing these files. Firmware integration has not yet been compiled or hardware-tested.

## 1. CoreXY bench demo

Motor power OFF during upload; close other serial monitors. From ECE459, find the current USB port:

```sh
puckTracking/.venv/bin/python -m serial.tools.list_ports
export PATH="/Applications/Arduino IDE.app/Contents/Resources/app/lib/backend/resources:$PATH"
puckTracking/.venv/bin/python upload.py corexy_pico -p YOUR_PICO_PORT -m
```

The uploader selects Pico W + FreeRTOS for this demo. If needed install FastAccelStepper with arduino-cli lib install FastAccelStepper. This replaces gantry firmware. It is the original text demo and does NOT read the new six-switch JSON configuration. Its switch definitions are still the older bench definitions; do not use it to test new limit protection or home against physical endpoints.

Once upload finishes, turn motor power ON. Set these limits before any move (the sketch currently boots with higher defaults):

```text
v 0.01
a 0.0001
p
x 5
```

Enter commands separately. v is mm/ms, a is mm/ms²: 10 mm/s and 100 mm/s². x/y are relative moves; g x y is absolute in the demo's own startup coordinate frame. p reports step-count position. After observing the first move, y 5 tests the other axis. Use x -5 or y -5 individually to return, only once directions are confirmed. Expected camera-frame +X down, +Y right. Any input during movement requests stop. Keep the power switch accessible. Stay central; original demo software limits are relative to its startup reference, not calibrated table coordinates.

## 2. Slow switch homing

Complete gantry/homing_settings.json, including GP0 rewiring and required bounds. Homing speeds are explicitly separate from normal MOVE limits:

- seek: 20 mm/s
- latch: 2 mm/s
- release/clear: 10 mm/s

The generator rejects speeds above 20 mm/s. The sequence stops on raw switch contact and debounces while stationary. For paired Y endpoints, the current use_first_pressed_reference policy accepts either switch and applies the existing shared measurement. That measurement was taken with both pressed, so first-switch position differences remain an approximation. It does not push farther to reach the other switch.

Validate and generate the reviewed header, then with motor power OFF upload gantry (these are future commands):

```sh
puckTracking/.venv/bin/python gantry/validate_homing.py
puckTracking/.venv/bin/python gantry/generate_homing_config.py
puckTracking/.venv/bin/python upload.py gantry -p YOUR_PICO_PORT
```

Inspect switch inputs individually with motor power OFF. Confirm that all NC inputs read unpressed normally and pressed when actuated; disabled inputs are not valid electrical tests:

```sh
puckTracking/.venv/bin/python gantry/home_pico.py --port YOUR_PICO_PORT
```

After wiring/mechanical checks, turn motor power ON and explicitly request homing:

```sh
puckTracking/.venv/bin/python gantry/home_pico.py --port YOUR_PICO_PORT --home
```

Successful STATE must have homed=true, moving=false and position_source=switch_homing. Do not unplug/reset the Pico or manually move the paddle afterward. Step-count position is not encoder feedback. README details are in gantry/HOMING.md.

## 3. Automatic camera calibration

Connect/reseat the Arducam and close other camera apps. No motor port is opened by calibration:

```sh
puckTracking/.venv/bin/python puckTracking/auto_calibrate.py
```

SPACE detects five large blue circles. Review every label, axes, magenta table boundary, and center residual. ENTER saves configs/table_calibration.json plus raw/annotated reference images. Uses configs/rink_measurements.json; X down/Y right, origin upper-left, mm. Keep camera pose and capture geometry fixed after calibration. If the camera has no frames, unplug/reconnect its USB cable as in the previously successful recovery. Older calibrate.py remains available unchanged.

## 4. Stationary puck test after successful homing

Close camera previews and serial monitors, leave Pico powered and referenced. Put the puck in the clear safe workspace and keep it stationary:

```sh
puckTracking/.venv/bin/python puckTracking/stationary_puck_test.py --port YOUR_PICO_PORT
```

This entry point reuses the camera_contact.py vision loop but never sends SET_POS or HOME. It requires position_source=switch_homing, uses controller STATE as its start, reads measured normal workspace from CONFIG, and preserves normal motor speed/acceleration limits. Recalibration data supplies table bounds when available. It does not use the configured hardcoded start or track/click the paddle. Cyan cross is where current motor coordinates project into the image (not a measured paddle center); magenta circle is the puck-center target. If cyan disagrees with the actual paddle, do not send a move: reference/frame mapping needs correction.

Press p to refresh start and preview one target. Inspect printed start/target/signed displacement and ensure the approach is clear. Enter sends one fresh puck-center target in meters through the team's SerialGantry; gantry converts/plans in mm and performs movement. Exactly one accepted red candidate is required. No host trajectory or arbitrary displacement cap is added. A moving puck, ambiguous detection, stale frame, changed state/limits/workspace, incomplete homing, limit/fault, or out-of-workspace target blocks submission. q exits before movement. Preview pauses while waiting for DONE; hardware power cut remains available. Errors after submission request STOP.

Arrival speed is zero, as in the previous test: the paddle moves to the puck's observed center and can push it before stopping. This tests stationary contact, not a tuned strike or moving-puck interception. The displayed target is refreshed on Enter only within 3 mm of the preview. No repeated automatic shots. Subsequent runs reuse the updated motor position, without manually resetting the paddle.

The older camera_contact.py entry point still offers its original manual known-start workflow. Use stationary_puck_test.py for the homed workflow so it does not overwrite the reference.

## Validation status

Sources and regression cases were prepared without compiling, uploading, opening devices, or running new tests in this session. Run offline validation and firmware compilation later before powered homing. Test sources include puckTracking/test_stationary_puck.py, gantry/test/test_homing_settings.py, and gantry/test/test_homing.cpp.

## Defensive ready position

After successful homing, the host home_pico.py --home now automatically runs one parking move between defensive dots: X=330.2 mm, Y=207.645 mm. Add --no-park to home only. The firmware's bare HOME does not automatically park. With an existing valid switch-homed reference, run puckTracking/.venv/bin/python puckTracking/park_paddle.py --port YOUR_PICO_PORT without rehoming. Then run stationary_puck_test.py as before. No firmware reupload is needed for this host-side change.

# Shared safety-engine demo

The current demo is a text frontend to the same interrupt-protected engine as gantry. It requires the normal `rp2040:rp2040:rpipicow` runtime and ArduinoJson, not FreeRTOS/FastAccelStepper. Build via `python3 puckIntercept/deploy.py build --firmware corexy_pico` or upload.py; canonical motion sources are staged automatically. The thin demo .ino is not a standalone Arduino IDE sketch.

After deployment, stop all host tests/monitors and turn motor power OFF. Keep Pico USB attached to the Jetson:

```sh
cd ~/air-hockey-intercept
sudo -v
python3 puckIntercept/jetson_runtime.py flash --firmware corexy_pico --port auto --motor-power-off --sudo-mount
```

If copying succeeds but USB verification fails, reconnect USB without BOOTSEL while motor power remains off, then run:

```sh
python3 puckIntercept/jetson_runtime.py verify --firmware corexy_pico --port auto
```

After firmware verification, clear the travel path, turn motor power on, and open:

```sh
python3 -m serial.tools.miniterm /dev/ttyACM0 115200 --eol LF
```

The updated demo requires true homing before motion. Send `h`, wait for DONE, then send `z` to set the display origin. `z` no longer declares a physical position or substitutes for homing. A short test, one command at a time, is:

```text
h
z
v 1.5
ax 0.007
ay 0.004
x 10
x -10
y 10
y -10
```

All six switches are enabled with the same GPIO map as gantry. Any normal-motion switch press immediately interrupts both STEP outputs, cancels the current move and square/diagonal queue, and attempts HOME once. There is no automatic park or resumption. Expected homing edges stop immediately and debounce while stopped. A homing failure remains stopped. `s` or STOP explicitly aborts recovery. Demo movement obeys the configured physical workspace bounds. There is no origin-relative travel restriction; `z` only changes displayed coordinates. See gantry/LIMIT_INTERRUPTS.md for recovery details and test limitations.

Ctrl+] exits miniterm. To restore interception, turn motor power OFF again and select `--firmware gantry` in the flash/verify commands. Then turn power on and run `bash puckIntercept/run_continuous.sh`. Normal interception startup explicitly parks after successful homing/calibration; limit-triggered recovery itself only homes.

Use `ax <value>` and `ay <value>` while stopped to set independent Cartesian acceleration limits in mm/ms², each greater than zero and at most 0.01 (10000 mm/s²). Both default to 0.005 at boot; settings are not persistent. Accepted replies and JSON CONFIG report both limits. JSON LIMITS accepts `ax_mm_ms2` and `ay_mm_ms2`. `a` still sets the separate motor acceleration ceiling; its demo default is 0.02 so both axes can reach 0.01 together. A lower motor ceiling can further restrict axis acceleration. Homing settings are separate. Commands received during motion stop the move; resend the setting after stopping.

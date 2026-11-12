# Standalone six-switch check

Keep motor-driver power OFF. This input-only sketch replaces the current Pico firmware. It holds motor signals as inputs with a weak LOW bias; it does not generate STEP/DIR pulses or run homing. NC contacts to GND read LOW normally, HIGH when pressed/open/disconnected.

The pin list is generated from gantry/homing_settings.json by generate_switch_check.py. upload.py regenerates it automatically before compiling. No separate hand-edited switch list should be maintained here.

Current assignments: top_left GP17; top_right GP13; bottom_left GP10; bottom_right GP12; top_middle GP16; bottom_middle GP11. These are GP numbers, not physical header pins. Motor outputs remain GP2-GP5.

On the Mac, with the Pico attached and serial monitors closed:

```sh
cd ~/ECE459
export PATH="/Applications/Arduino IDE.app/Contents/Resources/app/lib/backend/resources:$PATH"
puckTracking/.venv/bin/python upload.py gantry/limit_switch_check --port /dev/cu.usbmodem101
puckTracking/.venv/bin/python -m serial.tools.miniterm /dev/cu.usbmodem101 115200 --eol LF
```

The test image has already been flashed for the current remap; opening miniterm alone is sufficient unless settings change again. It prints states on connect and on every debounced change. Type ? or p to list all. Ctrl+] exits miniterm. Verify only the intended physical switch name changes on each press/release, and all inputs return to released/closed.

Optional guided test: `puckTracking/.venv/bin/python gantry/check_switches.py --port /dev/cu.usbmodem101`. It verifies the firmware/settings digest and requires press/release of each switch in sequence. Do not run the guided test and miniterm simultaneously.

After the physical check, restore the intended gantry or demo motion image before running any trial. The Jetson's settings and compiled motion images must also be updated; changing JSON alone does not update a flashed Pico.

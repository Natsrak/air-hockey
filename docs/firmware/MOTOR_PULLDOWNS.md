# GP2-GP5 firmware pull-downs and repeat tests

Current safety behavior is documented in [LIMIT_INTERRUPTS.md](LIMIT_INTERRUPTS.md). Both active Pico images now share GPIO-interrupt stopping and one HOME-only recovery attempt; homing is 30/3/15 mm/s. `home_pico.py --home` defaults to home only; add `--park` explicitly. Earlier disabled-switch, old-pin, old-speed and automatic-parking notes below are historical and superseded by that guide and homing_settings.json. New firmware must be flashed before these protections apply.

These are GPIO identifiers, not physical header pins. GP2 A STEP, GP3 A DIR, GP4 B STEP, GP5 B DIR.

- gantry/motion.cpp enables gpio_pull_down for STEP/DIR, preloads LOW, then enables each output. CONFIG reports motor_pulldowns=true only if all four pad pull-down bits are set.
- corexy_pico starts each line LOW with a pull-down, then reapplies the pull-down after FastAccelStepper/PIO setup without changing GPIO function or pin direction after PIO ownership.
- limit_switch_check keeps GP2-GP5 as INPUT_PULLDOWN while reading the six NC switches using their separate INPUT_PULLUP settings. It generates no motor pulses.

Internal pulls act after firmware executes and are weak pad biases, not the active drive level during motor steps. They do not replace external pull-downs during power-up, reset, firmware upload, or before setup. Keep physical resistors installed. Motor power OFF during every firmware upload. Do not remove resistors based solely on this change.

## Repeat sequence

Close existing serial/camera apps as appropriate. From ECE459:

```sh
export PATH="/Applications/Arduino IDE.app/Contents/Resources/app/lib/backend/resources:$PATH"
puckTracking/.venv/bin/python -m serial.tools.list_ports
```

Substitute the current Pico port for YOUR_PICO_PORT. Each upload replaces the previous sketch.

1. Motor power OFF, upload switch check:

```sh
puckTracking/.venv/bin/python upload.py gantry/limit_switch_check -p YOUR_PICO_PORT -m
```

Press/release each of the six switches. ? prints all states. Ctrl+C closes the monitor.

2. Motor power OFF, upload corexy_pico:

```sh
puckTracking/.venv/bin/python upload.py corexy_pico -p YOUR_PICO_PORT -m
```

Center the paddle with motor power OFF first. Turn motor power ON after upload, then set v 0.01 and a 0.0001 before moving. Test x 5, y 5, x -5, y -5 individually. Confirm directions. This bench sketch still uses its older disabled switch definitions and does not implement six-switch homing protection. Ctrl+C closes monitor.

3. Motor power OFF, upload gantry:

```sh
puckTracking/.venv/bin/python upload.py gantry -p YOUR_PICO_PORT -m
```

Send {"cmd":"CONFIG"} and verify motor_pulldowns=true. {"cmd":"STREAM","hz":0} stops status scrolling. Close the monitor. Verify inputs with home_pico.py --port YOUR_PICO_PORT (no --home). Turn motor power ON, then run:

```sh
puckTracking/.venv/bin/python gantry/home_pico.py --port YOUR_PICO_PORT --home
```

It homes at current 20/2/10 mm/s seek/latch/backoff and parks between defensive dots. Do not move the paddle or reset Pico afterward.

4. If camera pose/mode changed, rerun auto_calibrate.py and save with Enter. Then stationary_puck_test.py --port YOUR_PICO_PORT uses the homed position without SET_POS. p previews; Enter sends one puck-center move. No powered tests or uploads were executed while preparing these changes.

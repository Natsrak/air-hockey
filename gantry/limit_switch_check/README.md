# Standalone six-switch check

Keep motor-driver power OFF. Uploading replaces the current Pico sketch. This sketch only reads switch GPIOs with INPUT_PULLUP; no motor STEP/DIR generation or motion code is included. NC contacts wired to ground read LOW normally and HIGH when pressed/open/disconnected. It prints all states when the USB monitor connects, then every debounced change. Send ? or p to list all again.

From ECE459, with serial monitors closed:

```sh
export PATH="/Applications/Arduino IDE.app/Contents/Resources/app/lib/backend/resources:$PATH"
puckTracking/.venv/bin/python -m serial.tools.list_ports
puckTracking/.venv/bin/python upload.py gantry/limit_switch_check -p YOUR_PICO_PORT -m
```

Pins copied from the current homing_settings.json: top_left GP21; top_right GP20; bottom_left GP7; bottom_right GP15; top_middle GP22; bottom_middle GP6. Press/release each one and verify only the correct name changes. GP6/GP7 were previously reserved for future encoders; this diagnostic follows the user-edited switch map and does not resolve that reservation in the homing validator. No GPIO reassignment is performed. Update this sketch if the wiring/settings change later. Pins are GP identifiers, not physical header numbers. No homing or gantry firmware was uploaded while preparing this sketch.

After testing, upload the intended motor/homing firmware separately; this sketch cannot move motors.

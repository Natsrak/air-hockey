# Homing

Run from `refactor/` to read Pico CONFIG and raw switch states.

```sh
python3 refactor-homing/homing.py
```

Add `--execute` to explicitly request HOME. The command verifies cleared switches and the final idle, switch-homed coordinates. The paddle stays in the home corner. Edit `settings.json` for the HOME timeout and optional expected firmware homing digest. The serial port is configured in movement JSON. Firmware switch mapping, homing phase limits, and homing debounce live in `refactor-movement/gantry/homing_settings.json` and take effect after rebuilding.

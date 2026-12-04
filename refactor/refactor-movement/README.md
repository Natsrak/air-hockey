# Movement and Pico firmware

Run from `refactor/` to read and verify the current Pico CONFIG.

```sh
python3 refactor-movement/movement.py inspect
```

For troubleshooting, `move --xy-mm X Y` requests one bounded move from a verified idle, switch-homed state. It checks acknowledgement, completion, and final position. `stop` requests STOP, checks its acknowledgement, and waits for idle. An explicit STOP can cancel firmware homing. Keep serial ownership with one command at a time.

Edit `settings.json` for the serial connection, watchdog, timeouts, board, and `limit_debounce_us`. `movement.py build` regenerates both firmware headers from JSON, compiles the `gantry/` sketch, and creates `build/gantry.ino.uf2`. The separate homing debounce remains in `gantry/homing_settings.json`. On the Jetson, `movement.py flash --motor-power-off` builds and flashes over USB. Add `--uf2 PATH` to use an image prepared on another machine. See the [pipeline README](../README.md) for the sync-and-flash command.

The interception launcher detects a single Pico USB serial device automatically. If multiple Picos are connected, select the gantry Pico using its `/dev/serial/by-id/` path. Linux can assign a different `ttyACM` number after a disconnect. The host waits up to `usb_reconnect_timeout_s` for the port at startup and for the same device after a lost connection. If a USB reset cleared the home reference, the interception runner can HOME automatically once it has verified the reconnected Pico and confirmed it is idle.

To disable the bottom-right Y-max switch on GP12, set `installed` to `false` in the `bottom_right` entry of `gantry/homing_settings.json` and remove `bottom_right` from `endpoint_groups.y_max`. Keep `top_right` (GP13) installed and in that group. Rebuild the UF2 with the updated settings and use the matching JSON when flashing and verifying the image with motor power off.

At the start of HOME, the Pico releases held switches one axis at a time before seeking the X and Y references. During HOME, the Pico stops step pulses immediately on a switch edge. An unexpected input must stay clear for the configured `unexpected_seek_glitch_ms` interval (5 ms by default) before motion resumes. Each resolved burst prints a `PICO HOMING` warning with the axis, phase, and switch names. Qualification lasts at most twice the interval without resetting the homing phase deadline. Persistent contacts, conflicting endpoints, and exhausted travel or time bounds still fail HOME. Set the interval to 0 to disable transient recovery. Rebuild and flash to apply changes.

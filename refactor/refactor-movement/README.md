# Movement and Pico firmware

Run from `refactor/` to read and verify the current Pico CONFIG.

```sh
python3 refactor-movement/movement.py inspect
```

For troubleshooting, `move --xy-mm X Y` requests one bounded move from a verified idle, switch-homed state. It checks acknowledgement, completion, and final position. `stop` requests STOP, checks its acknowledgement, and waits for idle. An explicit STOP can cancel firmware homing. Keep serial ownership with one command at a time.

Edit `settings.json` for the serial connection, watchdog, timeouts, board, and `limit_debounce_us`. `movement.py build` regenerates both firmware headers from JSON, compiles the `gantry/` sketch, and creates `build/gantry.ino.uf2`. The separate homing debounce remains in `gantry/homing_settings.json`. On the Jetson, `movement.py flash --motor-power-off` builds and flashes over USB. Add `--uf2 PATH` to use an image prepared on another machine. See the [pipeline README](../README.md) for the sync-and-flash command.

The interception launcher detects a single Pico USB serial device automatically. If multiple Picos are connected, select the gantry Pico using its `/dev/serial/by-id/` path. Linux can assign a different `ttyACM` number after a disconnect. The host waits up to `usb_reconnect_timeout_s` for the port at startup and for the same device after a lost connection. If a USB reset cleared the home reference, restart the runner to perform its normal HOME sequence.

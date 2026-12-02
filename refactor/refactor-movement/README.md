# Movement and Pico firmware

Run from `refactor/` to read and verify the current Pico CONFIG.

```sh
python3 refactor-movement/movement.py inspect
```

For troubleshooting, `move --xy-mm X Y` requests one bounded move from a verified idle, switch-homed state. It checks acknowledgement, completion, and final position. `stop` requests STOP, checks its acknowledgement, and waits for idle. An explicit STOP can cancel firmware homing. Keep serial ownership with one command at a time.

Edit `settings.json` for the serial connection, watchdog, timeouts, board, and `limit_debounce_us`. `movement.py build` regenerates both firmware headers from JSON, compiles the `gantry/` sketch, and creates `build/gantry.ino.uf2`. The separate homing debounce remains in `gantry/homing_settings.json`. On the Jetson, `movement.py flash --motor-power-off` builds and flashes over USB. Add `--uf2 PATH` to use an image prepared on another machine. See the [pipeline README](../README.md) for the sync-and-flash command.

The interception launcher detects a single Pico USB serial device automatically. If multiple Picos are connected, select the gantry Pico using its `/dev/serial/by-id/` path. Linux can assign a different `ttyACM` number after a disconnect. The host waits up to `usb_reconnect_timeout_s` for the port at startup and for the same device after a lost connection. If a USB reset cleared the home reference, the interception runner can HOME automatically once it has verified the reconnected Pico and confirmed it is idle.

To disable the bottom-right Y-max switch on GP12, set `installed` to `false` in the `bottom_right` entry of `gantry/homing_settings.json` and remove `bottom_right` from `endpoint_groups.y_max`. Keep `top_right` (GP13) installed and in that group. Rebuild the UF2 with the updated settings and use the matching JSON when flashing and verifying the image with motor power off.

The Pico build setting `unexpected_seek_glitch_ms` in `gantry/homing_settings.json` sets the clear interval after one unexpected edge burst during HOME seek. The bundled value is 5 ms. The Pico stops step pulses immediately and waits at most twice that interval. With `allow_single_input_seek_chatter` enabled, another edge from the same single input restarts the clear interval while pulses remain stopped. It does not extend the overall deadline. An edge on another input during qualification, including the intended reference switch, fails HOME. The tolerance is used at most once per HOME. Persistent inputs, a second event after motion resumes, and faults during other homing phases still abort. Set the interval to 0 to disable this tolerance. Rebuild and flash to apply either setting.

# Movement and Pico firmware

Run from `refactor/` (`~/refactor` on the Jetson, `src/refactor/` in this repo) to read and verify the current Pico CONFIG. On a laptop with the venv active, use `python` instead of `python3`.

```sh
python3 refactor-movement/movement.py inspect
```

For troubleshooting, `move --xy-mm X Y` requests one bounded move from a verified idle, switch-homed state. It checks acknowledgement, completion, and final position. `stop` requests STOP, checks its acknowledgement, and waits for idle. An explicit STOP can cancel firmware homing. Keep serial ownership with one command at a time.

Edit `settings.json` for the serial connection, watchdog, timeouts, board, and `limit_debounce_us`. `movement.py build` regenerates both firmware headers from JSON, compiles the `gantry/` sketch, and creates `build/gantry.ino.uf2`. The separate homing debounce remains in `gantry/homing_settings.json`. The repository's `settings.json` holds the project table's commissioned values (`limit_debounce_us` 5000 and the scoreboard cutoffs below), so an image built from it is ready to play. `arduino-cli` is not installed on the Jetson: build on a laptop, then flash on the Jetson with `movement.py flash --motor-power-off --uf2 PATH`, or flash from the laptop with the Pico plugged in there. See the [pipeline README](../README.md) for the sync-and-flash command.

The interception launcher detects a single Pico USB serial device automatically. If multiple Picos are connected, select the gantry Pico using its `/dev/serial/by-id/` path. Linux can assign a different `ttyACM` number after a disconnect. The host waits up to `usb_reconnect_timeout_s` for the port at startup and for the same device after a lost connection. If a USB reset cleared the home reference, the interception runner can HOME automatically once it has verified the reconnected Pico and confirmed it is idle.

To disable the bottom-right Y-max switch on GP12, set `installed` to `false` in the `bottom_right` entry of `gantry/homing_settings.json` and remove `bottom_right` from `endpoint_groups.y_max`. Keep `top_right` (GP13) installed and in that group. Rebuild the UF2 with the updated settings and use the matching JSON when flashing and verifying the image with motor power off.

At the start of HOME, the Pico releases held switches one axis at a time before seeking the X and Y references. During HOME, the Pico stops step pulses immediately on a switch edge. An unexpected input must stay clear for the configured `unexpected_seek_glitch_ms` interval (5 ms by default) before motion resumes. Each resolved burst prints a `PICO HOMING` warning with the axis, phase, and switch names. Qualification lasts at most twice the interval without resetting the homing phase deadline. Persistent contacts, conflicting endpoints, and exhausted travel or time bounds still fail HOME. Set the interval to 0 to disable transient recovery. Rebuild and flash to apply changes.

## Commission the scoreboard

Use the gantry Pico and the teammate-verified wiring. J15 provides 3.3 V at the scoreboard, GP18 is RESET, GP19 is POWER, GP26 credits Robot, and GP27 credits Opponent. With motor power off, verify the J15 wiring and flash a diagnostic build with `scoreboard_power_adc` set to `null` for that build only. Both button lines stay in input mode in this build.

Stop the launcher before using the read-only diagnostic. Take readings with the scoreboard off, on with both beams clear, and on with each beam held blocked. On the Jetson (Linux), from `~/refactor`:

```sh
python3 refactor-movement/movement.py scoreboard --port auto
```

Set `scoreboard_power_adc` in `settings.json` to an object with four measured 12-bit ADC cutoffs. Use `robot_off_edge` and `robot_on_edge` for GP26, and `opponent_off_edge` and `opponent_on_edge` for GP27. Each edge is the boundary nearest the gap between the two states. On a scoreboard that reads higher while off, the off edge is a minimum and the on edge is a maximum. Leave margin around the observed readings, including blocked beams. Keep the feature disabled if the readings overlap. The Pico requires both channels to agree for 100 ms before treating the power reading as stable.

On the project table, both standby readings were about 4,000 counts, clear readings were 214–254, and blocked readings briefly reached 837–846. The commissioned table uses an off edge of 3,400 and an on edge of 1,500 on both channels; these are the values in `settings.json`. Measure again before using those cutoffs on another board. A build with `null` leaves the Pico `uncalibrated`: it never presses POWER, and the touchscreen waits for a score.

Rebuild with the commissioned settings and flash with motor power off. On the bench, verify that a cold boot powers and resets the display once, and that booting the Pico with the display already on sends neither pulse. Both lines return to input after each 150 ms pulse. The Jetson restores the last recorded score from `~/.local/state/ece459/scoreboard.jsonl` when a powered display needs its totals restored. A USB reconnect to the same running Pico reads its existing totals. If a powered display has no saved totals, use its physical RESET to establish 0–0. Goals scored while the Pico is down cannot be reconstructed from the display.

A score of 9 stays visible until the next reset. In a touchscreen game, the Jetson stops the robot at 9. Play Again requests a physical reset, verifies 0–0, and starts the same model.

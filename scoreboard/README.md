# Standalone scoreboard

The Pico reads the two analog goal sensors, maintains the totals, and sends them
to a Jetson over USB. No camera or motor code is imported or run.

| ADC input | Increments | Normal | Blocked by puck |
| --- | --- | --- | --- |
| GP26 / ADC0 | Robot | 0.146 V | 0.61 V |
| GP27 / ADC1 | Opponent | 0.146 V | 0.61 V |

These are GPIO numbers, not physical header pin numbers. Connect sensor ground
to Pico ground. Keep ADC signals within 0–3.3 V.

## Build and deploy from the Mac

Keep the Pico plugged into the Jetson. From the Mac's ECE459 folder:

```sh
python3 puckIntercept/deploy.py build --firmware scoreboard
python3 puckIntercept/deploy.py deploy --firmware scoreboard
```

These use the existing checksum-verified deployment to
`~/air-hockey-intercept` on `jetson@192.168.55.1`. No separate scp or Jetson
Arduino installation is needed. The build targets the project's Pico W.
SSH access must already work; deployment defaults to key-based SSH. If you log
in with a password, use `deploy --firmware scoreboard --ssh-password` instead.
SSH may prompt again for the checksum verification connection. Passwords are
entered directly into SSH and are not stored by the deployment script.

## Flash and run on the Jetson

Close serial monitors and other Pico controllers. Turn motor supply power OFF
and keep it off for this standalone scoreboard test. Leave Pico USB connected.
In a Jetson terminal:

```sh
cd ~/air-hockey-intercept
sudo -v
python3 puckIntercept/jetson_runtime.py flash --firmware scoreboard --port auto --motor-power-off --sudo-mount
python3 scoreboard/scoreboard.py --voltages
```

Flashing validates the UF2, automatically requests BOOTSEL over USB, mounts the
identified RPI-RP2 volume, uploads, then verifies a valid SCORE report. The
`--sudo-mount` option uses the documented mount fallback for headless sessions.
If dependencies need setup, run the existing `bash puckIntercept/setup_jetson.sh`
in the Jetson deployment folder; it installs bundled pySerial offline.

If the old firmware cannot enter BOOTSEL automatically, hold BOOTSEL while
reconnecting the Pico to the Jetson, then rerun the same flash command. If upload
completes but verification fails, reconnect without BOOTSEL and use:

```sh
python3 puckIntercept/jetson_runtime.py verify --firmware scoreboard --port auto
```

Uploading replaces any motor firmware on this Pico. GP2–GP5 remain inputs with
pull-downs; this sketch generates no motor pulses. No motor/camera operation
is needed for score detection. Do not run the interception controller against it.

The display automatically selects a single Raspberry Pi USB serial board.
With multiple boards, specify the intended `--port /dev/serial/by-id/...` for
both flash and display. It prints:

```text
Opponent: 0 | Robot: 0
Opponent: 1 | Robot: 0
Opponent: 1 | Robot: 1
```

Omit `--voltages` for score changes only. Add `--reset` to reset both totals once.
Ctrl+C stops the display without resetting scores. Reconnection retrieves the
Pico's totals; Pico power loss or reboot resets them to zero.

## Detection and verification

12-bit ADC readings use a nominal 3.3 V reference, following the
[Arduino-Pico analog API](https://arduino-pico.readthedocs.io/en/stable/analog.html).
A goal requires at least 3 ms continuously at or above 0.40 V. After counting,
that sensor ignores transitions for 1000 ms, then must remain at or below
0.25 V continuously for 200 ms to rearm. This prevents cutoff chatter from
counting the same puck again. Each sensor works
independently. At startup/reset, sensors must first clear for 200 ms; an already
blocked sensor does not create a goal. Thresholds/times are in `goal_detector.h`.

Check with `--voltages`: unblock both sensors, block GP27 and hold it (one
opponent goal), wait out the one-second cooldown and clear it for at least 200 ms, then block again (one more goal).
Repeat on GP26 for robot goals. Goals on the same sensor within the cooldown
are intentionally ignored; the other sensor remains independent. Check actual puck passes too: pulses shorter
than 3 ms are ignored, so tune `BLOCK_MS` if needed. Disconnect/reconnect USB
while keeping the Pico powered to verify score synchronization.

USB messages are `SCORE,1,opponent,robot,gp26_adc,gp27_adc` followed by newline,
sent on changes and every second. Serial `?` requests status; `r` resets totals.
Hardware voltage readings and real puck timing must be verified on the setup.

# Neptune 3 Pro touchscreen serial test

Run these commands from the `src/touchscreen` folder (same on macOS and Windows). The test uses Python 3.6 or later and pySerial.

```sh
python -m pip install pyserial
python touch_test.py --list-ports
```

Run the port list before and after plugging in the USB-to-UART adapter. Use the newly listed device as `<port>` below: on macOS a `/dev/cu.*` path such as `/dev/cu.usbserial-1234`, on Windows a COM port such as `COM5`.

```sh
python touch_test.py <port>
```

Tap the display to see press and release coordinates. If the display firmware emits component events, the script also prints the page and button IDs. Press Ctrl+C to turn off coordinate reporting and close the port.

Add `--blink` to flash the backlight at startup and check that the display receives commands. The test defaults to 115200 baud, as in the supplied script. If the panel is configured for 9600, use `python touch_test.py <port> 9600 --blink`. A successful port open confirms the Mac can open the adapter. The backlight response and touch output check communication with the display.

## Four-button test

Use the same port and baud rate as the coordinate test.

```sh
python touch_test.py <port> --buttons
```

The script draws four colored quadrants numbered 1 and 2 across the top and 3 and 4 across the bottom. A touch-down prints a line such as `Button 3 pressed (x=50, y=350)`. The test defaults to a 272×480 portrait coordinate space. For a panel reporting landscape coordinates, add `--width 480 --height 272`.

Button mode hides the stock page components and clears the screen before drawing the layout. To return to the stock interface after quitting, power-cycle the standalone touchscreen. If the ELEGOO banner comes back during the test, the firmware may be redrawing it or reloading the page.

## Jetson reComputer J1010

From `src/` in the repo on your laptop (same on macOS and Windows), copy the script to the Jetson and log in. Use your Jetson's SSH address if it differs from the one in the project deployment guide.

```sh
ssh jetson@192.168.55.1 'mkdir -p ~/touchscreen'
scp touchscreen/touch_test.py jetson@192.168.55.1:touchscreen/
ssh jetson@192.168.55.1
```

Move the touchscreen's USB-to-UART adapter from the Mac to a USB host port on the Jetson. In the SSH session (on the Jetson, Linux), install the Ubuntu package if pySerial is missing, then list ports.

```sh
cd ~/touchscreen
python3 -c 'import serial' || sudo apt install python3-serial
python3 touch_test.py --list-ports
```

Use the port for the touchscreen's FT232R adapter. The Mac detected this adapter with serial number `A901L8OZ`. Check the serial number if other USB serial devices are connected. On the Jetson (Linux):

```sh
python3 touch_test.py /dev/ttyUSB0 --buttons
```

Replace `/dev/ttyUSB0` with the path from the port list. The terminal in your SSH session prints the button number and coordinates. If opening the device gives a permission error and the device belongs to the `dialout` group, run `sudo usermod -aG dialout "$USER"`, then disconnect and log in again.

For application control, the Jetson can map the four button numbers to predefined commands, check their exit status, and send a brief error message to the panel over the same serial connection. The SSH terminal can show the full error details. Text rendering can use a font already in the panel firmware or draw bitmap letters using the same commands as the test digits.

## Controller picker

The Jetson picker lists **Deterministic** first and then the `.npz` files in
`~/models`. Tap an entry and then **Launch**. **Cancel** signals the same Jetson
runner to stop the session. The picker displays startup and Pico motion faults.

Copy `controller_picker.py`, `touch_test.py`, `music.py`, and
`scoreboard_power.py` to the Jetson touchscreen folder.
With the refactored runner deployed in `~/refactor`, launch the picker with
the touchscreen adapter's serial port. On the Jetson (Linux):

```sh
python3 ~/touchscreen/controller_picker.py /dev/ttyUSB0
```

Use `--models` or `--launcher` for a different installation. The picker uses a
font already on the panel. Set `--font` to its font ID if needed. The panel
should be controlled by one picker or touch test process at a time.

An existing picker can add the same built-in entry by starting the launcher
with `CONTROLLER=deterministic`. For an RL entry, use
`CONTROLLER=rl` and `MODEL=/path/to/model.npz`. The
[deterministic runner instructions](../refactor/refactor-intercept/README.md#deterministic-controller)
describe geometry verification and benchmark logging.

## Home screen with models and music

`home_screen.py` adds pages to the picker. The home page shows the title and
two tiles. **Start a game** opens the controller list and launches a scoreboard
game with the selected controller. **Music**
opens a now-playing card (Play/Stop, Next, Vol-, Vol+) and one tile per
playlist. A playlist page lists its songs: tap one to play from there, or
**Shuffle** the playlist. While the robot plays, the running page keeps the
music card, so songs can be skipped mid-game, and **Playlists and songs** opens
the music pages without stopping the robot. **< Game** returns to the running
page. Taps on the bottom **Stop robot** area stop the runner, as before.

The game screen shows **Robot** and **You** at the top, under a title that
says where the numbers stand: **Live score** while the Pico counts goals,
**Last score** if the Pico disconnects, **Scoreboard off** when the display
loses power, **Syncing score** while the runner restores or zeroes it, and
**Scoreboard error** for a stuck button or an uncommissioned board. At 9, the
runner stops the robot and the touchscreen shows the final score. **Play
again** relaunches the same model, and **Menu** returns home.

The runner never leaves the scoreboard waiting. When a game starts, it keeps a
mid-game score (for example after **Stop robot**) and zeroes a board that still
shows the last game's win. If the Pico rebooted with the display on, the runner
restores the last saved score from `~/.local/state/ece459/scoreboard.jsonl`, or
zeroes the board when none is saved. If the display loses power mid-game, the
runner zeroes it as soon as power returns. A scoreboard problem is reported on
screen but never stops the robot. The full flow requires version 2 scoreboard
firmware and the current Jetson runner.

**Reset score**, next to the model name, sets the scoreboard to 0–0 mid-game
without stopping the robot. Tap it, then tap **Tap to confirm** within 3 s. The
touchscreen sends the runner SIGUSR2 (Re-home uses SIGUSR1), and the runner's
serial worker sends `SCORE_RESET` to the Pico. The button shows **Resetting...**
until the Pico reports that it pressed RESET and the display came back at 0–0,
or **Reset failed** if the Pico refuses (for example with the scoreboard off) or
8 s pass. It also shows **Resetting...** during the runner's own reset when
display power returns. It's only enabled once the robot is ready, and not while
paused, re-homing or after a win.

Each subfolder of `~/hockey_music` is a playlist, and **All songs** combines
them. Display titles come from `Artist - Title.mp3` file names, without tags
such as `[NCS Release]` or `(Official Audio)`. Songs play through
`gst-launch-1.0` on the USB speakers (ALSA card `Audio`), and the volume
buttons use `amixer` on the `PCM` control.

Copy the four files and the music, then check the songs from SSH before
using the panel. `--check` plays 3 s of every song and reports any that fail.
The `scp -r` line creates `~/hockey_music` from a local folder of playlist
subfolders. If `~/hockey_music` already exists, copy the subfolders into it instead.

From `src/` on your laptop (same on macOS and Windows):

```sh
scp touchscreen/home_screen.py touchscreen/controller_picker.py touchscreen/music_player.py touchscreen/touch_test.py touchscreen/record_benchmark.py touchscreen/record_timing.py jetson@192.168.55.1:touchscreen/
scp -r /path/to/music jetson@192.168.55.1:hockey_music
```

On the Jetson (Linux):

```sh
python3 ~/touchscreen/music_player.py --check
python3 ~/touchscreen/home_screen.py /dev/ttyUSB0
```

Taps inside a page repaint only the rows, buttons and labels that changed.
Only moving to another page clears and redraws the whole screen.

Options:

- `--volume` sets the speaker volume at startup (default 15%). Vol- and Vol+ step by 5%.
- `--autoplay` shuffles every song at startup.
- `--music`, `--audio-card` and `--mixer` cover a different folder or speaker.
- `--char-width` is the width of a digit in the panel font, in pixels (default 9:
  30 digits fit across the panel). Text is wrapped and cut with "..." from it,
  counting lowercase letters, spaces and dots as narrower than digits.
  `--font-test` draws a ruler to measure it: the width is 272 divided by the
  number of digits that fit on the top row.

Stopping the app stops the music.

## Boot service on the Jetson

The panel only shows this UI while a program on the Jetson draws it. At boot,
`model-picker.service` starts that program on the touchscreen adapter's fixed
serial path. Originally it ran `model_picker.py` (on the Jetson, Linux):

```sh
/usr/bin/python3 -u /home/jetson/touchscreen/model_picker.py /dev/serial/by-id/usb-FTDI_FT232R_USB_UART_A901L8OZ-if00-port0
```

A drop-in file switches the service to `home_screen.py` and leaves the unit file
unchanged. The empty `ExecStart=` clears the original command. On the Jetson (Linux):

```sh
sudo mkdir -p /etc/systemd/system/model-picker.service.d
printf '[Service]
ExecStart=
ExecStart=/usr/bin/python3 -u /home/jetson/touchscreen/home_screen.py /dev/serial/by-id/usb-FTDI_FT232R_USB_UART_A901L8OZ-if00-port0
' | sudo tee /etc/systemd/system/model-picker.service.d/home-screen.conf
sudo systemctl daemon-reload
sudo systemctl restart model-picker
```

`systemctl cat model-picker` shows the unit with the drop-in, and
`journalctl -u model-picker -f` follows its output. Only one program can use
the panel at a time, so stop the service (`sudo systemctl stop model-picker`)
before running a picker or `touch_test.py` by hand. To go back to
`model_picker.py`, delete the drop-in (on the Jetson, Linux):

```sh
sudo rm /etc/systemd/system/model-picker.service.d/home-screen.conf
sudo systemctl daemon-reload
sudo systemctl restart model-picker
```

**Benchmarks** opens a paged menu of recording tools. **Trajectory planning**
uses the existing model picker with RL models and records a 30-second run.
Deploy `record_benchmark.py` alongside the other touchscreen scripts. See the
[benchmark workflow](../../videos/hardware_runs/README.md#record-from-the-touchscreen-and-import-on-the-mac)
for Mac import and training. Add future benchmark entries to `BENCHMARKS`
in `home_screen.py` with the title, script filename, duration, and whether it needs model selection.


### Timing benchmarks

Deploy the timing entries from `src/` on your laptop (same on macOS and Windows), then restart the
touchscreen app when the robot is idle.

```sh
scp touchscreen/home_screen.py touchscreen/record_timing.py jetson@192.168.55.1:touchscreen/
scp refactor/refactor-intercept/intercept.py jetson@192.168.55.1:refactor/refactor-intercept/
ssh jetson@192.168.55.1 'mkdir -p ~/benchmarking'
scp benchmarking/benchmark_io.py benchmarking/move_decision_benchmark.py jetson@192.168.55.1:benchmarking/
```

Open **Benchmarks** and choose **K2 Stationary puck**, **K2 Moving puck**, or
**K3 Pico timing**. All three ask you to turn motor power off before starting.
K2 runs the camera pipeline only (no model, no Pico) in the gameplay camera
format (YUYV), calibrates, warms up for five seconds, then measures for 60 seconds. For the moving test, start feeding the puck
when the screen shows **Measuring**. K3 uses Pico USB and needs the timing
build of the gameplay firmware. It shows which MOVE batch is running. Home
the gantry before powered play after K3 resets the logical reference.

The panel shows the result and the run folder. Every K2–K6 run is saved under
`~/benchmark-results/<date>/<kind>/run-NN_HHMM/` on the Jetson's disk (not the
RAM-backed `~/benchmark-captures`), with `meta.json`, `summary.json`, the raw data
and a line in that date's `MANIFEST.md`. The Jetson's clock must be set first, or
`BENCH_SESSION=2026-12-07` set in the service environment; otherwise the panel shows
the date error. See [the benchmark README](../benchmarking/README.md#where-results-go).


### K5 and K6

Tap **Benchmarks → Next** for **K5 Arrival timing** and **K6 Mallet tracking**.
K5 offers an unpowered dry run and a powered run. K6 is powered and prompts
for the measured red rim radius, validation X/Y coordinates, and stationary
reference captures, then four caliper gaps (L R N F) for the drift check.
Remove the puck before K6. Both screens report numeric results and the run folder.

Deploy the updated `home_screen.py` and `record_timing.py` to `~/touchscreen`.
Install the collectors, analyzer, and their existing benchmark helpers in
`~/benchmarking`. Copy `compare_trajectories.py` and
`trajectory_video_overlay.py` from the repo's `src/tools/` directory to
`~/tools`. Use the [benchmark firmware](../benchmarking/README.md#firmware)
and restart `model-picker.service` while idle.


### K1, K3 Jetson and K4 (added Dec 7)

The menu now runs every spec. Pages: Trajectory planning, K1, K2 stationary,
K2 moving / K3 Pico, K3 Jetson, K4, K5 / K6.

* **K1 Puck position** (motor power off, cover the red mallet). Calibrates, then
  asks for each puck position's X and Y. After each one it averages 60 frames and
  shows the last error and detection rate in the next prompt. Tap **Done** after
  9 or more positions to save the verdict (fewer is `inconclusive`).
* **K3 Jetson timing** picks an RL model, then plays for 90 s with trajectory
  tracing (`run_continuous.sh --trigger-mode continuous --trace-trajectories`,
  the Dec 7 command) and runs `jetson_decision_timing.py` on the log. Play the
  robot during the countdown. The run keeps the log as `runner.jsonl`.
* **K4 Mallet position** (motor power on). Tap **Home** with the table clear, then
  at each of the 42 stops enter the caliper gaps L R N F from the tape lines to the
  rim. **Done** ends early and still saves the stops measured so far.

Prompts with **Done** split the bottom row: **Stop test** on the left aborts,
**Done** on the right finishes and saves. K1 and K4 take `--panel` (hidden) for these
prompts; from SSH they still read the terminal as before. Deploy
`benchmarking/{benchmark_io,detection_benchmark,movement_benchmark}.py` and
`touchscreen/{home_screen,record_timing}.py` (paths relative to `src/`), then restart `model-picker.service` while idle.

# Jetson Nano deployment, RL models, and gantry tuning

This guide builds the Pico gantry firmware on a laptop (macOS or Windows),
copies it to the Jetson Nano, flashes the Pico through the Nano, and runs the
RL interception models. It also covers switching models and tuning the
gantry's speed/acceleration.

## Machines, directories, and programs

| Location | Base directory | Responsibility |
|---|---|---|
| Laptop (macOS or Windows) | Your clone of this repo (the folder containing `Jetson_Deployment.md`) | Source code, firmware compilation, transfers |
| Jetson Nano | `/home/jetson/air-hockey-intercept` | Camera, RL inference, USB communication, Pico flashing |
| Pico | Firmware stored on the board | Motion planning, motor pulses, homing, limit interrupts |

`run_continuous.sh` is a Nano shell script, not Pico firmware. For the RL demo,
flash **gantry** firmware and run **decision_making/hardware/run_continuous.sh**.
The separate `puckIntercept/run_continuous.sh` runs analytical interception,
not the RL policy.

Conventions in this guide:

- Commands labeled **Laptop** run from the repo root. Where macOS and Windows
  differ, both are given. Windows commands are for **PowerShell**.
- Commands labeled **Nano** run on the Jetson, from `~/air-hockey-intercept`.
  After `ssh`, commands run on the Nano until you type `exit`.
- `jetson@192.168.55.1` is the Nano's USB-network address. Replace it
  everywhere if your Nano is reachable through another IP.
- The camera and Pico must be plugged into the **Nano** through USB data
  connections (except when tuning from the laptop, section 12).

## 0. One-time laptop setup

### Both systems

1. Install [arduino-cli](https://arduino.github.io/arduino-cli/latest/installation/)
   (macOS: `brew install arduino-cli`; Windows: `winget install ArduinoSA.CLI`,
   then open a new terminal), then install the Pico board package and
   ArduinoJson:

   ```sh
   arduino-cli core update-index --additional-urls https://github.com/earlephilhower/arduino-pico/releases/download/global/package_rp2040_index.json
   arduino-cli core install rp2040:rp2040 --additional-urls https://github.com/earlephilhower/arduino-pico/releases/download/global/package_rp2040_index.json
   arduino-cli lib install ArduinoJson
   ```

2. Set up SSH key login so transfers don't prompt for a password each time.
   Create a key if you don't have one (`ssh-keygen -t ed25519`), then copy it
   to the Nano:

   macOS:
   ```sh
   ssh-copy-id jetson@192.168.55.1
   ```

   Windows:
   ```powershell
   type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh jetson@192.168.55.1 "mkdir -p ~/.ssh && cat >> ~/.ssh/authorized_keys"
   ```

### macOS

```sh
python3 -m pip install pyserial
```

`rsync` and `ssh` are built in. Use `python3` wherever this guide says
`$PY` below.

### Windows

Windows needs three extra steps.

1. **A Python environment at a short path, with a `python3.exe`.** The build
   tells the Pico board package to run `python3` from the folder of the Python
   that launched it. Windows Python only ships `python.exe`, so the build
   fails with `exec: "...\python3": executable file not found` unless a copy
   named `python3.exe` exists. A short path also avoids Windows' 260-character
   path limit.

   ```powershell
   py -3 -m venv C:\venvs\airhockey
   C:\venvs\airhockey\Scripts\python.exe -m pip install pyserial
   Copy-Item C:\venvs\airhockey\Scripts\python.exe C:\venvs\airhockey\Scripts\python3.exe
   ```

   Use `C:\venvs\airhockey\Scripts\python.exe` wherever this guide says
   `$PY`, including for `upload.py`. You can set it once per terminal:

   ```powershell
   $PY = "C:\venvs\airhockey\Scripts\python.exe"
   ```

   and then run commands as `& $PY puckIntercept\deploy.py build ...`.

2. **A stable USB-network connection to the Nano.** Windows sees two network
   adapters for the Nano ("Remote NDIS Compatible Device" and "UsbNcm Host
   Device"), and its DHCP address on them keeps dropping, which resets SSH
   every few seconds. Fix it once, in **PowerShell as Administrator**, with the
   Nano plugged in:

   ```powershell
   Get-NetAdapter | Where-Object InterfaceDescription -match 'NDIS|Ncm'
   ```

   Using the names that command prints (usually `Ethernet 5` for NDIS and
   `Ethernet 6` for UsbNcm):

   ```powershell
   Disable-NetAdapter -Name "Ethernet 6" -Confirm:$false
   Set-NetIPInterface -InterfaceAlias "Ethernet 5" -Dhcp Disabled
   New-NetIPAddress -InterfaceAlias "Ethernet 5" -IPAddress 192.168.55.100 -PrefixLength 24
   ```

   Don't add a gateway. This only affects the Nano's own adapters; Wi-Fi and
   other connections are unchanged. Plugging into a different USB port can
   create new adapter names, in which case repeat it. To undo:

   ```powershell
   Remove-NetIPAddress -InterfaceAlias "Ethernet 5" -IPAddress 192.168.55.100 -Confirm:$false
   Set-NetIPInterface -InterfaceAlias "Ethernet 5" -Dhcp Enabled
   Enable-NetAdapter -Name "Ethernet 6" -Confirm:$false
   ```

3. **No `rsync`.** `deploy.py deploy` and the `rsync` commands below need
   `rsync`, which Windows doesn't have. This guide gives a `tar | ssh`
   equivalent for each transfer. In PowerShell, run those through `cmd /c`
   exactly as written: PowerShell 5.1 corrupts binary data piped between
   programs, and `cmd` doesn't.

## 1. Prepare hardware

Stop the scoreboard program, camera runners, serial monitors, and existing
interception processes. Only one controller should use the Pico serial port.

**Turn motor supply power OFF before flashing.** Leave the Nano and Pico USB
power connected. The `--motor-power-off` flag records your confirmation; it
does not switch off the supply for you.

## 2. Build the Pico firmware — Laptop

macOS:
```sh
python3 puckIntercept/deploy.py build --firmware gantry
```

Windows:
```powershell
& $PY puckIntercept\deploy.py build --firmware gantry
```

This stages the shared runtime and gantry sources, generates the homing
configuration, and compiles for the Pico W with arduino-cli. It produces:

```text
puckIntercept/jetson/rootfs/firmware/gantry.ino.uf2
puckIntercept/jetson/rootfs/firmware/build.json
```

The UF2 is the firmware image; `build.json` records its checksum, source hashes,
and homing configuration. This step neither flashes nor moves the Pico.

## 3. Transfer the shared deployment — Laptop

macOS:
```sh
python3 puckIntercept/deploy.py deploy --firmware gantry --ssh-password
```

This copies the staged firmware and shared Python helpers into
`/home/jetson/air-hockey-intercept` and verifies checksums. `--ssh-password`
permits password prompts; key login still works.

Windows (no `rsync`, so copy the staged tree with `tar` over `ssh`):
```powershell
ssh jetson@192.168.55.1 "mkdir -p air-hockey-intercept"
cmd /c "tar -czf - -C puckIntercept\jetson\rootfs . | ssh jetson@192.168.55.1 tar -xzf - -C air-hockey-intercept"
```

This copies the whole staged tree (`puckIntercept/jetson/rootfs`), a superset
of what `deploy.py deploy` sends, but skips its checksum verification. The
Nano's flash step (section 7) still validates the UF2 against `build.json`.
Warnings from the Nano's `tar` about unknown extended header keywords are
harmless.

Neither command flashes the Pico or starts motion.

## 4. Transfer the RL runner and models — Laptop

macOS:
```sh
ssh jetson@192.168.55.1 'mkdir -p ~/air-hockey-intercept/decision_making/hardware'
rsync -av --exclude '__pycache__' decision_making/hardware/ \
  jetson@192.168.55.1:air-hockey-intercept/decision_making/hardware/
```

Windows:
```powershell
ssh jetson@192.168.55.1 "mkdir -p air-hockey-intercept/decision_making"
cmd /c "tar -czf - --exclude=__pycache__ -C decision_making hardware | ssh jetson@192.168.55.1 tar -xzf - -C air-hockey-intercept/decision_making"
```

This copies the launcher, inference code, observations, serial worker, and
**all exported models** in `decision_making/hardware/models/`. Existing
unrelated remote files are not deleted. Repeat it whenever models or Python
code change; no reflash is needed for those.

This transfer is separate because the shared deployment does not include the
RL hardware directory. Firmware already transferred or flashed does not mean
the Python runner and models are current.

## 5. Open a Nano terminal — Laptop

```sh
ssh jetson@192.168.55.1
```

This opens an interactive shell as user `jetson`. It does not start a demo.
If SSH times out or resets after a few seconds on Windows, see section 0
(Windows, step 2). You can instead use a keyboard and display on the Nano, or
its USB serial console (a COM port on Windows, `/dev/cu.usbmodem*` on macOS,
115200 baud).

**All remaining commands, unless labeled Laptop, run on the Nano.**

## 6. Check files, dependencies, and devices — Nano

```sh
cd ~/air-hockey-intercept
pwd
python3 -c 'import cv2, numpy, serial; print("Dependencies OK")'
ls firmware/gantry.ino.uf2 firmware/build.json puckIntercept/jetson_camera.json
ls decision_making/hardware/models/
ls /dev/ttyACM* /dev/video*
```

- `pwd` should print `/home/jetson/air-hockey-intercept`.
- The Python command checks OpenCV, NumPy, and pySerial. The Nano does not need
  PyTorch, Gymnasium, or MuJoCo for exported NumPy inference.
- The `models/` listing should show the models from section 9.
- The device check should show the Pico serial device and camera. The demo
  defaults to `/dev/ttyACM0` and `/dev/video0`; substitute actual device names
  when needed. A Pico in BOOTSEL mode shows up as a disk, not a serial port,
  until firmware is flashed.

If dependencies or USB permissions were never configured:

```sh
sudo -v
bash puckIntercept/setup_jetson.sh
```

This installs bundled pySerial, checks dependencies and tools, installs the Pico
udev rule, and adds missing `dialout`/`video` group membership. Reconnect USB
and open a new login session if requested. It requires NumPy and OpenCV to be
installed on the Nano already; it does not install the training stack.

## 7. Flash gantry firmware through the Nano — Nano

Keep **motor supply power OFF**:

```sh
cd ~/air-hockey-intercept
sudo -v
python3 puckIntercept/jetson_runtime.py flash \
  --firmware gantry --port auto --motor-power-off --sudo-mount
```

- `sudo -v` authenticates sudo for mounting the Pico drive.
- `flash` validates the UF2 and its build metadata, detects the Pico, requests
  BOOTSEL if needed, copies the firmware, and waits for it to boot.
- `--firmware gantry` selects the game firmware, replacing whatever the Pico
  ran before (scoreboard, or the `corexy_pico` tuning firmware from section 12).
- `--port auto` requires exactly one Raspberry Pi USB serial device. Connect
  only the intended Pico.
- `--motor-power-off` confirms the physical supply is off.
- `--sudo-mount` permits the mounting fallback needed in headless sessions.

If automatic BOOTSEL fails, hold **BOOTSEL while reconnecting the Pico USB cable
to the Nano**, release it, and retry. If you see `NotAuthorizedCanObtain`, run
`sudo -v` again and keep `--sudo-mount`.

**If flashing ends with `UF2 copied but firmware boot unverified ... found []`**
and `dmesg | tail -20` shows the Pico enumerating as `Pico W` and then, within
a fraction of a second, as `RP2 Boot` again: Ubuntu's ModemManager is probing
the Pico's serial port as a possible modem, and that knocks the firmware back
into BOOTSEL. Stop it for this boot, and install the Pico exclusion rule so it
stays fixed after reboots:

```sh
sudo systemctl stop ModemManager
sudo -v
bash puckIntercept/setup_jetson.sh
```

Then unplug and replug the Pico USB (no BOOTSEL) and check that
`ls /dev/ttyACM*` stays present before flashing or verifying again. The firmware
on the Pico is usually already the new one; `verify` will confirm it.

## 8. Verify firmware and switches — Nano

```sh
python3 puckIntercept/jetson_runtime.py verify --firmware gantry --port auto
python3 gantry/home_pico.py --port /dev/ttyACM0
```

`verify` reads the running firmware configuration and checks it against the
deployed build: homing enabled, interrupt-based limits, and HOME-only limit
recovery.

`home_pico.py` reads switch states only. **Without `--home`, it does not
request homing or motion.** Check that pressed/released states match the
physical switches.

## 9. Models

Models live in **`decision_making/hardware/models/`** on the laptop and, after
section 4, in `~/air-hockey-intercept/decision_making/hardware/models/` on the
Nano. Pass just the filename to the launcher; it looks in that folder.

| File | Type | Use |
|---|---|---|
| `interception_1d_banks_size_8.npz` | 1D: moves along X only, Y fixed on the defensive line | Current 1D demo model |
| `interception_2d_slow.npz` | 2D: moves in X and Y | Current 2D model |
| `interception_1d_banks.npz` | Legacy 1D (version 1) | **Rejected by the runner; don't use** |

The runner reads the type (1D or 2D) from the file itself, so the same launcher
runs both. All three request **1.5 m/s and 7 m/s² per motor** from the
gantry: each model sets the firmware's limits to the values it was trained
with. If the gantry can't actually reach 7 m/s² (see section 12), it will lose
steps. Retrain or re-export with measured limits instead of raising them by
hand.

## 10. Run continuous interception — Nano

Turn **motor supply power ON** and clear the gantry travel area. Keep the puck
stationary and all five blue dots visible during startup.

**1D model:**
```sh
cd ~/air-hockey-intercept
bash decision_making/hardware/run_continuous.sh \
  interception_1d_banks_size_8.npz --tracking-grace-ms 120
```

**2D model:**
```sh
cd ~/air-hockey-intercept
bash decision_making/hardware/run_continuous.sh \
  interception_2d_slow.npz --tracking-grace-ms 120 --clamp-to-workspace
```

- `--tracking-grace-ms 120` bridges brief missing or unreliable puck estimates
  with constant-velocity extrapolation for at most 120 ms. It does not model
  unseen bounces. Longer losses or out-of-table predictions abort; camera and
  motor watchdogs remain active.
- `--clamp-to-workspace` (2D only) clips targets to the overlap of the model's
  trained workspace and the Pico's configured workspace, instead of rejecting
  the session when they differ. The model file is never modified.
- Optionally add `--control-when-visible` to start policy control whenever
  a puck is reliably seen on the defensive side, instead of waiting for it to
  cross the trigger line. See `decision_making/hardware/README.md`.

Expected sequence:

1. HOME finishes and leaves the paddle in the home corner.
2. Calibration runs while the paddle stays there.
3. The runner verifies motion limits and parks (1D: defensive midpoint;
   2D: X midpoint on the defense line).
4. A JSON `ready` event appears.
5. Start the puck beyond **Y=877.57 mm toward the opponent** (about 203 mm past
   the table center), then slide it toward defense.
6. The policy repeatedly requests targets (1D: X only; 2D: X and Y). The Pico
   generates the trajectories. There is no per-target check that the paddle can
   arrive before the puck.
7. The runner returns to center and prints **READY FOR NEXT TRIAL**. Wait for
   that before the next shot.

Outcomes are labeled `unmeasured`: trial completion does not prove contact.
A limit trip aborts the session and leaves recovery to the firmware; the host
does not resume trials automatically.

Press **Ctrl+C** to request STOP and close the camera and serial port.
Restarting performs HOME and calibration again. Type `exit` to leave SSH.

## 11. Common run options — Nano

Ten-minute run with a timestamped decision log:

```sh
bash decision_making/hardware/run_continuous.sh \
  interception_1d_banks_size_8.npz \
  --tracking-grace-ms 120 --seconds 600 \
  --log "policy-test-$(date +%Y%m%d-%H%M%S).jsonl"
```

Logs are created in the current directory and must not already exist. They
contain observations, actions, targets, acknowledgements, and timing.

Override USB devices if enumeration changes:

```sh
bash decision_making/hardware/run_continuous.sh \
  interception_1d_banks_size_8.npz \
  --port /dev/ttyACM1 --source /dev/video1
```

Use the devices `ls /dev/ttyACM* /dev/video*` actually shows. Add `--preview`
only with a working display; SSH sessions are headless.

Camera and inference only, no serial access or movement:

```sh
python3 -m decision_making.hardware.run_policy \
  decision_making/hardware/models/interception_1d_banks_size_8.npz \
  --config puckIntercept/jetson_camera.json --source /dev/video0 \
  --continuous --seconds 60 --tracking-grace-ms 120
```

This omits `--execute` and uses a stationary virtual paddle. The shell
launcher always enables execution, so use Python directly for this check.
Swap in `interception_2d_slow.npz` to check the 2D model.

### Adding or changing a model

The runner accepts exported **version-3 `.npz` policies, 1D or 2D**. It does not
load training `.pt` checkpoints. To export a checkpoint (on the training
machine, with the training environment active):

```sh
python -m decision_making.hardware.export_policy \
  decision_making/runs/RUN/checkpoints/best.pt \
  decision_making/hardware/models/YOUR_MODEL.npz
```

Then repeat the section 4 transfer from the **Laptop**, stop the running demo,
and on the **Nano**:

```sh
cd ~/air-hockey-intercept
bash decision_making/hardware/run_continuous.sh YOUR_MODEL.npz --tracking-grace-ms 120
```

(add `--clamp-to-workspace` for a 2D model). No Pico reflash is needed for model
or Python-only changes. Rebuild, transfer, and flash only when changing Pico
firmware or restoring gantry firmware after scoreboard or `corexy_pico`.

## 12. Tuning speed and acceleration

Use the **`corexy_pico`** firmware: the same motion, homing, and limit-switch
engine as `gantry`, plus hand-typed text commands. It replaces the gantry
firmware on the Pico, so **reflash gantry (section 7) before running the RL
demo again**.

### Easiest: plug the Pico into the laptop

1. Motor power OFF. Move the Pico's USB cable from the Nano to the laptop.
2. Build, upload, and open the serial monitor:

   macOS:
   ```sh
   python3 upload.py corexy_pico -m
   ```

   Windows (needs the `python3.exe` copy from section 0):
   ```powershell
   & $PY upload.py corexy_pico -m
   ```

3. Turn motor power ON, then type commands and press Enter:

| Command | Does |
|---|---|
| `h` | HOME. **Required before any move.** |
| `x <mm>`, `y <mm>` | Relative move, e.g. `x 100` |
| `g <x> <y>` | Absolute move, relative to the display origin set by `z` |
| `z` | Set the display origin here (does not change homing) |
| `sq <mm>`, `d <mm>` | Square / both diagonals out and back. A diagonal turns one motor, so it checks belt routing. |
| `v <mm/ms>` | Per-motor speed. `1.5` = 1.5 m/s |
| `a <mm/ms²>` | Per-motor acceleration. `0.005` = 5 m/s² |
| `ax <mm/ms²>`, `ay <mm/ms²>` | Separate X / Y acceleration limit (0 to 0.02, i.e. up to 20 m/s²; starts at 0.005) |
| `p` | Print position |
| `l` | Print the limit switch states |
| `s` or anything during a move | Stop |

Every target is checked against the table bounds before the move starts.

Procedure:

1. `h`, then move to the middle of the table. Put a tape mark on the frame next
   to the carriage and type `z`.
2. Set a moderate acceleration (`a 0.005`) and raise `v` in steps (0.5, 0.8,
   1.0, 1.2, 1.5), doing long `x` and `y` moves out and back at each step, then
   `g 0 0`.
3. Then fix `v` at about half the stall speed and raise `a` (or `ax` and `ay`
   separately) until moves start losing steps.
4. After each `g 0 0`, check the carriage against the tape mark. If it's off,
   steps were lost at that setting. Re-home with `h` before continuing. A stall
   sounds like buzzing or grinding, and a belt skip like a sharp click.
5. Use about 70–80% of the stall values. Test Y separately from X: Y moves carry
   the whole beam, so Y usually stalls first.

Give the measured `v`, `ax`, and `ay` to whoever trains the models, so they can
retrain and export with achievable limits (see section 9).

### Without moving the cable: through the Nano

**Laptop** (macOS `python3`, Windows `& $PY`):
```sh
python3 puckIntercept/deploy.py build --firmware corexy_pico
```
Transfer as in section 3. Then on the **Nano**, motor power OFF:
```sh
python3 puckIntercept/jetson_runtime.py flash \
  --firmware corexy_pico --port auto --motor-power-off --sudo-mount
python3 -m serial.tools.miniterm /dev/ttyACM0 115200
```

Turn motor power ON and use the same commands. `Ctrl+]` exits `miniterm`.
Reflash gantry (section 7) afterward.

## Further details

- [Shared deployment and firmware troubleshooting](puckIntercept/DEPLOYMENT.md)
- [RL runner interfaces, 2D runner, and limitations](decision_making/hardware/README.md)
- [Limit interrupt and recovery behavior](gantry/LIMIT_INTERRUPTS.md)
- [Homing](gantry/HOMING.md)

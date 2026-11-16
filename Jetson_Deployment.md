# Jetson Nano deployment and continuous 1D RL demo

This guide builds the gantry firmware on the Mac, copies it to the Nano,
flashes the Pico through the Nano, and starts repeated RL interception trials.
It also covers replacing scoreboard firmware with gantry firmware.

## Machines, directories, and programs

| Location | Base directory | Responsibility |
|---|---|---|
| Mac | `/Users/jackkugler/ECE459` | Source code, firmware compilation, transfers |
| Jetson Nano | `/home/jetson/air-hockey-intercept` | Camera, RL inference, USB communication, Pico flashing |
| Pico | Firmware stored on the board | Motion planning, motor pulses, homing, limit interrupts |

`run_continuous.sh` is a Nano shell script, not Pico firmware. For this demo,
flash **gantry** firmware and run **decision_making/hardware/run_continuous.sh**.
The separate `puckIntercept/run_continuous.sh` runs analytical interception,
not the RL policy.

Commands labeled **Mac** run from the ECE459 base directory. Commands labeled
**Nano** run from the deployed base directory, `~/air-hockey-intercept`.
After opening SSH, commands execute on the Nano until you enter `exit`.

The examples use `jetson@192.168.55.1`, the Nano USB-network address. Replace
that address everywhere if your Nano is reachable through another IP. The
camera and Pico must be attached to the Nano through USB data connections.

## 1. Prepare hardware

Stop the scoreboard program, camera runners, serial monitors, and existing
interception processes. Only one controller should use the Pico serial port.

**Turn motor supply power OFF before flashing.** Leave the Nano and Pico USB
power connected. The `--motor-power-off` flag records your confirmation; it
does not switch off the supply for you.

## 2. Build the Pico firmware — Mac

```sh
cd /Users/jackkugler/ECE459
python3 puckIntercept/deploy.py build --firmware gantry
```

The first command selects the source base directory. The second stages the
shared runtime and gantry sources, generates the staged homing configuration,
and compiles for the configured Pico W board using Arduino CLI. It produces:

```text
puckIntercept/jetson/rootfs/firmware/gantry.ino.uf2
puckIntercept/jetson/rootfs/firmware/build.json
```

The UF2 is the firmware image; `build.json` records its checksum, source hashes,
and homing configuration. This step neither flashes nor moves the Pico.
Arduino CLI, the configured RP2040 board package, and ArduinoJson must already
be installed on the Mac. The deploy script also needs a local pySerial install
to stage the offline Nano runtime.

## 3. Transfer the shared deployment — Mac

```sh
cd /Users/jackkugler/ECE459
python3 puckIntercept/deploy.py deploy --firmware gantry --ssh-password
```

This copies the staged firmware and shared Python helpers into
`/home/jetson/air-hockey-intercept` on the Nano and verifies transferred file
checksums. `--ssh-password` permits SSH password prompts; key authentication
can still work. The command does not flash the Pico or start motion.

## 4. Transfer the RL runner and model — Mac

```sh
cd /Users/jackkugler/ECE459
ssh jetson@192.168.55.1 'mkdir -p ~/air-hockey-intercept/decision_making/hardware'
rsync -av --exclude '__pycache__' decision_making/hardware/ \
  jetson@192.168.55.1:air-hockey-intercept/decision_making/hardware/
```

The SSH command creates the destination directory without starting the demo.
`rsync` copies the contents of the local hardware directory, including the
launcher, inference code, observations, serial worker, and exported models.
`-a` preserves directory structure and metadata, `-v` shows progress, and the
exclusion skips generated Python bytecode caches. Existing unrelated remote
files are not deleted.

This transfer is separate because the shared deployment file list does not
include the RL hardware directory. Firmware already transferred or flashed
does not mean the Python runner and model are current. Repeating rsync is fine;
unchanged files are normally skipped.

## 5. Open a Nano terminal — Mac

```sh
ssh jetson@192.168.55.1
```

This opens an interactive shell as user `jetson`. It does not start a demo.
Use your current SSH credentials; an old temporary key path may no longer
exist. An SSH timeout indicates a reachability/service problem rather than a
model or firmware issue. You can instead use a keyboard/display on the Nano.

**All remaining commands, unless labeled Mac, run on the Nano.**

## 6. Check files, dependencies, and devices — Nano

```sh
cd ~/air-hockey-intercept
pwd
python3 -c 'import cv2, numpy, serial; print("Dependencies OK")'
ls firmware/gantry.ino.uf2 firmware/build.json puckIntercept/jetson_camera.json
ls decision_making/hardware/models/interception_1d_banks_size_8.npz
ls /dev/ttyACM* /dev/video*
```

- `pwd` should print `/home/jetson/air-hockey-intercept`.
- The Python command checks OpenCV, NumPy, and pySerial imports. The Nano does
  not need PyTorch, Gymnasium, or MuJoCo for exported NumPy inference.
- The file checks confirm firmware, build metadata, camera config, and model
  arrived.
- The device check should show the Pico serial device and camera. The demo
  defaults to `/dev/ttyACM0` and `/dev/video0`; substitute actual device names
  when needed. A Pico already in BOOTSEL mode has a disk instead of a serial
  port until firmware is flashed.

If dependencies or USB permissions were never configured, the existing offline
setup helper is available:

```sh
sudo -v
bash puckIntercept/setup_jetson.sh
```

This installs bundled pySerial, checks dependencies/tools, installs the Pico
udev rule, and adds missing `dialout`/`video` group membership. Reconnect USB
and open a new login session if requested. It requires existing Nano NumPy
and OpenCV installations; it does not install the training stack.

## 7. Flash gantry firmware through the Nano — Nano

Keep **motor supply power OFF**. Run these in the same terminal:

```sh
cd ~/air-hockey-intercept
sudo -v
python3 puckIntercept/jetson_runtime.py flash \
  --firmware gantry --port auto --motor-power-off --sudo-mount
```

What these commands do:

- `sudo -v` authenticates sudo for mounting the Pico drive.
- `flash` validates the UF2 and its build metadata, detects the Pico, requests
  BOOTSEL if needed, copies the firmware, and waits for the new program to boot.
- `--firmware gantry` selects the motion-control firmware, replacing scoreboard
  firmware on that Pico.
- `--port auto` requires an unambiguous Raspberry Pi USB serial device when
  selecting a serial port. Connect only the intended Pico.
- `--motor-power-off` confirms the physical supply is off.
- `--sudo-mount` permits the mounting fallback needed in headless sessions.

If automatic BOOTSEL fails, hold **BOOTSEL while reconnecting the Pico USB cable
to the Nano**, release it, and retry the flash command. If you see
`NotAuthorizedCanObtain`, run `sudo -v` again and retain `--sudo-mount`.
The script records a successful flash receipt in the deployed base directory.

## 8. Verify firmware and switches — Nano

```sh
python3 puckIntercept/jetson_runtime.py verify --firmware gantry --port auto
python3 gantry/home_pico.py --port /dev/ttyACM0
```

`verify` reads the running firmware configuration and checks it against the
deployed gantry build. Required settings include enabled homing, interrupt-based
limits, and HOME-only limit recovery.

The second command reads switch states only. **Without `--home`, it does not
request homing or motion.** Check that pressed/released states match the physical
switches, particularly the previously reported `bottom_middle` input.

## 9. Run continuous 1D interception — Nano

Turn **motor supply power ON** and clear the gantry travel area. Keep the puck
stationary and all five blue dots visible during startup.

```sh
cd ~/air-hockey-intercept
bash decision_making/hardware/run_continuous.sh \
  interception_1d_banks_size_8.npz --tracking-grace-ms 120
```

The launcher selects the exported model from
`decision_making/hardware/models`, enables physical execution and repeated
trials, uses the deployed camera config, and runs until interrupted.
`--tracking-grace-ms 120` bridges brief missing/unreliable puck estimates with
constant-velocity extrapolation for at most 120 ms from the last valid estimate.
It does not model unseen bounces. Longer losses or out-of-table predictions
abort; camera and motor watchdogs remain active.

Expected sequence:

1. HOME finishes and leaves the paddle in the home corner.
2. Calibration runs while the paddle remains stationary there.
3. The runner verifies motion limits and parks at the defensive midpoint.
4. A JSON `ready` event appears.
5. Start the puck beyond **Y=877.57 mm toward the opponent**, then slide toward
   defense. This is about 203 mm beyond the table center toward the opponent.
6. The policy repeatedly requests X targets while Y stays fixed. The Pico
   generates motion trajectories. There is no explicit puck-arrival feasibility
   rejection for each RL target.
7. The runner holds its final target near arrival, returns to center, and prints
   **READY FOR NEXT TRIAL**. Wait for that message before sending another shot.

The outcome is labeled `unmeasured`: trial completion does not prove contact.
A limit trip aborts the session and leaves recovery to the firmware; the host
does not automatically resume trials afterward.

Press **Ctrl+C** to request STOP and close camera/serial resources. Restarting
the command performs HOME and calibration again. Enter `exit` afterward to
leave SSH and return to the Mac terminal.

## 10. Common run options — Nano

Run for ten minutes with a timestamped JSONL decision log:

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

Use the actual confirmed devices rather than assuming those example names.
Add `--preview` only when running with a working graphical display; normal SSH
operation is headless.

Test camera and inference without serial access or movement:

```sh
python3 -m decision_making.hardware.run_policy \
  decision_making/hardware/models/interception_1d_banks_size_8.npz \
  --config puckIntercept/jetson_camera.json --source /dev/video0 \
  --continuous --seconds 60 --tracking-grace-ms 120
```

This deliberately omits `--execute`; it uses a stationary virtual paddle.
The shell launcher always enables execution, so use Python directly for this
camera-only check.

## 11. Change the model without reflashing

The current runner accepts compatible exported **version-3 1D `.npz` policies**.
It does not directly load training `.pt` checkpoints or 2D policies. The older
`interception_1d_banks.npz` is a legacy artifact rejected by the current runner;
use `interception_1d_banks_size_8.npz` for this demo.

After adding a compatible model to the local hardware/models directory,
transfer from the **Mac**:

```sh
cd /Users/jackkugler/ECE459
rsync -av --exclude '__pycache__' decision_making/hardware/ \
  jetson@192.168.55.1:air-hockey-intercept/decision_making/hardware/
```

Stop the current demo, then run on the **Nano**, replacing `YOUR_MODEL.npz` with
the actual exported filename:

```sh
cd ~/air-hockey-intercept
bash decision_making/hardware/run_continuous.sh YOUR_MODEL.npz
```

No Pico reflash is needed for model changes or Python-only updates. Rebuild,
transfer, and flash only when changing Pico firmware or restoring gantry
firmware after another program, such as scoreboard firmware.

## Further details

- [Shared deployment and firmware troubleshooting](puckIntercept/DEPLOYMENT.md)
- [RL runner interfaces and limitations](decision_making/hardware/README.md)
- [Limit interrupt and recovery behavior](gantry/LIMIT_INTERRUPTS.md)

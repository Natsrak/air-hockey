# Jetson deployment and Pico flashing

For the complete copy-and-paste **Mac build/transfer → Nano Pico flash →
continuous RL demo** workflow, including sudo mounting, model selection, and
corner calibration, see [the RL hardware README](../decision_making/hardware/README.md#full-workflow-mac-transfer-nano-flash-continuous-rl-demo).
The commands below cover the shared deployment and analytical interception runner.

Development stays in the main ECE459 folders on the Mac. `deploy.py` stages only the required runtime files and firmware into **puckIntercept/jetson/rootfs/**. That local folder is ignored by Git. The Jetson destination is **~/air-hockey-intercept/**, separate from the existing physics-study deployment. No remote files are deleted.

The mirror records distinct states:

- `rootfs/`: files prepared for the Jetson, including `firmware/gantry.ino.uf2` and its build metadata.
- `manifest.json`: SHA-256 hashes of the prepared files.
- `last_deployment.json`: last successfully transferred and remotely checksum-verified file set. Absent until a real deployment succeeds.
- `remote_inventory.json`: actual remote file inventory from the last successful SSH inspection.
- `last_flash.json`: last successful remote flash and firmware verification. Absent until that operation succeeds.
- `fetched/`: copies of Jetson-generated calibration and flash receipts, fetched separately from maintained source.

Deployment progress is recorded in `jetson/status.json` and the receipts below. Treat successful receipts, rather than the presence of staged files, as evidence of deployment/flashing.

## Mac: build and transfer

From ECE459:

```sh
python3 puckIntercept/deploy.py build
python3 puckIntercept/deploy.py deploy --host jetson@192.168.55.1
```

The host defaults to the USB Jetson address already used by `physicsStudy/sync_jetson.py`. Override it if your connection differs. `--key PATH` and `--known-hosts PATH` support existing SSH credentials. SSH defaults to batch mode; pass `--ssh-password` to allow password prompts when key-based login is not configured. Transfer and verification use separate connections and may each prompt. Normal host-key checking remains enabled; establish trusted SSH access first if this is a new host. The scripts do not store passwords or private keys.

`build` uses the local Arduino CLI, Earle Philhower `rp2040:rp2040` board package, and ArduinoJson. It regenerates the homing header **inside the staging tree**, leaving existing development files untouched, and compiles for `rp2040:rp2040:rpipicow`. On this Mac it finds Arduino IDE's bundled CLI. Pass `--arduino-cli PATH` to override. Build artifacts record the source hashes and homing digest. Deploy refuses stale or missing firmware binaries. Firmware compilation stays on the Mac; the Jetson does the actual USB flashing, so no ARM Arduino toolchain is required there.

## Jetson: dependencies

After transfer, run on the Jetson:

```sh
bash ~/air-hockey-intercept/puckIntercept/setup_jetson.sh
```

Or from the Mac, if the Jetson user has passwordless sudo:

```sh
python3 puckIntercept/deploy.py setup
```

Setup installs the bundled pure-Python pySerial offline into the user site-packages directory, checks existing OpenCV/NumPy/rsync/udisks2, and adds missing dialout/video groups. No package-server or DNS access is needed when these system dependencies are already installed. It uses noninteractive sudo, so it fails visibly when sudo authorization is required. Run `sudo -v` followed by the local setup command in the same Jetson terminal in that case. Log out/back in if group membership changed. If rsync is initially missing on the Jetson, install it with `sudo apt-get install rsync` before the first deployment. A desktop OpenCV pip wheel is not required.

Inspect dependencies, camera devices, Pico USB identity and running firmware from the Mac:

```sh
python3 puckIntercept/deploy.py inspect --port /dev/ttyACM0
```

If the Pico currently has a different sketch, `inspect` can time out waiting for CONFIG; this does not prevent flashing. A blank Pico may expose only its BOOTSEL disk.

## Flash from the Jetson

Follow `gantry/MOTOR_PULLDOWNS.md`: **motor supply power must be OFF for upload**. Leave Nano and Pico USB power connected. Close serial monitors and other controller processes.

From the Mac, after physically switching motor power off:

```sh
python3 puckIntercept/deploy.py flash --port /dev/ttyACM0 --motor-power-off
```

This requests flashing **on the Jetson** through SSH; the image is not sent over a Mac-to-Pico connection. It first verifies the remote files against the deployment receipt. The Jetson validates the UF2 checksum and RP2040 chip family, selects a Raspberry Pi USB serial device, touches it at 1200 baud to request BOOTSEL, mounts the RPI-RP2 disk through udisks2 if necessary, and copies the UF2. It waits for reboot and verifies CONFIG's homing digest, homing_enabled and motor_pulldowns. No HOME or MOVE is sent by the flash/inspect commands.

Automatic USB reset depends on the old sketch responding to the 1200-baud touch. If it does not, hold BOOTSEL while reconnecting the Pico to the **Jetson**, then retry with `--port auto`. If the Nano is headless and udisks denies mounting, mount its identified RPI-RP2 partition with write access using the Jetson terminal, then retry. The script never guesses a raw block device, uses sudo for flashing, or writes other USB devices. Only one BOOTSEL board may be connected.

Directly on the Jetson, the equivalent is:

```sh
cd ~/air-hockey-intercept
python3 puckIntercept/jetson_runtime.py flash --port auto --motor-power-off
python3 puckIntercept/jetson_runtime.py inspect --port auto
```

## Run interception on the Jetson

After verified flashing, check switches with motor power off:

```sh
cd ~/air-hockey-intercept
python3 gantry/home_pico.py --port /dev/ttyACM0
```

Then test vision without motors:

```sh
python3 puckIntercept/intercept.py --config puckIntercept/jetson_camera.json --source /dev/video0 --preview
```

With wiring, directions and clearance ready for powered homing, turn motor power on and run:

```sh
python3 puckIntercept/intercept.py --config puckIntercept/jetson_camera.json --execute --port /dev/ttyACM0 --source /dev/video0 --preview --seconds 120
```

Omit `--preview` headlessly. This command actually homes, calibrates and parks before intercepting; flashing alone does none of those. Camera and controller device names should be replaced by stable by-id paths when available. Confirm the robot defends image left and that camera/gantry coordinates agree. Set tested camera resolution/FPS in `puckIntercept/jetson_camera.json` locally and deploy consistently; `stage` regenerates it from the maintained diagnostics settings with the v4l2 backend.

From the Mac, preserve generated runtime records and refresh the actual remote inventory:

```sh
python3 puckIntercept/deploy.py fetch
```

Tests use fake USB volumes and configuration replies; no physical Pico upload, switch homing or interception has yet been verified.

## Confirmed Jetson compatibility notes

The target has Python 3.6, OpenCV 4.1.1 and NumPy 1.13.3. The deployment includes pySerial 3.5 and its BSD license for offline installation. `lsblk` uses `-p -o NAME,LABEL,MOUNTPOINT` because Ubuntu 18.04 lacks the newer PATH column.

During the first hardware upload, the Pico briefly enumerated as Pico W and immediately returned to BOOTSEL while ModemManager was running. Stopping ModemManager allowed flashing and CONFIG verification to complete. It is currently stopped for this session. The setup script now installs `99-pico-gantry.rules` to exclude only the Pico W gantry USB identity from modem probing; run the updated setup script in a sudo-authorized Jetson terminal before relying on operation after reboot. This rule has been prepared but has not yet been installed or hardware-tested. After it is installed and the Pico reconnected, ModemManager can be started again if needed for other devices.

A headless SSH session may be denied permission to mount RPI-RP2. In the Jetson terminal, with motor power off, use:

```sh
sudo mkdir -p /mnt/pico
sudo mount -o uid=$(id -u),gid=$(id -g) /dev/disk/by-label/RPI-RP2 /mnt/pico
```

The uploader discovers the mounted volume by label, validates INFO_UF2.TXT, and writes there. Reboot makes that USB disk disappear. The old mount can remain stale until manually unmounted before another upload; always identify the newly connected RPI-RP2 volume by label.

The Jetson system clock was observed to be incorrect during verification. Use the Mac-side receipt's `verified_utc` for the flash verification time; the Pico/Jetson-side `flashed_utc` is based on the Jetson clock. Interception deadlines use monotonic time and do not depend on wall-clock synchronization.

## Standalone scoreboard firmware

The same build/deploy tools accept `--firmware scoreboard`. See
[scoreboard setup](../scoreboard/README.md) for the complete sequence. Build and
deploy on the Mac with that option, then use the Jetson runtime's
`flash --firmware scoreboard --port auto --motor-power-off --sudo-mount` after
`sudo -v`. Scoreboard verification listens for a valid `SCORE,1,...` report,
without sending motor commands or resetting scores. `verify` and `inspect` also
accept `--firmware scoreboard`; inspection requires no camera libraries.
The display and firmware are transferred to `~/air-hockey-intercept/scoreboard`.
This replaces the selected Pico's motor firmware and runs only score detection.

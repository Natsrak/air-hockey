# Flash corexy_pico from the Jetson

The Mac build command is `python3 puckIntercept/deploy.py build --firmware corexy_pico`, followed by `python3 puckIntercept/deploy.py deploy --key PATH`. Both the demo and switch-homing gantry UF2 images are maintained in the local ignored Jetson mirror and transferred to `~/air-hockey-intercept/firmware/`. The demo uses rp2040:rp2040:rpipicow:os=freertos and FastAccelStepper. No Arduino compiler is required on the Jetson.

Stop the continuous test with Ctrl+C. Turn the motor supply OFF; keep the Pico USB cable plugged into the Jetson. Close serial monitors. From the Jetson terminal:

```sh
cd ~/air-hockey-intercept
sudo -v
python3 puckIntercept/jetson_runtime.py flash --firmware corexy_pico --port auto --motor-power-off --sudo-mount
```

The flag --motor-power-off is your confirmation that the physical motor supply is off. The uploader verifies the RP2040 UF2/checksum, requests BOOTSEL by USB, mounts only the disk labelled RPI-RP2 (using cached sudo if udisks denies the headless session), writes the demo, waits for reboot, and requests help to verify the demo. It sends no move commands. If automatic BOOTSEL fails, hold BOOTSEL while reconnecting the Pico to the Jetson and retry. ModemManager must stay stopped unless the Pico-specific exclusion rule has been installed. A stale mount from a previous upload may require `sudo umount /mnt/pico` before retrying.

After `flashed_and_demo_help_verified`, center the paddle manually while motor power is OFF. Turn motor power ON and open:

```sh
python3 -m serial.tools.miniterm /dev/ttyACM0 115200 --eol LF
```

Enter each command separately and wait for completion:

```text
z
v 1.5
a 0.007
x 10
x -10
y 10
y -10
```

The demo does NOT HOME, its limit switches are disabled, and its ±400 mm limits are relative to the start position rather than measured table coordinates. Commands above are only 10 mm tests from a physically centered start. Sending anything during a move requests a decelerated stop. Ctrl+] exits miniterm.

To restore interception, close miniterm and turn motor power OFF again. In the Jetson terminal:

```sh
cd ~/air-hockey-intercept
sudo -v
python3 puckIntercept/jetson_runtime.py flash --firmware gantry --port auto --motor-power-off --sudo-mount
```

Wait for `flashed_and_config_verified`, then turn motor power ON and run `bash puckIntercept/run_continuous.sh`. That runner must home again because reflashing loses the homing reference. Restoring the gantry image restores the serial JSON protocol; the demo's text commands do not work with gantry firmware. Latest successful flash receipts identify which firmware was verified.

If the image copies but automatic boot verification fails, keep motor power OFF and unplug/reconnect the Pico USB cable without holding BOOTSEL. In the observed case the demo then booted normally. Verify without rewriting or resetting:

```sh
python3 puckIntercept/jetson_runtime.py verify --firmware corexy_pico --port auto
```

This prints the demo help and updates the running-firmware receipt without moving the motors. Use --firmware gantry for the analogous gantry configuration check. The underlying immediate post-flash return to BOOTSEL is not conclusively diagnosed; ModemManager was inactive in this instance.

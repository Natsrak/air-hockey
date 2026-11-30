# Neptune 3 Pro touchscreen serial test

Run these commands from the `touchscreen` folder. The test uses Python 3.6 or later and pySerial.

```sh
python3 -m pip install pyserial
python3 touch_test.py --list-ports
```

Run the port list before and after plugging in the USB-to-UART adapter. On macOS, use the newly listed `/dev/cu.*` device. Substitute its full path for the example below.

```sh
python3 touch_test.py /dev/cu.usbserial-1234
```

Tap the display to see press and release coordinates. If the display firmware emits component events, the script also prints the page and button IDs. Press Ctrl+C to turn off coordinate reporting and close the port.

Add `--blink` to flash the backlight at startup and check that the display receives commands. The test defaults to 115200 baud, as in the supplied script. If the panel is configured for 9600, use `python3 touch_test.py /dev/cu.usbserial-1234 9600 --blink`. A successful port open confirms the Mac can open the adapter. The backlight response and touch output check communication with the display.

Windows usage is `py touch_test.py COM5`, with the corresponding COM port.

## Four-button test

Use the same port and baud rate as the coordinate test.

```sh
python3 touch_test.py /dev/cu.usbserial-1234 --buttons
```

The script draws four colored quadrants numbered 1 and 2 across the top and 3 and 4 across the bottom. A touch-down prints a line such as `Button 3 pressed (x=50, y=350)`. The test defaults to a 272×480 portrait coordinate space. For a panel reporting landscape coordinates, add `--width 480 --height 272`.

Button mode hides the stock page components and clears the screen before drawing the layout. To return to the stock interface after quitting, power-cycle the standalone touchscreen. If the ELEGOO banner comes back during the test, the firmware may be redrawing it or reloading the page.

## Jetson reComputer J1010

From the ECE459 repo on your Mac, copy the script to the Jetson and log in. Use your Jetson's SSH address if it differs from the one in the project deployment guide.

```sh
ssh jetson@192.168.55.1 'mkdir -p ~/touchscreen'
scp touchscreen/touch_test.py jetson@192.168.55.1:touchscreen/
ssh jetson@192.168.55.1
```

Move the touchscreen's USB-to-UART adapter from the Mac to a USB host port on the Jetson. In the SSH session, install the Ubuntu package if pySerial is missing, then list ports.

```sh
cd ~/touchscreen
python3 -c 'import serial' || sudo apt install python3-serial
python3 touch_test.py --list-ports
```

Use the port for the touchscreen's FT232R adapter. The Mac detected this adapter with serial number `A901L8OZ`. Check the serial number if other USB serial devices are connected.

```sh
python3 touch_test.py /dev/ttyUSB0 --buttons
```

Replace `/dev/ttyUSB0` with the path from the port list. The terminal in your SSH session prints the button number and coordinates. If opening the device gives a permission error and the device belongs to the `dialout` group, run `sudo usermod -aG dialout "$USER"`, then disconnect and log in again.

For application control, the Jetson can map the four button numbers to predefined commands, check their exit status, and send a brief error message to the panel over the same serial connection. The SSH terminal can show the full error details. Text rendering can use a font already in the panel firmware or draw bitmap letters using the same commands as the test digits.

## Controller picker

The Jetson picker lists **Deterministic** first and then the `.npz` files in
`~/models`. Tap an entry and then **Launch**. **Cancel** signals the same Jetson
runner to stop the session. The picker displays startup and Pico motion faults.

If the existing picker already uses `touch_messages(report_idle=True)`, copy only
`controller_picker.py` to its directory. For a fresh installation, copy
`controller_picker.py` and `touch_test.py` to the Jetson touchscreen folder.
With the refactored runner deployed in `~/refactor`, launch the picker with
the touchscreen adapter's serial port.

```sh
python3 ~/touchscreen/controller_picker.py /dev/ttyUSB0
```

Use `--models` or `--launcher` for a different installation. The picker uses a
font already on the panel. Set `--font` to its font ID if needed. The panel
should be controlled by one picker or touch test process at a time.

An existing picker can add the same built-in entry by starting the launcher
with `CONTROLLER=deterministic` and `--trigger-mode visible`, without passing a model path. For an RL entry, use
`CONTROLLER=rl` and `MODEL=/path/to/model.npz`. The
[deterministic runner instructions](../refactor/refactor-intercept/README.md#deterministic-controller)
describe geometry verification and benchmark logging.

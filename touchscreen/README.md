# Neptune 3 Pro touchscreen serial test

Run these commands from the `touchscreen` folder. The test uses Python 3.8 or later and pySerial.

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

On the Jetson reComputer, run the same script with the port reported by `--list-ports`, for example `python3 touch_test.py /dev/ttyUSB0`. Windows usage is `py touch_test.py COM5`, with the corresponding COM port.

This first pass is a serial diagnostic. To wire up system startup, reset, and model selection later, capture the event IDs from the intended HMI controls and map them to the application actions on the Jetson.

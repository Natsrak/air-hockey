# Jetson Nano → Pico over USB (manual start)

Use a USB **data** cable from a Nano USB host port to the Pico USB connector. No GPIO UART wiring is needed. The Nano camera remains connected to a separate USB port. These examples transmit puck positions only; motor integration is a later step.

## Pico setup

The folder already has an Arduino motor-test sketch, so this receiver uses Arduino too. Open `puck_receiver/puck_receiver.ino` in Arduino IDE with the [Arduino-Pico core](https://arduino-pico.readthedocs.io/en/stable/install.html), select the correct Pico board and upload. It is a separate sketch: uploading replaces the currently installed firmware, including any motor-test firmware. This receiver does not generate motor pulses.

The receiver uses USB `Serial` rather than GPIO `Serial1`. Arduino-Pico exposes it as USB CDC serial; see its [serial documentation](https://arduino-pico.readthedocs.io/en/stable/serial.html). It does not wait for a Serial Monitor at startup.

After upload, connect the Pico to the Nano. Close Arduino Serial Monitor/Thonny or any other tool using that serial port before starting the tracker.

## Nano setup (Ubuntu 18.04)

```sh
sudo apt install python3-serial
python3 -m serial.tools.list_ports -v
ls -l /dev/serial/by-id/
```

Identify the Pico's port. It commonly appears as `/dev/ttyACM0`; use its stable `/dev/serial/by-id/...` path when available so reconnecting does not select a different board. Substitute the verified device below. For permission denied, check the serial device ownership; Ubuntu commonly uses group `dialout`. If needed:

```sh
sudo usermod -aG dialout YOUR_USER
```

Log out and back in after changing groups. Do not run the whole tracker as root to work around serial permissions.

After exporting calibration and setting the camera in `nano/runtime.json`, start manually from `nano/`:

```sh
python3 track_puck.py --config runtime.json --pico-port /dev/ttyACM0 --preview
```

Omit `--preview` when no monitor is attached. No boot service is needed. Without `--pico-port`, tracking behaves as before and pySerial is not required.

## Message format

One ASCII message per line, sent at the configured `output_hz` (default 10 Hz):

```text
PUCK,1,42,1,-12.345,20.125
```

Fields: `PUCK`, protocol version `1`, sequence number, detected flag (`0` or `1`), X in cm, Y in cm. +X points toward the bottom of the camera image; +Y points left, away from the robot goal; origin is the selected rink center. Sequence numbers increment per successful host write and restart when the tracking process restarts. They are not synchronized timestamps.

Missing puck or clean shutdown sends flag `0` and zero coordinate placeholders. **Zero coordinates alone do not mean a valid puck at the origin.** The Pico consumer must check `puckDetected` before using `puckXcm` or `puckYcm`.

The receiver replies `ACK,42` for each valid line. `latest_puck.json` and the tracker terminal include `pico_usb_sent` and `pico_ack_sequence` when USB output is enabled. The first acknowledgment may appear on the following update. `pico_usb_sent` proves only a host write; an advancing acknowledgment confirms the Pico parser is receiving messages. An old acknowledgment may remain displayed after a disconnect; it is not a link-health guarantee.

The Pico invalidates the position after 500 ms without a valid packet, including if camera capture blocks. Invalid/overlong messages also clear detection. The LED lights for a valid detected puck. These receiver variables and the LED are a communication demonstration, not a motor controller.

USB failure does not stop camera tracking. The host retries once a second, sends only the latest available position, and never queues old samples for later delivery. Writes have a 20 ms timeout, using [pySerial](https://pyserial.readthedocs.io/en/stable/pyserial_api.html). The host sends a final no-detection packet on clean shutdown; the receiver timeout covers lost cables or killed processes.

## Verify in stages

1. Upload the receiver, then close Serial Monitor and connect the Pico to the Nano.
2. Start the tracker manually with the correct serial port.
3. Move the puck: verify centimeter coordinates and an advancing `pico_ack_sequence` in the terminal.
4. Remove the puck: the Pico LED should turn off.
5. Stop the tracker or unplug the data cable: detection should clear within 500 ms (if the Pico remains powered).
6. Reconnect: the tracker should resume sending current positions without replaying earlier ones.

No firmware has been uploaded by this chat, and physical USB transfer has not yet been verified. Host tests cover encoding, missing detections, reconnection, and acknowledgments. The C++ receiver parser/timeout was tested against a desktop Arduino stub; this does not replace compiling/uploading it for the actual Pico board.

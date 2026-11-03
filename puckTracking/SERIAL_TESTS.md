# Test the team's SerialGantry before connecting motors

`trajectory_planning/serial_controller.py` is the existing host USB transport. It converts its meter-based API to millimeters, serializes one JSON object per line, writes USB bytes, and reads firmware responses. It does not generate motor STEP/DIR pulses: that remains in `gantry/`.

## Test 1: no hardware, no serial device, no pySerial installation

From the ECE459 root:

```sh
python puckTracking/test_serial_controller.py
```

The test executes the actual external client's source with an injected fake serial module. It cannot open a physical port, including if a Pico happens to be connected. Neither pySerial nor a firmware upload is needed. All files remain in `puckTracking`; the external client is read, not modified.

Checks include meter-to-mm conversion, heading, JSON/newline framing, IDs, ACCEPTED/DONE parsing with interleaved state/noise, firmware error propagation, timeout, STOP, and connection cleanup. The fake generates replies solely to test the client's parser. It does not test a C++ trajectory, USB hardware, motor drivers, or physical movement.

## First test: hardcoded start and rest arrival

The first demonstration now intentionally arrives at rest. Its MOVE omits speed and time fields, so the unchanged shared `send_move(x_m, y_m, angle_rad)` handles it correctly. Tests verify its serialized packet exactly matches the prepared contact goal. The angle still determines the contact offset; with zero terminal speed, it does not enforce an arrival velocity direction. This is a positioning/contact test rather than a reliable hit.

`puckTracking/rest_gantry.py` wraps an already constructed real or fake SerialGantry client. It does not open a port itself. Supply a known hardcoded paddle-center position in meters, physically place the paddle there while stopped, and call `initialize_start()` once. It writes SET_POS through that client's connection, waits for ACCEPTED, then verifies a stopped, homed STATE at the declared position. Waiting for STATE matters because the firmware's SET_POS acknowledgment can precede its scheduled step-counter reset. No MOVE is sent until initialization is confirmed.

`send_contact_and_wait()` then converts calibrated contact millimeters to meters once and calls the actual shared `move_and_wait`. The shared client encodes wire millimeters and handles ACCEPTED/DONE. Nonzero contact speed or an explicit arrival time is rejected by this wrapper rather than silently dropped. Motion errors request STOP and invalidate initialization. SET_POS is not repeated for each shot.

The user-specified start is now **X=0.34805 m, Y=0.3429 m** (348.05 mm, 342.9 mm). It is stored once as `start_position_gantry_m` in `configs/dry_run.json`; `RestGantry.from_settings()` uses it for SET_POS. Physically place the stopped paddle at this position before initialization. No physical connection has been made or verified yet. Initialization is not homing and cannot discover the real paddle position after boot or detect lost steps.

Run all scoped serial-initialization checks without any hardware or pySerial installation:

```sh
python -m unittest discover -s puckTracking -p 'test_*gantry.py' -v
python puckTracking/test_serial_controller.py
```

No edits to `trajectory_planning/serial_controller.py` or `gantry/` were needed. Supporting moving arrival or timed arrival through that shared API later would require an explicit extension.

## Test 2: actual Pico, motor power disconnected — later step

Once the actual hardcoded start and test setup are confirmed, connect the Pico by USB with the motor-driver power supply OFF; keep the existing motor wiring undisturbed. Run the intended `gantry/` firmware, not `corexy_pico/`. A USB-only test can check CONFIG/STATE, SET_POS, command acceptance/rejection, and the firmware's step-count state. The Pico may emit STEP/DIR pulses while driver power is off; that is not a physical motion test.

These replies must not be mistaken for measured paddle motion or position. Because there are no encoders/homing switches, step counts can advance without the physical paddle moving. Before later enabling physical motion, stop the simulated motion and redeclare a verified stopped physical position with SET_POS. Keep driver power off during flashing as specified in the repository's hardware notes.

This second test is not implemented or run by the offline test above. It requires deliberate hardware setup and a real client connection; do not run the current shared-client demo as a substitute.

## Test 3: driver/motor test — later step

Only after direction/origin checks, measured workspace, initialization, and command handling are confirmed, test a small slow movement near the center before attempting puck contact. The gantry firmware remains responsible for trajectory feasibility and braking. No current offline test authorizes or causes that physical test.

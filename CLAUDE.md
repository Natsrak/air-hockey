# Air Hockey Robot

An air hockey robot that plays against a person. A CoreXY gantry moves a mallet over the robot's half of a 54" table, and computer vision tracks the puck.

This is Patrick's senior design project (Duke ECE 459 Embedded Systems) and also his Intro to Robotics final (ME 555). The robotics demo on **12/11** is the real deadline.

## Team and ownership

| Who | Owns | Code |
|---|---|---|
| **Patrick** | Gantry, CAD, all electrical and firmware | `gantry/`, `corexy_pico/`, `pin_test/`, `gantry_uno_test/`, `upload.py`, `docs/` |
| **Jack** | CV pipeline and puck state | not in the repo yet |
| **Karstan** | MuJoCo sim, strategy, motion planning, later RL | `decision_making/`, `trajectory_planning/`, `tests/` |

**Only change Patrick's code** unless asked. Teammates' code may be read, e.g. to match the serial protocol, but don't edit it. Suggest changes to them instead.

Budget is tight. Prefer parts on Amazon (Prime shipping), and printed parts over bought ones.

Patrick is an experienced software engineer. Keep explanations of hardware and electrical behavior concrete, and flag anything that could damage hardware.

## Repo layout

- `gantry/`: **Pico W firmware**, the real game controller (Arduino sketch, rp2040 core, no FreeRTOS). Not yet run on hardware.
  - `gantry.ino`: core 0. JSON serial protocol, planning calls, state stream.
  - `motion.cpp/.h`: core 1. Custom step generation, plus the trajectory handoff from core 0.
  - `trajectory.cpp/.h`: the planner. Plain C++ with no Arduino calls.
  - `config.h`: pins, mechanics, soft walls (estimates), limits, timing.
  - `test/test_trajectory.cpp`: PC test of the planner. arduino-cli ignores this folder. Build commands are in the file header.
- `pin_test/`: Pico W 74AHCT125 check, run before the drivers are connected. It drives GP2–GP5 high one at a time (2 s high, 2 s low) and prints which one, for a multimeter on 1Y–4Y.
- `corexy_pico/`: Pico W bench test. A port of the Uno sketch's text commands (`x`, `y`, `g`, `sq`, `d`, `v`, `a`, `z`, `p`; any input stops a move) with ±100 mm limits relative to the start position. It uses FastAccelStepper (PIO step generation) as a known-good library while ramping speed by hand. Defaults are 0.05 mm/ms and 0.0003 mm/ms² (50 mm/s, 300 mm/s²).
- `gantry_uno_test/`: Uno + AccelStepper controller for bench tests and the go-to-point demo, used until the 74AHCT125 is wired. It speaks the same JSON as the Pico, limited to go-to-point: MOVE ignores heading, speed and time, moves block, and there's no state stream. It also takes text commands for debugging (`x 20`, `g x y`, `h x y`, `?`). The JSON parser is hand-rolled for flat `json.dumps` output, because ArduinoJson is too heavy for 2 KB of RAM.
- `upload.py`: compiles and uploads with arduino-cli, plus a line-based serial monitor (`pip install pyserial`). Works on Windows and macOS.
- `docs/serial-protocol.md`: **the J1010 ↔ Pico contract**. Update it whenever the firmware protocol changes.
- `docs/gantry-current-state.md`: **source of truth for the hardware**: dimensions, BOM, wiring, driver settings.
- `docs/background-design-sept.md`: early design reasoning. Partly superseded; the current-state doc wins on conflicts.
- `trajectory_planning/` (Karstan): shot planner and `SerialGantry` client (`serial_controller.py`). Works in meters and converts to mm for the wire.
- `decision_making/` (Karstan): MuJoCo physics, Blender renders, RL env, visualization.
- `tests/` (Karstan): pytest for `trajectory_planning/`.

Build and upload, from the repo root:

```
python upload.py corexy_pico --setup     # first time: board URL, rp2040 core, ArduinoJson, FastAccelStepper
python upload.py pin_test -m             # Pico W
python upload.py corexy_pico -m          # Pico W, built with FreeRTOS automatically
python upload.py gantry [-m] [-p PORT]   # Pico W
python upload.py gantry_uno_test -m      # Uno (fqbn picked automatically; --setup installs AVR + AccelStepper)
```

`upload.py` picks the FQBN per sketch (`SKETCH_FQBN`), defaulting to `rp2040:rp2040:rpipicow`. `corexy_pico` needs `rp2040:rp2040:rpipicow:os=freertos`. `--fqbn` overrides. A blank Pico shows up only in BOOTSEL mode (hold the button while plugging in), and `upload.py` finds it as a UF2 port.

## Control architecture

- **J1010** (vision + strategy) sends **goal states**: position, heading, speed and arrival time. These are JSON lines over USB serial. See `docs/serial-protocol.md`.
- **Pico core 0** plans a cubic Hermite per axis from the current *commanded* state to the goal. It checks per-motor speed and acceleration and the soft walls (including braking after arrival), then rejects or accepts. A new MOVE replaces the old one smoothly. Core 0 streams state (step counts, position, velocity) at 100 Hz.
- **Pico core 1** only steps. Every 1 ms segment it samples the trajectory, converts to motor steps, and spreads the steps evenly across the segment by busy-waiting on the µs timer. It runs with no interrupts (SysTick disabled), so serial traffic can't cause jitter.
- After arrival the mallet brakes in a straight line and holds. If the J1010 goes silent, the gantry stops inside the walls on its own.
- Motion is refused until `SET_POS` (no homing yet). On boot the Pico doesn't know where the mallet is.

## Mechanics (summary; details in docs)

- **CoreXY.**
  - Kinematics: `A = x + y`, `B = x - y`, in motor belt mm.
  - Acceleration and speed limits are per motor, so the carriage's limit is a "diamond": straight X and Y moves are fastest, and a 45° diagonal loads one motor twice as hard.
  - Check limits in motor space. The planner does.
- **Motors** sit at the front corners (toward midfield). Two stacked belt planes, GT2 9 mm belt.
- **Drive:** 40T pulley, 80 mm of belt per motor revolution. 1600 microsteps/rev gives **20 steps/mm** (0.05 mm/step).
- **Rails:**
  - Y: 2 × HGR20 900 mm, about 670 mm of travel, limited in software to the robot's half.
  - X: MGN12 700 mm with 2 blocks at about 80 mm center-to-center.
  - The mallet needs 556 mm of X travel. Only about 9 mm is spare.
- No homing yet. 3 NC lever microswitches (x min, x max, y min) are being added. Firmware support exists, but each switch is off in the config until wired. AS5600/MT6701 encoders will come later to detect lost steps.

## Electronics

- **Motors:** 2 × 57STH56-2006A (NEMA 23, 6-wire, 2.0 A), wired half-coil.
- **Drivers:** DM542T (logic switch set to 5V) and DM542TE.
  - 1600 pulses/rev, about 1.7 A RMS.
  - Inputs are optocouplers that need about 10–15 mA.
  - Minimum pulse width is 2.5 µs (the firmware uses 5 µs). DIR must be set at least 5 µs before the step pulse (the firmware uses 10 µs).
- **Supply:** 36.0 V, 10 A. The drivers are rated up to 50 V max.
- **Power order:** controller on first, 36 V last. Turn off in reverse. Never connect or disconnect a motor while powered.

### Controllers

- **Raspberry Pi Pico W (RP2040):** the target controller. It's the W, not the plain Pico.
  - Board package: Earle Philhower arduino-pico, `--fqbn rp2040:rp2040:rpipicow`. Not the Arduino Mbed core.
  - The W's radio (CYW43) is initialized at boot and uses one PIO block. GP23–25 and GP29 belong to the radio, and the onboard LED is on the radio chip, not a GPIO.
  - **Pin map** (GPIO → 74AHCT125 input):

    | GPIO | Signal | Buffer |
    |---|---|---|
    | GP2 | motor A STEP | 1A → 1Y |
    | GP3 | motor A DIR | 2A → 2Y |
    | GP4 | motor B STEP | 3A → 3Y |
    | GP5 | motor B DIR | 4A → 4Y |

  - **Reserved, don't use:** GP0/GP1 (UART), GP6–GP9 (two I2C buses for the encoders), GP26–GP28 (analog).
  - **Limit switches, GP10–GP12:** NC lever switches wired GPIO → switch (C and NC terminals) → GND, with a pull-up. Closed reads LOW. Pressed or a broken wire reads HIGH, and both count as a trip, so the wiring fails safe.
    - Configured in a table at the top of `corexy_pico.ino` and in `gantry/config.h`. Each entry has the pin, the axis and direction it guards, and an `on` flag. All three default to off until wired, because an unwired pin reads as tripped.
    - A switch only blocks travel *toward* it: moves away are allowed, so the carriage can back off.
    - `corexy_pico`: a trip stops dead with `forceStopAndNewPosition()`. Plain `forceStop()` would run ~20 ms of queued steps first. The `l` command prints the switch states.
    - `gantry/`: core 1 checks the switches between steps and stops dead. Core 0 sends `ERROR limit_switch`, clears `homed` and refuses MOVEs until `SET_POS`.
    - They're not homing yet, just protection.
  - No encoders yet. Don't add encoder code until asked.
- **`gantry/` on the Pico:**
  - Library: ArduinoJson v7. In `gantry.ino`, `ARDUINOJSON_USE_DOUBLE` must be defined on a line with no trailing comment, because ArduinoJson token-pastes it.
  - Step generation is custom (core 1 busy-loop), not AccelStepper or FastAccelStepper. AccelStepper can't reach game speeds.
  - Targets are about 2 m/s and 15–25 m/s², which is about 40k steps/s per motor. A hard cap of 50 steps/ms per motor is enforced in `motion.cpp`.
- **FastAccelStepper on the Pico (`corexy_pico/`)**, from its source (v2.0.1, `src/pd_pico/`):
  - It **needs FreeRTOS**: build with `rp2040:rp2040:rpipicow:os=freertos`, or `FreeRTOS.h` errors out. Its ramp generator is a FreeRTOS task, so wait loops must `delay(1)` or they starve it.
  - Each stepper is a PIO state machine. STEP and DIR can be any GPIO below 32, and they don't need to be consecutive. FastAccelStepper claims a whole PIO block (its program fills all 32 instruction words). On the W, the radio has part of one block, which leaves the other for the steppers. If `stepperConnectToPin` returns null, that's the cause.
  - Up to 200k steps/s total.
  - STEP is a 50% square wave, so pulse width isn't settable: high time is half the step period (10 µs at 50k steps/s, well over the DM542's 2.5 µs).
  - **Direction delay must be set:** `setDirectionPin(pin, true, delay_us)`. With no delay, DIR changes about 50 ns before the step edge, which violates the DM542's 5 µs setup time. The minimum delay on the Pico is 200 µs (smaller values round up), so every reversal pauses about 0.2 ms.
- **Pico → driver signal level:**
  - Use a **74AHCT125** buffer, powered from VBUS 5 V.
  - OE pins tied to GND. Non-inverted logic: Pico HIGH = opto on.
  - Pico GPIOs float during reset, upload and boot, and so do the buffer inputs. A 10 kΩ pull-down on each of 1A–4A keeps the drivers from seeing stray steps. Until those are fitted, keep the 36 V off while flashing.
  - Do **not** use the TXS0108E (CJMCU-0108) boards or the BSS138 boards. They're too weak, and the BSS138 sinking wiring routes the opto current through the Pico.
- **Arduino Uno:** bench testing with `gantry_uno_test/`.
  - AccelStepper tops out around 100–125 mm/s with 2 motors.
  - Driver PUL−/DIR− go to Uno GND, never to the 36 V ground.
- **Vision:** Jetson Nano (reComputer J1010) or Pi 3B with an Arducam OV9281 (mono, global shutter).

## Expected limits

The real top speed and acceleration will be set by the motors' torque dropping at high RPM: 2 m/s is about 1500 RPM. They won't be set by step generation on the Pico. Measure the stall limits on the Pico (raise them with the `LIMITS` command) before tuning strategy. Firmware defaults are 1.5 mm/ms motor speed and 0.011 mm/ms² motor acceleration, with X/Y acceleration limits of 0.011/0.007 mm/ms² (11/7 m/s²).

## Conventions

- Units on the wire and in user-facing commands: mm, ms, mm/ms (= m/s), mm/ms². This matches Karstan's `units.py`, and every JSON key carries its unit suffix. Inside the Pico firmware (planner, `config.h`), speeds are mm/s and times s; `gantry.ino` converts at the protocol boundary. `trajectory_planning/` works in meters and converts.
- Table frame: origin at a corner of the playing surface on the robot's end, x across, y toward the opponent. Angles are from +x toward +y.
- Gate all motion behind the software walls. Without homing, a direction bug drives the carriage into the frame. Check `SWAP_XY` / `X_SIGN` / `Y_SIGN` in `config.h` with small moves at low limits first.
- Keep the motion layer (step generation, kinematics, limits) separate from strategy and vision input.
- Keep `trajectory.cpp` free of Arduino calls so the PC test keeps building.

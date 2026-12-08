# Air Hockey Robot

An air hockey robot that plays against a person. A CoreXY gantry moves a mallet over the robot's half of a 54" table, a camera tracks the puck, and an RL policy trained in MuJoCo picks the mallet's target.

This is Patrick's senior design project (Duke ECE 459 Embedded Systems) and his Intro to Robotics final (ME 555), and Karstan's ML-class final (ECE 386/CS 372) with Jonah. The robotics demo was on 12/8.

## Team and ownership

| Who | Owns | Code |
|---|---|---|
| **Patrick** | Gantry, CAD, electrical, firmware, benchmarks, touchscreen home screen | `src/refactor/refactor-movement/gantry/`, `src/benchmarking/`, `docs/` |
| **Jack** | Vision and the Jetson runtime | `src/refactor/` (vision, intercept, homing) |
| **Karstan** | MuJoCo sim, RL training, cluster, deterministic controller | `src/decision_making/`, `src/tools/` |
| **Jonah** | Interactive/self-play simulators, Campaigns 3–5 | `src/decision_making/` |

**Only change Patrick's code** unless asked. Teammates' code may be read, e.g. to match the serial protocol, but don't edit it. Suggest changes to them instead.

Budget is tight. Prefer parts on Amazon (Prime shipping), and printed parts over bought ones.

Patrick is an experienced software engineer. Keep explanations of hardware and electrical behavior concrete, and flag anything that could damage hardware.

## Repo layout

The layout follows the ML course's required structure. Start from `README.md` and `SETUP.md`.

- `src/` — all code. **Run Python from `src/`** (packages import each other by name).
  - `refactor/`: the live Jetson runtime and the live Pico firmware (`refactor-movement/gantry/`, built and flashed with `refactor-movement/movement.py build|flash`). Deployed to the Jetson as `~/refactor`.
  - `touchscreen/`, `benchmarking/` (K1–K6), `tools/`: also mirrored on the Jetson as `~/touchscreen`, `~/benchmarking`, `~/tools`.
  - `decision_making/`: MuJoCo physics, RL environments, PPO, cluster campaigns, NumPy export, viewers (shared look in `visualization/theme.py`).
- `models/`: trained `.pt` / `.npz` policies (`~/models` on the Jetson).
- `data/`: benchmark results, training campaign records, wall-bounce study.
- `videos/`, `notebooks/`, `docs/`.
- `docs/serial-protocol.md`: **the Jetson ↔ Pico contract**. Update it whenever the firmware protocol changes.
- `docs/gantry-current-state.md`: **source of truth for the hardware**: dimensions, BOM, wiring, driver settings.
- `docs/ARCHIVE.md`: what the Dec 2026 cleanup removed (bring-up sketches, old firmware, `puckIntercept/`, etc.); all of it is on `main` at `8a551c3`.

## Control architecture

- **J1010** (vision + strategy) sends **goal states**: position, heading, speed and arrival time. These are JSON lines over USB serial. See `docs/serial-protocol.md`.
- **Pico core 0** plans a cubic Hermite per axis from the current *commanded* state to the goal. It checks per-motor speed and acceleration and the soft walls (including braking after arrival), then rejects or accepts. A new MOVE replaces the old one smoothly. Core 0 streams state (step counts, position, velocity) at 100 Hz.
- **Pico core 1** only steps. Every 1 ms segment it samples the trajectory, converts to motor steps, and spreads the steps evenly across the segment by busy-waiting on the µs timer. It runs with no interrupts (SysTick disabled), so serial traffic can't cause jitter.
- After arrival the mallet brakes in a straight line and holds. If the J1010 goes silent, the gantry stops inside the walls on its own.
- On boot the Pico doesn't know where the mallet is; motion is refused until it is homed on the limit switches (`src/refactor/refactor-homing/README.md`).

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
- Homing uses 4 NC lever microswitches (X then Y). No encoders; AS5600/MT6701 encoders could later detect lost steps.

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
  - **Limit switches:** GP17 top_left (y_min), GP16 top_middle (x_min), GP13 top_right (y_max), GP11 bottom_middle (x_max); GP10 is not wired. NC lever switches wired GPIO → switch (C and NC terminals) → GND, with a pull-up. Closed reads LOW. Pressed or a broken wire reads HIGH, and both count as a trip, so the wiring fails safe.
    - Configured in `gantry/homing_settings.json`, generated into `homing_config_generated.h` (`generate_homing_config.py`).
    - A trip stops steps at once; recovery backs off until the switch releases plus 5 mm; after a +X/+Y trip play pauses until a re-home.
  - No encoders yet. Don't add encoder code until asked.
- **Pico firmware (`src/refactor/refactor-movement/gantry/`):**
  - Library: ArduinoJson v7. In `gantry.ino`, `ARDUINOJSON_USE_DOUBLE` must be defined on a line with no trailing comment, because ArduinoJson token-pastes it.
  - Step generation is custom (core 1 busy-loop), not AccelStepper or FastAccelStepper. AccelStepper can't reach game speeds.
  - Targets are about 2 m/s and 15–25 m/s², which is about 40k steps/s per motor. A hard cap of 50 steps/ms per motor is enforced in `motion.cpp`.
- **Pico → driver signal level:**
  - Use a **74AHCT125** buffer, powered from VBUS 5 V.
  - OE pins tied to GND. Non-inverted logic: Pico HIGH = opto on.
  - Pico GPIOs float during reset, upload and boot, and so do the buffer inputs. A 10 kΩ pull-down on each of 1A–4A keeps the drivers from seeing stray steps. Until those are fitted, keep the 36 V off while flashing.
  - Do **not** use the TXS0108E (CJMCU-0108) boards or the BSS138 boards. They're too weak, and the BSS138 sinking wiring routes the opto current through the Pico.
- **Vision:** Jetson Nano (reComputer J1010) with an Arducam 2.3 MP global-shutter color USB 3.0 camera, YUYV 1280×720 at 120 fps.

## Expected limits

The real top speed and acceleration will be set by the motors' torque dropping at high RPM: 2 m/s is about 1500 RPM. They won't be set by step generation on the Pico. Measure the stall limits on the Pico (raise them with the `LIMITS` command) before tuning strategy. Firmware defaults are 1.5 mm/ms motor speed and 0.011 mm/ms² motor acceleration, with X/Y acceleration limits of 0.011/0.007 mm/ms² (11/7 m/s²).

## Conventions

- Units on the wire and in user-facing commands: mm, ms, mm/ms (= m/s), mm/ms². Every JSON key carries its unit suffix. Inside the Pico firmware (planner, `config.h`), speeds are mm/s and times s; `gantry.ino` converts at the protocol boundary. `decision_making/` works in meters and converts.
- Table frame: origin at a corner of the playing surface on the robot's end, x across, y toward the opponent. Angles are from +x toward +y.
- Gate all motion behind the software walls. A direction bug drives the carriage into the frame. Check `SWAP_XY` / `X_SIGN` / `Y_SIGN` in `config.h` with small moves at low limits first.
- Keep the motion layer (step generation, kinematics, limits) separate from strategy and vision input.
- Keep `trajectory.cpp` free of Arduino calls so the PC test keeps building.

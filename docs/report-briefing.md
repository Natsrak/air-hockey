# Air hockey robot: briefing for the project report

This briefing is for a Claude agent helping Patrick Zheng write the final report. It covers what the hardware and firmware assistant learned while working with Patrick from 2026-10-27 to 2026-12-05. It combines the repo docs, the git history, and the engineering sessions: decisions, measurements, debugging and their outcomes.

**How much each fact can be trusted.** Each important fact is tagged:

- **[measured]**: Patrick or the team measured it on the real hardware.
- **[tested]**: it ran on the hardware and worked, but wasn't pushed to its limit.
- **[design]**: it comes from code, a datasheet or a plan, and hasn't been checked on hardware.
- **[analysis]**: estimated or reasoned by the assistant. Present it as an estimate, not a result.

Where the repo docs disagree with each other, this briefing says which one is current. When in doubt, check the file named in that section. Don't invent numbers that aren't here or in the repo.

---

## 1. Project at a glance

- **What:** an autonomous air hockey robot that plays a person on a 54" home air hockey table.
  - A **CoreXY gantry** moves a mallet ("paddle") over the robot's half of the table.
  - A **camera on a Jetson** tracks the puck.
  - A **strategy layer** (reinforcement-learning policies, or a deterministic shot planner) picks targets.
  - A **Raspberry Pi Pico W** plans and executes the motion.
- **Courses:** Duke ECE 459 (Embedded Systems) senior design, and Patrick's ME 555 (Intro to Robotics) final project.
- **Deadline:** the robotics demo moved to **2026-12-08**. CLAUDE.md still says 12/11, which is out of date.
- **Team and ownership:**

| Person | Role | Code |
|---|---|---|
| **Patrick Zheng** | Gantry mechanics, CAD, all electrical (including the controller PCB), original Pico firmware. Since about 11/11 he works on hardware only, and teammates own the code. | `gantry/`, `corexy_pico/`, `pin_test/`, `gantry_uno_test/`, `upload.py`, `docs/`, plus `touchscreen/home_screen.py` and `music_player.py` (12/4) |
| **Jack (jak137)** | Computer vision, puck tracking and interception, and the "refactor" runtime that now runs the robot. He also ported and extended the Pico firmware (homing, limit-switch interrupts and recovery), and wrote the first touchscreen tools. | `puckTracking/`, `puckIntercept/`, `refactor/`, `touchscreen/touch_test.py`, `model_picker.py` |
| **Karstan Bock** | MuJoCo simulation, RL training (campaigns, transfer learning, match environments), trajectory planning, deterministic controller benchmarking, stall recovery, the scoreboard firmware and integration, and the touchscreen controller picker | `decision_making/`, `trajectory_planning/`, `tests/`, parts of `refactor/` (e.g. `scoreboard_io.cpp`, `stall.py`), `touchscreen/controller_picker.py` |
| **Jonah** | Interactive simulator, extra training campaigns (12/1) | `decision_making/` |

- **Budget:** tight. Parts came from Amazon Prime and the stockroom/makerspace, and printed parts were preferred over bought ones.

---

## 2. System architecture

```
 Camera (USB, MJPEG) ──► Jetson Nano (reComputer J1010)
                           • vision: calibrate on 5 blue dots, track red puck (HSV)
                           • controller: RL policy (.npz) or deterministic planner
                           • runner: refactor/run_continuous.sh → intercept.py
                           • touchscreen UI (home_screen.py) launches/stops the runner, plays music
                              │  USB serial, JSON lines (goal states down, 20–100 Hz state up)
                              ▼
                         Pico W (RP2040), controller PCB
                           • core 0: protocol, cubic-Hermite planner, limit checks, scoreboard I/O
                           • core 1: 1 ms step-generation loop, interrupts off
                              │ GP2–GP5 → 74AHCT125 (3.3 V → 5 V)
                              ▼
                         2 × DM542T/DM542TE drivers (36 V) → 2 × NEMA 23 → GT2 belts → CoreXY carriage
                         6 NC limit switches → Pico GPIO (homing + protection)
                         Stock scoreboard ↔ Pico (power/reset buttons, IR goal-sensor taps)
 Touchscreen (Neptune 3 Pro panel) ◄── FT232R USB-UART ── Jetson
 USB speakers (ALSA card "Audio") ◄── Jetson
```

The main design idea is that **the Jetson sends goal states**: a position, an arrival heading, an arrival speed and an arrival time. The Pico plans a smooth trajectory from where it is *currently commanded* to be, so a new goal every camera frame blends smoothly into the motion already under way. The motion layer (steps, kinematics, limits) is kept separate from strategy and vision.

---

## 3. Mechanical design

Source: `docs/gantry-current-state.md`, last updated 11/15.

### Table [measured]

| | in | mm |
|---|---|---|
| Playing surface (early measure) | 52.75 × 25.8 | 1340 × 655 |
| Playing surface (refactor `homing_settings.json`, used in the code now) | | 660.4 × 1348.74, centerline at y = 674.37 |
| Floor to surface | 32.4 | 823 |
| Goal mouth | 6.375 | 162 |
| Mallet / puck diameter | 3.9 / 2.2 | 99 / 56 |

The mallet plus the puck span 155 mm against a 162 mm goal mouth, so a mallet parked at the goal center already blocks most straight shots. That observation shaped the defensive strategy discussion [analysis].

### CoreXY gantry [design, built]

- **Motor placement:** the motors are at the front corners (toward midfield) and the idlers at the back corners. That way the belt cross-runs pass behind the goal, not across the table.
- **Kinematics:** `A = x + y`, `B = x − y`, in belt mm. Speed and acceleration limits apply **per motor**, so the carriage's envelope is a diamond:
  - Pure X or pure Y moves share the load equally between the two motors and are fastest.
  - A 45° diagonal turns only one motor, so it loads that motor twice as hard.
  - For the same distance, a diagonal is about 1.19× slower.
- **Belts:** GT2, 9 mm wide, in two stacked planes.
- **Pulleys and resolution:** 40T drive pulleys give 80 mm of belt per motor revolution. At 1600 microsteps/rev that's **20 steps/mm (0.05 mm/step)**.
- **Idlers:** 4 axles with 2 idlers each, on fully threaded M5 bolts.
- **Tensioning:** sliding printed motor mounts with a tension screw.
- **Rails:**
  - **Y:** 2 × HGR20, 900 mm, 2 blocks each at 150 mm spacing. The spacing was shortened to fit the printer bed. About 670 mm of travel, limited in software to the robot's half.
  - **X:** MGN12, 700 mm, 2 blocks about 80 mm apart. About 565 mm of travel against the 556 mm needed, so only about 5 mm spare per side.
- **Frame:** 2020 extrusion. The beam is 80/20 1515 (imperial) from the makerspace.
- **Printed parts:** end plates, the carriage, motor mounts, idler mounts, table brackets and limit switch mounts. Anything under belt tension or near the motors should be PETG/ABS, not PLA.

### Belt loosening (an open mechanical issue) [measured symptom, analysis of causes]

The belt loosened after runs at high settings. The ranked suspects:

1. PLA motor-mount sleds creeping, since the motors run hot. Fix: PETG/ABS mounts, a jam nut on the tension screw, and a clamp bolt.
2. The belt slipping in the carriage clamp. Fix: toothed inserts, or fold the belt back on itself.
3. A pulley grub screw slipping. Fix: tighten it on the shaft flat, with threadlocker.
4. Belt teeth jumping.
5. Printed idler spacers compressing.

Gluing the belt into the clamp was advised against: it bonds poorly to polyurethane and creates a fatigue point.

Diagnostic method suggested: mark the belt, sleds and pulleys with marker lines and see which mark moves.

The belt is also why the acceleration limits weren't pushed further (§6).

---

## 4. Electrical design

### Motors and drivers [measured or set]

- **Motors:** 2 × 57STH56-2006A (NEMA 23, 6-wire, 2.0 A), wired half-coil.
  - Measured about 1.8 Ω per half-coil and about 3.3 Ω per full coil. Both motors are identical.
  - Wiring: A+ black, A− yellow, B+ red, B− white. Green and blue are insulated and unused.
- **Drivers:** one DM542T (logic switch set to 5 V) and one DM542TE.
  - 1600 pulses/rev, about 1.7 A RMS, idle current at full (so the parked mallet resists hits).
  - Inputs are optocouplers needing about 10–15 mA.
  - Timing requirements: STEP pulse ≥ 2.5 µs (the firmware uses 5 µs), and DIR set ≥ 5 µs before the step edge (the firmware uses 10 µs).
- **Supply:** 36.0 V, 10 A. It's trimmed below the drivers' 50 V maximum to leave headroom for regenerated voltage.
- **Mains:** C14 inlet with switch and fuse, and a grounded frame.
- **Power order:** controller first, 36 V last; off in reverse. Never plug or unplug a motor while it's powered.
- **Microstepping choice:** kept at 1600. Higher settings add smoothness, not torque. At 2 m/s, 1600 needs 40k steps/s per motor, while 6400 would need 160k.

### Logic-level interface [measured]

- **Buffer:** the Pico's 3.3 V GPIOs drive a **74AHCT125** buffer powered from VBUS (5 V), with OE tied low and non-inverted logic. The buffer outputs drive the drivers' PUL+/DIR+, and PUL−/DIR− go to logic ground.
- **Rejected parts:**
  - The stockroom's TXS0108E (CJMCU-0108) boards are too weak to drive the optocoupler current.
  - The BSS138 boards are also too weak, and they route the optocoupler current through the Pico.
- **Bring-up (10/29):**
  - `pin_test` toggles GP2–GP5 one at a time.
  - First result: 1Y always low and 4Y always high. Diagnosed as a bad chip-to-breadboard connection.
  - After the fix, all 4 outputs measured **4.7 V** into the drivers.
- **Pin map:** GP2 = A STEP, GP3 = A DIR, GP4 = B STEP, GP5 = B DIR.
- **Known gap:** there are no 10 kΩ pull-downs on the buffer inputs yet. The Pico's GPIOs float during reset or flashing, so the drivers can see stray steps. Practice: keep the 36 V off while flashing. Later firmware enables the internal pull-downs, and `verify` checks them.

### Controller PCB (Patrick's design) [design; details from the schematic shared on 12/3]

The Pico W sits on headers. The connectors:

| Connector | Purpose |
|---|---|
| J1 | Motor-signal side. Pins 4–7 are a place to plug GP2–GP5 pull-downs. |
| J2 | Pico breakout: pin 10 = RUN, pin 8 = GND, pin 16 = 3V3, pin 17 = 3V3_EN, pin 18 = GND, pin 20 = VBUS |
| J3/J4 | Driver signal connectors |
| J9–J14 | Six limit switches |
| J15 | Scoreboard power (Pico 3V3 and GND) |

Scoreboard signals added in the PCB update (12/1):

- RESET button on GP18, POWER button on GP19. Both are active-high through 1 kΩ.
- The two IR goal-sensor taps go through 10 kΩ into GP26/GP27 (ADC).
- C1 (100 nF) is only the buffer's decoupling capacitor. As designed, the board has no bulk capacitance and no input protection on the switch lines. This matters for §9.

### Limit switches [measured wiring; partly tested]

- **Wiring:** NC lever microswitches, wired GPIO → C terminal, NC terminal → GND, with a pull-up. Normal reads LOW. Pressed **or a broken wire** reads HIGH. Both count as a trip, so the wiring fails safe.
  - Patrick proposed this wiring and the assistant agreed (11/2).
  - Advice at the time: add 4.7–10 kΩ external pull-ups to 3V3 (never 5 V), and mount switches with stopping room. Braking from 1.5 m/s at 5 m/s² takes about 225 mm, so a switch is a backstop that stops the motors dead, not a brake.
- **Original plan:** 3 switches (x_min, x_max, y_min) on GP10–GP12.
- **Current install, from `refactor/refactor-movement/gantry/homing_settings.json`:** 6 switch positions.

| Name | GPIO | Guards | Installed |
|---|---|---|---|
| top_left | 17 | y_min (home reference for Y) | **yes** |
| top_middle | 16 | x_min (home reference for X) | **yes** |
| top_right | 13 | y_max | **yes** |
| bottom_middle | 11 | x_max | **yes** |
| bottom_left | 10 | y_min | no |
| bottom_right | 12 | y_max | no |

- **4 switches are installed** (Patrick, 12/5): top_left, top_middle, top_right and bottom_middle. So each end of each axis has exactly one switch.
- The repo's `homing_settings.json` is out of date: it still marks bottom_left as installed. Patrick believes the Jetson's deployed build matches the 4-switch layout. Describe the 4-switch layout in the report.
- The layout originally planned 6 positions, with paired Y switches at each Y end. The second switch of each pair was dropped.
- **Measured safe workspace** (mallet center, mm), from the switch endpoints: **x 54.864–608.076, y 55.245–639.445**. The 5 mm inset was removed on 11/18.

### Scoreboard [measured where marked]

- **What it is:** the table's stock electronic scoreboard. It has its own display, POWER and RESET buttons, and IR break-beam goal sensors. It originally ran on 2×AAA, and now runs from the Pico's 3V3 via J15.
- **Goal-sensor line voltages:**
  - About 0.13–0.15 V while on with the beam clear [measured: 0.13 V on GP27 by Patrick on 12/4; 0.146 V in `scoreboard/README.md`].
  - About 0.61 V with a puck blocking the beam [README].
  - **3.3 V when the scoreboard is off** [measured 12/4]. This is a soft off: the line is pulled up from the always-on 3.3 V.
- **ADC readings during commissioning** [measured, from the refactor-movement README]:
  - Standby about 4000 counts, clear 214–254, blocked 837–846.
  - Commissioned cutoffs: off ≥ 3400, on ≤ 1500.
- **A Pico chip reset (RUN pin, watchdog, reflash) doesn't cut 3.3 V** [analysis, from the Pico W design]. The scoreboard's 3.3 V comes from a regulator separate from the RP2040, so the display stays on. Only losing USB power turns it off.

### Power budget notes [analysis]

- The Pico's 3V3 pin is good for about 300 mA total, shared with the RP2040 and radio, which leaves about 150–200 mA for external loads. A battery-powered scoreboard is probably well under that.
- **⚠ The batteries must stay out whenever J15 is connected.** Otherwise they back-feed the Pico's 3.3 V rail. The RP2040's absolute maximum is 3.63 V.

---

## 5. Firmware

### Original game firmware: `gantry/` (Patrick, 10/27–11/1) [design; later ported]

- **Platform:** Arduino sketch for the Pico W, using the Earle Philhower arduino-pico core, with no RTOS and ArduinoJson v7.
- **Core 0** handles the JSON serial protocol and planning, and streams state at 100 Hz.
- **Planner (`trajectory.cpp`):**
  - Plain C++, unit-tested on a PC.
  - Plans a **cubic Hermite per axis** from the current *commanded* state, about 3 ms ahead, to the goal state: position, velocity along a heading, and arrival time.
  - Checks per-motor speed and acceleration, and checks the soft walls, *including the braking distance after arrival*.
  - Then accepts or rejects. A rejected move leaves the previous motion running unchanged.
  - After arrival, the mallet brakes in a straight line at full deceleration and holds.
- **Core 1** only generates steps:
  - Every 1 ms segment it samples the trajectory, converts to motor steps, and spreads them evenly across the segment by busy-waiting on the µs timer.
  - SysTick and interrupts are off, so serial traffic can't cause step jitter.
  - Hard cap: 50 steps/ms per motor (2.5 m/s).
- **Why custom step generation:** AccelStepper can't reach game speed. On the Uno it tops out around 100–125 mm/s with 2 motors.
- **Rest-to-rest sizing:** for a move where the busier motor travels D in time T:
  - Peak acceleration is `6D/T²`, and peak speed is `1.5D/T`.
  - So the fastest time is `T = max(√(6D/a_max), 1.5D/v_max)`.
  - That's about 22% slower than an ideal bang-bang profile. A trapezoidal profile is possible future work.
- **Safety:** motion is refused until the position is known: `SET_POS` at first, and homing in the refactor.
- **No watchdog on the Pico.** The firmware never times out on host silence. It stays safe by construction: every accepted trajectory ends in a straight-line brake and hold that the planner has checked stays inside the walls. So if the host goes silent, the current move finishes, brakes and holds. The mallet stops wherever that move ends, not at a park position.
- **The 120 ms watchdog is on the Jetson** (`refactor/refactor-movement/worker.py`, `watchdog_ms` in `settings.json`). The serial worker raises a `motion_fault` in three cases: the policy/camera loop hasn't given it a heartbeat, no Pico state frame has arrived, or a MOVE hasn't been ACCEPTED, each within 120 ms. A MOVE accepted after the deadline also counts. On a fault, the worker drops the queued and pending moves, then sends `STOP` with `preserve_limit_recovery`. The Pico plans a full-deceleration straight-line stop from its current commanded state. It refuses only if a limit recovery is active (`limit_recovery_active`), or if braking straight would cross a wall (`stop_leaves_bounds`). In that second case the current path continues to its own checked stop. The runner then pauses and needs fresh idle, homed telemetry before parking. If USB itself is dead, the STOP never arrives, and the fallback is the Pico's own end-of-trajectory brake. The code calls this "not a hardware watchdog".

### Serial protocol (`docs/serial-protocol.md`) [design, in use]

- One JSON object per line over USB CDC. Units are mm, ms, mm/ms (= m/s) and mm/ms², and every key carries a unit suffix.
- **Commands:** `MOVE {x_mm, y_mm, angle_rad?, v_mm_ms?, t_ms?}`, `STOP`, `SET_POS`, `LIMITS`, `CONFIG`, `STATE`, `STREAM {hz}`. The refactor adds `HOME`, `SCORE_STATE` and trajectory tracing.
- **Replies:** `ACCEPTED` (with the planned `t_ms`), `DONE`, `PREEMPTED`, `ABORTED`, and `ERROR` with a reason:
  - planning: `too_fast`, `too_hard`, `out_of_bounds`, `no_solution`, `too_late`;
  - state: `not_homed`, `limit_switch`;
  - plus others.
- **State stream fields:** `t_ms` (ms since Pico boot; this became the key diagnostic in §9), step counts `a`/`b`, x/y, planned velocity, `moving`, `homed`, `move_id`, limit bits, and a fault counter.

### Bench and test sketches

- **`gantry_uno_test/`** (10/28): an Uno + AccelStepper version for the first "go to one point" demo, before the buffer chip arrived. It speaks the same JSON, has a hand-rolled parser because the Uno has only 2 KB of RAM, and its moves block.
- **`pin_test/`**: buffer check with a multimeter.
- **`corexy_pico/`**:
  - Originally a FastAccelStepper (PIO) port of the Uno text commands: `x`, `y`, `g`, `sq`, `d`, `v`, `a`, `z`, `p`, `l`. It needs FreeRTOS, and DIR delay must be set (minimum 200 µs on the Pico).
  - **The teammates later rebuilt it on the same motion engine as the game firmware.** It now requires homing (`h`) and has separate `ax`/`ay`. CLAUDE.md still describes the old FastAccelStepper version.
- **`upload.py`**: arduino-cli wrapper and serial monitor. It picks the FQBN per sketch and works on Windows and macOS.

### Refactored firmware: `refactor/refactor-movement/gantry/` (Jack and Karstan, Nov–Dec) [deployed]

Jack and Karstan both worked on homing. Karstan wrote the scoreboard files. Check `git log` for finer credit.

This is the firmware the robot actually runs. It keeps the same planner and core split, and adds:

- **Switch-based HOME**: X then Y. It seeks at 30 mm/s, latches at 3 mm/s, backs off at 15 mm/s, with a 5 mm clearance. Settings are generated from `homing_settings.json`.
- **Interrupt-based limit stopping.** On a trip, the firmware stops immediately and attempts HOME once.
- **Debounce:** 2 ms in normal motion (`limit_debounce_us` must match the Jetson settings), and 20 ms during homing. During HOME, glitches shorter than 5 ms are rejected.
- **A `move_y_floor` capability**, so the host can set a lower Y bound.
- **Trajectory tracing:** the ACCEPTED reply can carry the committed polynomial pieces.
- **Separate X and Y acceleration limits.** Defaults are 1.5 m/s, ax 11 m/s² and ay 7 m/s². The per-axis hard cap was raised to 20 m/s² on 11/15.
- **Scoreboard I/O** (`scoreboard_io.cpp`, `scoreboard_game.h`, `goal_detector.h`):
  - **Goal detection:** at least 3 ms at ≥ 0.40 V counts a goal. Then a 1 s lockout, and re-arm after 200 ms at ≤ 0.25 V.
  - **Power detection:** both ADC channels must agree for 100 ms.
  - **Button presses:** 150 ms, released by a hardware alarm.
  - **At boot:** if the scoreboard reads on, the firmware presses RESET (zeroing it). If it reads off, it presses POWER.
  - **At 9 goals:** the firmware declares a win, holds 2 s, then presses RESET.
  - **If power drops mid-game:** it goes Offline and waits for a manual reset.
  - Events are nested in state frames.
- **Flashing from the Jetson:** `flash_pico.sh` / `movement.py flash`, with checksum-verified UF2 and automatic BOOTSEL entry.

---

## 6. Motion limits: measurement and analysis

### Timeline of the numbers

| Date | Test | Result |
|---|---|---|
| 11/1 | FastAccelStepper `corexy_pico`, demo for the instructor | Speed 1.5 m/s per motor. Acceleration stalled near **5 m/s²** per motor. FastAccelStepper holds full acceleration for the whole speed-up, so this isn't comparable with later numbers. [measured] |
| 11/15 | New planner in `corexy_pico` text mode. 200 mm out-and-back moves, checked against a tape mark. | **v = 1.5 m/s, ax = 11 m/s², ay = 7 m/s²** passed. [tested] |

**These are tested-and-passing values, not stall limits.** Patrick stopped there because the belt was starting to loosen. Y is lower because Y moves carry the whole beam. The RL models were trained at 1.5 m/s and 7 m/s².

### Test method (useful for the report's methods section)

1. Home the gantry, then put a tape mark at the carriage and zero there.
2. Do long X-only (or Y-only) moves out and back, then return to zero.
3. Check the mark. A miss, buzzing or a belt click means lost steps.
4. Raise one limit at a time.
5. Run the game at about 70–80% of the first failing value.

Important subtlety [analysis]: the planner's cubic has no cruise phase, so when the speed limit sets a move's duration, the peak acceleration falls below the limit being tested. Test acceleration with moves short enough (e.g. 200 mm) that the speed limit never binds.

### Analysis worth reporting [analysis]

- **Acceleration matters more than top speed.** The speed limit only binds for moves longer than about `2.7·v²/a`. At 1.5 m/s and 11 m/s², that's about 0.55 m. Defensive moves are mostly well under 300 mm, so raising the speed limit wouldn't make play faster.
- **Separate X and Y limits are justified by mass.** X moves carry only the carriage, while Y moves carry the carriage plus the beam. The real constraint is roughly `|ax|/ax_max + |ay|/ay_max ≤ 1`, with `ax_max/ay_max` set by the mass ratio. The measured 11 vs 7 fits this.
- **Reaction-time budget** (11/11, computed with the old 5 m/s² figure and about 50 ms of total latency):

| Puck speed | Time to the defense line | Reachable at 5 m/s² |
|---|---|---|
| 1 m/s | 570 ms | ~340 mm |
| 2 m/s | 285 ms | ~70 mm |
| 3 m/s | 190 ms | ~25 mm |
| 4 m/s | 140 ms | ~10 mm |

- **Conclusions from that budget:**
  - Cutting processing from 30 ms to 10 ms helps only slightly.
  - Doubling acceleration roughly doubles the reach.
  - Predicting earlier, before the puck crosses center, gains the most.
  - Defending casual shots up to about 2 m/s was judged realistic.
  - With 11 m/s² on X, the reach roughly doubles from this table.
- **Ways to raise acceleration, in order:**
  1. Fix the belt and mounts.
  2. Check for binding by pushing the carriage by hand with the 36 V off.
  3. Reduce the Y-moving mass.
  4. Raise the driver current from 1.7 A to 2.0 A, but only after the mounts are PETG.
  5. Leave the voltage and the half-coil wiring alone.
- **Step rate is not the limit:** 1.5 m/s is 30k steps/s per motor, against a 50k cap. Motor torque at high RPM is: 1.5 m/s is about 1100 RPM.

---

## 7. Vision and timing (Jack's code; the assistant only analyzed it)

- **Camera:** 1280×720 MJPEG requested at 120 fps. Calibration uses 5 blue landmark dots, and the red puck is found by HSV thresholds.
- **Timestamps:** frames are stamped with `time.monotonic()` on arrival. Velocity is a least-squares line fit over the last 100 ms (about 12 frames), not a frame-to-frame difference.
- **Patrick's question:** should velocity use the frame rate or arrival times? Arrival time is better.
  - A constant delay cancels out of velocity. Only delay *variation* matters.
  - 1 ms of jitter gives roughly a 1% speed error after the fit.
  - **Remaining risks:**
    - Bursts of buffered frames compress the time differences, which overestimates speed.
    - The fixed exposure-to-receipt delay (about 10–30 ms) makes predicted arrivals late.
  - **Suggestions:** use the V4L2 kernel timestamp, and measure the fixed delay once with an LED or counter and subtract it.
- **Pipeline:** about 20–30 ms per frame on the Jetson at the time (11/11), per Patrick.
- **Refactored vision** (`refactor/refactor-vision/`): stale frames over 120 ms stop motion, a camera reopen forces recalibration, and there's optional detection of the opponent's green paddle.

---

## 8. Strategy and runtime (teammates' code; summary only)

- **RL (Karstan, Jonah):**
  - Trained in MuJoCo, with transfer learning and match environments against a scripted opponent, plus curricula: serves, near-goal shots, missed shots.
  - Exported as `.npz` for NumPy inference on the Jetson; PyTorch isn't needed there.
  - Runtime default model: `~/models/xy_i05_seed202.npz`. Patrick was told `return_back_wall_01_return-confirm_38_seed20261125.npz` was the "best model so far" (11/24–12/1).
  - Models live in `decision_making/hardware/models/good/` in the repo, and in `~/models` on the Jetson.
- **Deterministic controller:** searches direct and single-bank shots, times strikes, and stages behind stalled pucks. Its `deterministic.json` geometry must be verified first.
- **Runner** (`refactor/run_continuous.sh` → `intercept.py`):
  - **Startup:** checks CONFIG and the workspace, homes, calibrates, applies the model limits, parks.
  - **Trigger modes:** continuous (default), crossing, visible, approach.
  - **Stall recovery:** after 1 s without a reliable puck, or 1 s of repeated targets with a still puck, it makes one random recovery move, then holds 250 ms.
  - **USB recovery:** if the same Pico reconnects after a reset, it re-homes automatically.
- **Benchmarks:** `tools/compare_trajectories.py` makes overlay videos of model requests against the Pico's committed paths (`benchmarks/*.mp4`).

---

## 9. Debugging case study: random Pico resets (12/3)

This is probably the best embedded-systems story for the report. Here is what happened, in order.

**Symptom.** The Pico intermittently dropped off USB. It happened with the Jetson and with a Mac on battery, so it wasn't a charger ground loop. The host error was "pipe stalled". It happened only while the gantry moved.

**Step 1: reboot or USB-only drop?** The state stream's `t_ms` (ms since boot) separates the two.

- In one failure, the last value before the drop was about 530 s, and after reconnecting it was **2.9 s**.
- So **the chip rebooted**; this wasn't just a USB link drop.
- The firmware has no reboot path, and a crash would hang rather than restart. **So the reset was electrical**: a supply dip or a pulse into the chip.
- The assistant also suggested a USB-drop logger (`usb_watch.py`) for a teammate's agent to build, to count reboots against USB-only drops.

**Step 2: rule out the scoreboard.** The scoreboard draws from the Pico's 3V3, which made it the first suspect. With the J15 power disconnected, the Pico **still reset**, so the scoreboard's supply draw was ruled out.

**Step 3: reproduce with minimal software.** It reset while running only `corexy_pico` squares: no camera, no RL runner, scoreboard unpowered. That points to motion-related electrical noise.

**Reviewing the PCB and harness turned up these risks:**

- Long, untwisted limit-switch wires ran to RP2040 pins. The PCB has six switch inputs (J9–J14), of which 4 are used now. The wires had with no series resistor, filter or protection, alongside 36 V motor cables.
- No bulk capacitance on the board.
- RUN brought out to a header.

**The mechanism [analysis].** Switching edges in the motor wires couple capacitively and magnetically into the large switch-wire loops. Spikes forward-bias the pin's protection diodes and dump current into the chip's supply or ground, which resets it. Software debounce can't stop that.

**Fix attempts, one change at a time:**

| Change | Result |
|---|---|
| 100 µF electrolytic on VBUS–GND (J2 pins 20/18) | **Still reset.** A 5 V supply sag probably isn't the cause. |
| + 100 nF on RUN–GND (J2 pins 10/8), and all switch wires unplugged, with firmware set to ignore the switches | **Passed.** The four earlier runs had all died before square ~120. This run went well past that. |
| Switch wires **twisted into signal/GND pairs** (about 1 twist per 2–3 cm) and rerouted away from the motor cables, 4 switches re-enabled, scoreboard power restored (on the Mac) | **Passed.** |
| Moved to the Jetson: 250 squares, then 5 min of normal game firmware | **Passed.** |

**The statistics behind "passed" [analysis].**

- Before the fix, the Pico reset about every 9 minutes, or within ~100–120 squares.
- If nothing had really changed, the chance of luck alone:
  - a clean 30 minutes: ≈4%;
  - 400 squares: ≈2–4%;
  - 250 squares: ≈8–12%;
  - 5 minutes: ≈55%, so a coin flip.
- A long session in the full demo configuration was recommended to confirm.

**Conclusion and caveat for the report.**

- The likely cause is noise coupled into the untwisted limit-switch harness.
- The fix is twisted pairs routed away from the motor cables, plus the RUN and VBUS capacitors.
- **Caveat: the RUN capacitor and the switch-wire changes were introduced together, so their individual contributions weren't separated.**
- **Backup measures, not needed so far:**
  - a 1 kΩ series resistor plus a 10 nF capacitor on each switch line (filters at 100 nF would need external pull-ups);
  - TVS diodes;
  - an ADuM3160 USB isolator;
  - 10 kΩ pull-downs on GP2–GP5.
- **Next PCB revision:** footprints for these. There was no time for one before the demo.
- **A suggestion that was rejected:** "resume from the last position after a reset". The position is wrong after a reset: up to 15 mm per 10 ms at speed, skipped steps when the motors stop abruptly, and stray steps from floating pins. Re-homing is the only trustworthy recovery, and the runner already does it.
- **Practical issue:** twisted pairs curl. Options: Ethernet patch-cable pairs, fewer twists, or taping the pair taut every 20–30 cm.

---

## 10. Jetson integration issues and fixes

- **SSH over the USB network kept dropping from Patrick's Windows laptop (11/16):**
  - The Jetson exposes two USB network interfaces: RNDIS ("Ethernet 5") and NCM ("Ethernet 6").
  - The laptop's DHCP lease on 192.168.55.100 kept dropping to 169.254.x for about 10 s every ~30 s.
  - **Fix:** disable the NCM adapter and give the RNDIS adapter a static 192.168.55.100/24 with **no gateway**.
  - The root cause on the Jetson side was never proven; it's probably its USB network or DHCP resetting.
  - Macs were unaffected.
  - The Jetson's USB serial console (COM port, 115200) is a fallback login.
- **ModemManager knocked the Pico into BOOTSEL (11/16–11/17):**
  - Ubuntu's ModemManager probes new serial devices, which sent the Pico W back into BOOTSEL about 0.25 s after boot (visible in `dmesg` as "Pico W" → "RP2 Boot").
  - **Fix:** `sudo systemctl disable --now ModemManager`.
  - The teammates' exclusion rule alone wasn't enough after reboots.
- **The Jetson clock resets to 2023 after a reboot.** This causes harmless tar "future timestamp" warnings. Fix with `sudo date -s ...`.
- **Python on Windows:**
  - The PyPI package `serial` collided with `pyserial`. `requirements.txt` listed both, and a teammate was told to drop `serial`.
  - Installing torch into the repo's `.venv` failed on Windows' 260-character path limit, because the repo path is long.
- **The Jetson Nano runs Python 3.6** (Ubuntu 18.04 / L4T), so the touchscreen code was kept 3.6-compatible.

---

## 11. Touchscreen UI and music (Patrick + assistant, 12/4)

**Hardware:**

- An ELEGOO Neptune 3 Pro printer touchscreen used as a standalone serial panel. It's TJC/Nextion-style, 272×480 portrait, 115200 baud.
- It connects to the Jetson through an FT232R USB-UART adapter (serial A901L8OZ), with the stable path `/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_A901L8OZ-if00-port0`.
- The panel draws from text commands (`fill`, `line`, `cirs`, `xstr`, ...) and reports touch coordinates.

**Before:**

- `touch_test.py` (Jack, with later changes by Karstan) drew a four-button test.
- `model_picker.py` (Jack) and `controller_picker.py` (Karstan) gave a model list with Launch/Cancel. `model_picker.py` ran at boot via `model-picker.service`.

**What was added:** `touchscreen/home_screen.py`, `touchscreen/music_player.py`, and tests. The picker's code was reused unchanged.

- **Pages:**
  - **Home:** title, rink graphic, "Start a game" and "Music" tiles.
  - **Models:** paged list, then Launch.
  - **Running:** music card, "Playlists and songs", and a large Stop area.
  - **Music:** now-playing card with Play/Stop, Next, Vol−/Vol+, plus a playlist grid.
  - **Songs:** Shuffle, paged song list.
  - **Error.**
- **Music works mid-game:** the music pages open without stopping the robot, and "< Game" returns to the running page.
- **Playback:**
  - Through `gst-launch-1.0 playbin` on the USB speakers (ALSA card `Audio`).
  - The URI is percent-encoded so names with apostrophes and spaces are safe.
  - Playlists auto-advance and loop.
  - Repeated quick failures show "Audio failed. Check the speaker USB."
  - Volume uses `amixer -c Audio sset PCM`, defaulting to 15% with steps of 5.
  - Each subfolder of `~/hockey_music` is a playlist. "All songs" combines them, and loose files go in "Other". Titles are cleaned from file names, removing tags like "[NCS Release]" and "(Official Audio)".
- **Engineering details worth mentioning:**
  - **Partial redraws.** Taps within a page repaint only the rows and labels that changed, which fixed slow full-screen redraws. Only page changes clear the screen.
  - **Measured proportional font.** A `--font-test` ruler showed 30 digits fit across 272 px, so a digit is about 9 px. Text width is estimated per character class (narrow, wide, upper, lower), and text is wrapped and truncated with "..." to fit.
  - **Bug fixed: starting a new list didn't stop the current song.** The ALSA device is exclusive, so the second stream failed with exit 255 in a loop and the old song couldn't be stopped. Fixed by stopping first.
  - **Boot.** A systemd drop-in (`/etc/systemd/system/model-picker.service.d/home-screen.conf`) swaps the service's `ExecStart` to `home_screen.py` without editing the unit file. Patrick verified it after a reboot.
  - **Tests.** 16 pytest tests (home-screen flows, text fit, partial repaint, music player logic) pass on Windows.
  - **A pre-existing teammate test fails on Windows:** `test_controller_picker.py::test_launch_uses_default_play_modes_for_both_controllers` shells out to bash and times out.
- **Status:** Patrick checked every page on the real panel ("it all lgtm"), and it auto-launches at boot. It was committed on 12/4 (commit 43f9cc6).

---

## 12. Scoreboard integration: open design question (12/4–12/5)

**The problem:** after a Pico reset, the physical scoreboard loses its score.

- 3.3 V stays up, so the display stays on, but the firmware's boot sequence presses RESET when it sees the board on.
- The Jetson logs scores to `~/.local/state/ece459/scoreboard.jsonl`.

**Options handed to the teammates, ranked [analysis]:**

1. **Show the score on the touchscreen** from the runner's `{"event": "scoreboard", ...}` lines. This is cheap and low-risk, and the recommendation for before the demo.
2. At boot, if the scoreboard reads on, adopt the Jetson's saved score instead of pressing RESET. After the demo.
3. **"Goal injection"**: pulse the goal-sensor lines through the 10 kΩ taps to make the stock scoreboard count back up to the saved score. Last choice:
   - the Pico would read its own pulses as goals or as power-off and go Offline;
   - `delay()` stalls serial;
   - it needs about 1.5 s between pulses;
   - at most 8 per side before 9 triggers a win.

**Also proposed:** a **win screen** on the touchscreen. At 9 goals the Pico reports `kind: win` and auto-resets the scoreboard after 2 s, while the robot keeps playing. The proposal: stop the robot and show the final score with "Play again" and "Menu" buttons.

**Status:** both are handed to a teammate. Neither is implemented.

---

## 13. Open items and future work (state on 12/5)

- **Hardware:**
  - Fix the belt loosening (PETG mounts, toothed clamps), then re-measure the stall limits. Possibly raise the current to 2.0 A.
  - Add 10 kΩ pull-downs on the buffer inputs.
  - Update the repo's `homing_settings.json` to the 4 installed switches. This is the teammates' file.
  - Run a long full-system soak test after the EMI fix.
  - Encoders (AS5600/MT6701) to detect lost steps were planned but never added.
  - **No dedicated E-stop was installed.** The emergency stops are the supplies' power switches (36 V motor supply, mains inlet) and the touchscreen's Stop button. The Stop button is software: it signals the runner to send STOP. A latching NC E-stop in the mains live wire is still future work.
- **PCB revision:**
  - input protection on the switch lines (series R, small C, TVS);
  - bulk capacitance on VBUS/3V3;
  - an RC on RUN;
  - pull-downs on the motor signals;
  - give the scoreboard its own supply, or a soft start.
- **Firmware and strategy:**
  - a trapezoidal profile for rest-to-rest moves;
  - earlier prediction;
  - camera latency compensation;
  - training with the separate X/Y limits;
  - score display, win screen, score restore.
- **Docs:** CLAUDE.md is out of date on several points:
  - the demo date;
  - the coordinate frame: the refactor uses an origin at the upper-left inner corner as seen by the camera, +X down across the width, +Y along the length;
  - homing now exists, with 6 switches and new GPIOs;
  - `corexy_pico` is no longer FastAccelStepper.

---

## 14. Timeline

| Date | Event |
|---|---|
| 10/15 | Repo started (Karstan: MuJoCo sim) |
| 10/27 | Patrick: Pico trajectory firmware (`gantry/`), JSON protocol, docs cleanup |
| 10/28 | Uno go-to-point demo firmware; `corexy_pico` tested on basic moves |
| 10/29 | 74AHCT125 bring-up: fixed a bad breadboard contact, 4.7 V outputs; first Pico motion |
| 11/1–11/2 | Speed/acceleration demo to the instructor (~5 m/s² with FastAccelStepper); NC limit-switch support added |
| 11/2–11/13 | Jack: puck tracking and intercept, rewiring, limit-switch interrupts; Karstan: transfer learning, RL campaigns |
| 11/11 | Patrick hands off code to teammates and focuses on hardware; velocity-estimation and speed analyses |
| 11/15 | Measured limits v 1.5, ax 11, ay 7 (separate X/Y limits in the firmware) |
| 11/16–11/17 | Jetson SSH (DHCP) fix; ModemManager BOOTSEL fix; deployment guide made cross-platform |
| 11/18–11/24 | Workspace inset removed; Jack's refactor (11/20); new models; "best model so far" (11/24) |
| 12/1 | PCB update: Pico controls scoreboard power/reset; Jonah's interactive simulator; scoreboard firmware |
| 12/3 | Random Pico resets diagnosed and fixed (twisted switch wires, RUN/VBUS capacitors); speakers working |
| 12/4 | Stall recovery in continuous play (Karstan); scoreboard ↔ Pico ↔ Jetson integration; touchscreen home screen + music (Patrick) |
| 12/4–12/5 | Scoreboard voltages measured; score-restore options and win-screen idea handed off |
| **12/8** | **Robotics demo** |

---

## 15. Where to look in the repo

| Topic | File |
|---|---|
| Hardware source of truth (dimensions, BOM, wiring, limits) | `docs/gantry-current-state.md` |
| Early design reasoning (partly superseded) | `docs/background-design-sept.md` |
| Pico protocol | `docs/serial-protocol.md` |
| Deployed runtime overview and fault handling | `refactor/README.md`, `refactor/*/README.md` |
| Deployed firmware | `refactor/refactor-movement/gantry/` (`config.h`, `trajectory.cpp`, `motion.cpp`, `homing.cpp`, `scoreboard_*`) |
| Switch map and workspace | `refactor/refactor-movement/gantry/homing_settings.json` |
| Original firmware | `gantry/`, with planner tests in `gantry/test/test_trajectory.cpp` |
| Jetson deployment guide | `Jetson_Deployment.md` |
| Scoreboard standalone | `scoreboard/README.md` |
| Touchscreen | `touchscreen/README.md`, `home_screen.py`, `music_player.py` |
| RL training pipeline | `decision_making/` (several READMEs, `SCORING_CAMPAIGNS.md`) |
| Benchmark videos | `benchmarks/` |

## 16. Notes for writing the report

- **Credit the teammates' work as theirs** (§1 table). Patrick's own contributions:
  - the mechanical and electrical design and build;
  - the controller PCB;
  - the original firmware architecture: dual-core, goal-state protocol, Hermite planner;
  - the bring-up and motion-limit measurements;
  - the EMI diagnosis and fix;
  - the touchscreen home screen and music player.
- **Label the reaction-time and probability figures as estimates**; they're the assistant's analysis.
- **The 5 m/s² and 11/7 m/s² figures come from different motion engines.** Don't present them as a before/after improvement from one change.
- **Confirmed by Patrick (12/5):** there's no dedicated E-stop, only the supply power switches and the touchscreen Stop button. Only 4 limit switches are installed: top_left, top_middle, top_right and bottom_middle (§4).

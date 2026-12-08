# Air Hockey Robot — Gantry Build: Current State

Last updated: 2026-11-15. Supersedes the 2026-10-09 BOM draft. All dimensions in mm unless noted.

---

## Table (measured)

| | in | mm |
|---|---|---|
| Playing surface | 52.75 × 25.8 | 1340 × 655 |
| Outer width incl. corner bumps | 27.1 | 688 |
| Floor to playing surface | 32.4 | 823 |
| Rail height above surface | ~0.63 | ~16 |
| Wall thickness | ~0.5 | ~13 |
| Goal mouth | 6.375 | 162 |
| Mallet / puck | 3.9 / 2.2 | 99 / 56 |

Stock scoring units will be removed.

---

## Mechanism

- **CoreXY** over the robot's half. **Motors at the front corners** (toward midfield); idlers at the back corners, so belt cross-runs pass behind the goal, not across the table.
- **Belts:** GT2, 9 mm wide, two stacked planes. Each belt: motor pulley → back idler ×2 → beam-end idlers → carriage clamps. Per belt: 3 toothed idlers + 1 that touches the belt's back (using toothed there too; smooth idlers dropped).
- **Idler stacks:** 4 axles (2 beam ends, 2 back corners), 2 idlers each. Fully threaded M5 bolts, nylock nuts, printed spacer washers (~8 mm OD, touch inner ring only), supported top and bottom.
- **Tensioning:** sliding motor mounts with a tension screw; match belts by pluck frequency.
- **Carriage:** in front of the beam; X rail on the beam's front face; mallet ~55 mm in front, centered between the two X blocks.

### Rails

| Axis | Rail | Blocks | Spacing (c-c) | Approx. travel |
|---|---|---|---|---|
| Y (×2) | HGR20, 900 mm | 2 × HGH20CA each | **150 mm** (shortened to fit printer bed) | ~670 mm — limit in software to robot's half |
| X | MGN12, 700 mm | 2 × MGN12H | ~80 mm (70 if tight) | ~565 mm (needs 556) |

Center the X rail on the playing surface; only ~5 mm spare per side.

### Frame

- 2020 extrusion everywhere except the beam (Iverntech 8 × 1000 mm + makerspace 2020).
- **Beam:** makerspace 80/20 1515 (~38.4 mm, imperial). Mount the MGN12 via a printed nut strip in its slot; ends attach with clamps or a 5/16-18 tap.
- **T-nuts:** existing 20-series metric slide-in (M5). Load slots before closing joints; drop-in nuts for later additions.
- Diagonal braces in back and side planes; front legs bracket to the tabletop underside.
- Y rails sit directly on 2020 side-member top faces (HGR20 is 20 mm wide).

### Printed parts

- End plates (flat PLA prototypes now → PETG with two long ribs later).
- Carriage, motor mounts (sliding), back idler mounts, table brackets, limit switch mounts, inlet-module enclosure.
- PETG/ABS for anything under belt tension or near motors.

---

## Purchased / on hand

**Ordered / obtained:**

| Item | Spec |
|---|---|
| 2020 extrusion | 8 × 1000 mm (plus makerspace stock) |
| Y rails | HGR20 2 × 900 + 4 HGH20CA |
| X rail | MGN12 700 + 2 MGN12H |
| Belt | GT2 9 mm × 10 m |
| Idlers | GT2 20T, 5 mm bore, double bearing, 9/10 mm belt, 10-pack |
| Drive pulleys | GT2 40T, 6.35 mm bore, 10 mm belt, 3-pack |
| Power supply | 36 V 10 A |
| Driver | DM542TE (StepperOnline) |
| Power inlet | C14 with switch + fuse |
| Air hockey table | 54 in |

**Free / from stockroom or makerspace:** 2 × 57STH56-2006A motors, DM542T driver, LS100-24 supply, 1515 beam, Arduino Uno, Raspberry Pi Pico, Pi 3B, reComputer J1010, 20-series M5 T-nuts, power cord.

**Still to find or buy:**

| Item | Spec | Notes |
|---|---|---|
| Idler axles | M5 fully threaded (~M5×50) + nylock nuts | Check makerspace first |
| E-stop | Latching, NC, ≥10 A / 250 VAC | In the live wire |
| Camera | Arducam OV9281 B0411 (mono, global shutter, CSI) | Needed for vision go/no-go test |
| Buffer chip | 74AHCT125 (4 ch) | **Ordered.** Must be AHCT/HCT ("T"), not plain HC. Fallback: NPN transistor per signal (2N3904/2N2222 + ~1 kΩ base), PUL+/DIR+ tied to 5 V, signals inverted in software. Stockroom CJMCU-0108 boards are TXS0108E (marking YF08E) — too weak for the drivers' optocoupler inputs; don't use |
| Limit switches | Lever microswitch ×3 | For homing |
| PETG filament | ~1 kg | Final end plates, motor mounts, clamps |
| Encoders | AS5600 / MT6701 ×2 | Later (~week 9) |

---

## Electronics settings

### Motors (57STH56-2006A, 6-wire, 2.0 A, 6.35 mm D shaft)

Measured (after subtracting 0.7 Ω probe): ~1.8 Ω half-coil, ~3.3 Ω full coil. Both motors identical.

| Coil | End | Center tap | End |
|---|---|---|---|
| A | Black | Yellow | Green |
| B | Blue | White | Red |

**Half-coil wiring (both motors identical):** A+ Black, A− Yellow, B+ Red, B− White. Green and blue insulated, unused.

### Drivers

- Microsteps: **1600** pulses/rev (0.05 mm/pulse with 40T pulley).
- Current: start at ~**1.7 A RMS**, up to **2.0 A RMS** (DM542TE: 2.8 A peak / 2.0 A RMS = SW1 on, SW2 on, SW3 off). Use each driver's own printed table.
- SW4 (idle current): full current, so the parked mallet resists impacts.
- DM542T logic switch: **5V**. DM542TE accepts 5–24 V automatically.
- DM542TE flashes 3 red blinks with no motor attached (open-winding detection) — expected.

### Power

- Supply trimmed to **36.0 V** (don't max it; keeps regen headroom below the 50 V driver limit).
- Mains: L (narrow prong) → switched/fused red wire, N → blue, ground → yellow; verify by continuity. Terminals covered; frame grounded.
- Power on: controller first, 36 V last. Power off: stop motion, 36 V off, then controller. Never plug/unplug motors while powered.

### Bench test (Uno, `gantry_uno_test/`)

`gantry_uno_test/`, `pin_test/` and `corexy_pico/` were removed in the December cleanup; see [ARCHIVE.md](ARCHIVE.md). The game firmware `gantry/` is now `src/refactor/refactor-movement/gantry/`.

Motor A: pin 9 → PUL+, pin 8 → DIR+. Motor B: pin 7 → PUL+, pin 6 → DIR+. PUL− and DIR− jumpered to Uno GND (not driver power GND). ENA unconnected.

### Pico W (`pin_test/`, `corexy_pico/`, `gantry/`)

Each PUL/DIR goes Pico W GPIO → 74AHCT125 input, and buffer output → driver PUL+/DIR+. Driver PUL−/DIR− go to Pico/buffer GND, not the 36 V ground. The 74AHCT125 is powered from VBUS (5 V) with all OE pins tied to GND. The logic is non-inverted: Pico HIGH = opto on. ENA is unconnected.

| GPIO | Signal | Buffer |
|---|---|---|
| GP2 | motor A STEP | 1A → 1Y |
| GP3 | motor A DIR | 2A → 2Y |
| GP4 | motor B STEP | 3A → 3Y |
| GP5 | motor B DIR | 4A → 4Y |

Reserved for later: GP0/GP1 (UART), GP6–GP9 (two I2C buses, encoders), GP26–GP28 (analog). GP23–25 and GP29 belong to the W's radio.

**Limit switches (NC lever microswitches, fail-safe wiring):**

| GPIO | Switch | Guards travel toward |
|---|---|---|
| GP10 | x_min | −X |
| GP11 | x_max | +X |
| GP12 | y_min | −Y (goal end) |

Wire each as GPIO → switch **C** terminal, switch **NC** terminal → GND. Closed (normal) reads LOW, and pressed or a broken wire reads HIGH (tripped).

The firmware enables the Pico's internal pull-up (~50 kΩ), which is weak for long leads run beside motor cables. Add an external 4.7–10 kΩ pull-up from each pin to **3V3 (OUT, pin 36)**. **Never pull up to VBUS/5 V**: the RP2040's pins aren't 5 V tolerant. Twisting each switch's two wires together helps too.

Turn each switch on (`on = true`) in `corexy_pico.ino` and `src/refactor/refactor-movement/gantry/config.h` once it's wired. Check them with `corexy_pico`'s `l` command.

**Floating inputs:** the Pico's GPIOs are inputs during reset, upload and boot, so the buffer inputs float and the outputs can toggle. Fit a 10 kΩ pull-down from each of 1A–4A to GND. Until those are on, keep the 36 V off while flashing.

Bring-up order:
1. `pin_test` with the drivers disconnected: each of 1Y–4Y should read ~5 V in turn, ~0 V otherwise.
2. `corexy_pico` with the defaults (50 mm/s, 300 mm/s²). Check directions with small moves, then ramp `v` and `a` by hand.
3. `src/refactor/refactor-movement/gantry/` (the game firmware). The serial interface to the J1010 is in [serial-protocol.md](serial-protocol.md).

---

## Measured motion limits (2026-11-15)

Tested with `corexy_pico` text mode (the same planner as the game firmware), 200 mm moves out and back, checked against a tape mark:

| Limit | Value | Notes |
|---|---|---|
| Speed `v` | 1.5 mm/ms (1.5 m/s) per motor | |
| X acceleration `ax` | 0.011 mm/ms² (11 m/s²) | Passed; higher not tested |
| Y acceleration `ay` | 0.007 mm/ms² (7 m/s²) | Passed; higher not tested. Y moves carry the whole beam. |

- **These are tested-and-passing values, not stall limits.** Neither was pushed higher, because the belt was starting to loosen. Re-check them after fixing the belt tension or mounts.
- **The RL models request 1.5 m/s and 7 m/s² per motor.** That matches the tested Y value, so it should hold, but its margin above that is unknown.
- **The game firmware applies one acceleration limit to all directions.** `ax`/`ay` work only in `corexy_pico` text mode, so in play the models' 7 m/s² applies to X as well. Using X's 11 m/s² would need separate X/Y limits in the game firmware's `LIMITS` command and in model training.
- The planner peaks at its acceleration limit only briefly, at the start and end of each move. An older FastAccelStepper test, which holds full acceleration for the whole speed-up, stalled near 5 m/s², so the two numbers aren't comparable.

---

## Open items

- Design and print: sliding motor mounts, idler stacks, carriage, nut strip for 1515.
- Finalize idler axle lengths in CAD.
- Wire the 74AHCT125 (+ pull-downs) and bring up the Pico W (see the bring-up order above). Check the step timing on a scope or logic analyzer, then check directions with small moves at low limits (`SWAP_XY`, `X_SIGN`, `Y_SIGN`).
- Fix belt loosening (likely the motor mount sleds or clamps; PETG mounts, locked tension screw, toothed clamps), then re-check the measured motion limits above.
- Measure the soft walls on the built frame (`X_MIN`/`X_MAX`/`Y_MIN`/`Y_MAX` in `config.h` are estimates).
- Camera purchase and vision go/no-go test.
- Wire the limit switches (firmware support is in, each switch off until wired). Homing from them would replace the manual `SET_POS`. Encoders later.

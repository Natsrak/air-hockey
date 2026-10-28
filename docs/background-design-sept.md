# Air Hockey Robot — Design Summary

> **Historical (September 2026).** Kept for the reasoning. Where it disagrees with [gantry-current-state.md](gantry-current-state.md) or [serial-protocol.md](serial-protocol.md), those win. Known drift: the motion controller is a Raspberry Pi Pico, not a Teensy. The vision computer is a reComputer J1010 or Pi 3B. The motors are 57STH56-2006A (stockroom), not 23HS22-2804S. The supply is 36 V, not 48 V.

Senior design project, embedded systems. Working document capturing design decisions, rejected alternatives, and the reasoning behind both.

**Status:** brainstorming / pre-build
**Budget:** $400 (some flexibility)
**Timeline:** ~11 weeks once ramped up
**Grading:** mostly "does it work," with check-ins requiring visible progress
**Constraint:** must work offline, no network dependency

> Numbers in this document are the corrected ones. Several figures were wrong during earlier discussion — see the [Corrections log](#12-corrections-log) at the end.

---

## 1. Mechanism

**Chosen: CoreXY gantry over the robot's half of the table.**

### Alternatives considered

| Alternative | Why not |
|---|---|
| **Delta** | Its design premise is minimizing moving inertia — exactly what makes it bad at absorbing an impulse it can't react to. Magnetic ball joints (10–30 N hold) separate under a 200–500 N impact. A rectangular workspace inscribed in a circular one puts the worst Jacobian conditioning at the corners, which is where shots go. Pays for 3 DOF when 2 are needed. Requires a tall frame with arms sweeping over a human. |
| **Serial SCARA** | Configuration-dependent effective inertia, singularities at full extension, worst-case impact behavior perpendicular to the extension direction. Buys nothing over the five-bar. |
| **Five-bar parallel linkage** | Genuinely viable and the "interesting" option — both motors grounded, low moving inertia, real kinematics and singularity analysis to write up. Rejected on workspace shape (lens fits a rectangle badly) and schedule risk. **Keep as fallback** if the team wants more mechanical novelty. |
| **Moving-motor Cartesian** | A motor rides the beam: asymmetric moving mass, a drag chain flexing millions of cycles, and only `f` of axis force where CoreXY gets `2f`. Strictly worse. |
| **H-bot** | See below. |

### Why CoreXY over H-bot

Both keep **both motors bolted to the frame** — that is not the difference. The difference is belt count.

To accelerate the carriage with force `F_x`, the two belt segments either side of the clamp *must* be at different tensions: `T₂ − T₁ = F_x`. That's how a belt clamp works; it can't be designed away. Each segment then wraps an idler mounted on a *beam end* and turns down a rail, so the two beam ends see unequal Y forces.

- Racking moment: `M ≈ F_x · L / 2` ≈ **14 N·m** at 25 m/s² on a 1.05 m beam
- Load-dependent and sign-flipping (reverses on deceleration) → **cannot be calibrated out**
- **Centering the belt clamp does nothing** — the couple originates at the beam ends, not the clamp. `T₁` and `T₂` are set by preload and `F_x`, not by carriage position.

CoreXY uses two belts in stacked planes so the two couples cancel. Cost: ~4 extra idlers, ~$10.

> **Important correction:** CoreXY is **not** structurally stiffer than an H-bot. Identical frame, rails, blocks, and beam give identical stiffness in every direction including yaw. CoreXY changes the *load* (removes a self-inflicted moment), not the structure, and does nothing about external impact.

### Orientation

**X = lateral** (across the goal mouth), **Y = depth**. Defensive motion is near-pure-X, which is CoreXY's strongest direction.

---

## 2. Table

**Chosen: 6 ft.** Playing surface ≈ 1.83 × 0.91 m.

### Method

Time available = `L / v_puck − t_latency`. Move time for a defensive correction = `2√(d/a)`.

Critically: **worst-case defensive travel is goal-mouth scale (~150 mm), not half the table width.** The goal is ~200 mm regardless of table length, so required paddle speed does not scale with table size. Only the time margin does.

At `d` = 0.15 m, `a` = 25 m/s²: `T_move` = 155 ms, `v_peak` = 1.94 m/s — constant across all sizes.

| Size | Length | Flight @ 8 m/s | Usable (−30 ms) | Margin |
|---|---|---|---|---|
| 4 ft | 1.22 m | 153 ms | 123 ms | **−26%** |
| 5 ft | 1.52 m | 190 ms | 160 ms | 3% |
| **6 ft** | **1.83 m** | **229 ms** | **199 ms** | **22%** |
| 7 ft | 2.13 m | 266 ms | 236 ms | 34% |

Margin = `(t_avail − T_move) / t_avail`.

### Reasoning

- **4 ft rejected** — negative margin, plus weak blowers mean the puck doesn't reliably float. Dead spots break the entire trajectory model. Also looks like a toy at a demo.
- **5 ft** — viable fallback if budget or space forces it. Verify the blower.
- **7–8 ft rejected** — 1.25 m beam (sag goes as L³), awkward to transport, and longer moves push toward a bigger pulley, which quarters reflected inertia and worsens step loss. $250+ new.

### Workspace

**~900 mm X travel × ~400 mm Y travel.** Only 40–50% of the half-table depth is needed — real strategy is to hold a defensive line near the goal and step forward to strike.

### Buying used ($60–120 on Marketplace) — checklist

- [ ] **Blower strength across the whole surface.** One push should cross the full length without stalling. This is the one defect that ruins the project.
- [ ] **Flatness.** Laminate over particleboard crowns permanently if it's ever been damp. Sight down its length.
- [ ] **Rails straight and uncracked.** Prediction assumes specular bank reflections.
- [ ] **Measure the actual playing surface**, not the nominal size — "6 ft" includes the cabinet.
- [ ] **Note rail height** — sets gantry Z clearance.
- Ignore built-in electronic scoring; goal detection is being built anyway.

---

## 3. Frame and alignment

**Floor-standing portal frame, plus brackets tying it to the table cabinet.**

- Floor carries load — don't trust a particleboard cabinet with a cantilevered gantry.
- Brackets carry registration — stops a player leaning on the table from silently invalidating calibration.

### In-plane alignment barely matters

A 3° rotation and 40 mm origin offset are fine, because it's a 2D rigid transform solved in software:

1. **Camera → table**: homography from four table corners.
2. **Camera → gantry**: drive the mallet to 8–10 known gantry coordinates, detect each, least-squares fit a similarity/affine transform.

Put a bright marker or IR LED on the mallet and (2) becomes a 30-second automated power-on routine. It absorbs steps-per-mm scaling error for free.

### What must actually be right

1. **Rigid** — high enough first resonance to accelerate hard without ringing.
2. **Non-drifting** — frame, table, and camera must not move relative to each other after calibration.
3. **Parallel in Z** within the mallet's compliance travel.
4. **Camera rigid to the gantry specifically.** If the camera shifts, the transform dies and you won't notice until it's missing by 3 cm.

### Build notes

- **2040 for the moving beam**, not 2020. A 1.05 m 2020 span puts first bending mode near 20 Hz — uncomfortably close to motion bandwidth.
- Since impact loads dominate (§7), a **closed square-tube beam** substantially outperforms extrusion in torsion — extrusion's open T-slots kill its torsion constant.
- **Brace the verticals.** Two posts and a top beam is a sway frame, and it sways in exactly the direction you accelerate.
- **Adjustable M8 feet** for Z-parallelism without shimming.
- **Legs outside the player's standing space**, clear of corner-shot reach.
- **Set squareness by measuring diagonals *before* tensioning belts** — CoreXY tension will pull a loose frame out of square.
- **Z-parallelism like bed leveling**: dial indicator on the carriage, 3×5 grid, adjust feet until variation fits inside mallet compliance.
- **Home switches** at one corner so the origin is repeatable across power cycles.
- Beam high enough that an airborne puck hits a guard, not the belt path.

### The table surface is not flat

And you can't fix it. Spec the mallet's compliant vertical mount for **10–15 mm of travel** with light spring preload. Stop trying to solve flatness in the frame.

---

## 4. Motors and drive

**Chosen: NEMA 23 steppers, 48 V, external drivers, large pulleys, plus magnetic encoders for slip recovery.**

### Alternatives considered

| Alternative | Why not |
|---|---|
| **BLDC + FOC** | Technically the right answer, wrong answer for an 11-week project. ODrive ≈ $150/axis blows the budget. SimpleFOC + B-G431B-ESC1 + AS5047P is ~$70/axis but the semester goes to current sensing, commutation offsets, and cascaded loop tuning. |
| **Brushed DC gearmotors** | Gearbox backlash is fatal — a few tenths of a degree becomes millimetres at the paddle, sign-flipping on every reversal, and you reverse constantly. Gearboxes also hate impulsive loads. |
| **NEMA 17** | Rotor inertia only ~54 g·cm² → reflected mass ≈ 0.034 kg/motor at a 40T pulley, contributing essentially nothing to impact resistance. Half the torque. |
| **TMC2209 drivers** | Cap around 29 V; StealthChop has poor torque at speed. Use TMC5160 (48 V capable) or DM542T. |

### The binding constraint is speed, not torque

**Torque check:** 1.26 N·m on a 40T GT2 pulley (r = 12.73 mm) = 99 N per motor, 198 N with both on a pure-X move, against ~25 N needed. **8× margin.**

**Speed is the problem.** Stepper torque collapses with RPM as winding inductance prevents the driver establishing current. Two levers — use both:

- **48 V bus** — roughly doubles usable speed vs 24 V. Highest-leverage decision in the drivetrain.
- **36–40T pulley**, not the 20T in every kit. At 40T (80 mm/rev), 1.94 m/s = **1455 RPM**, where torque is still healthy. A 20T would need 2910 RPM — hopeless.

> **Tension to be aware of:** reflected inertia goes as 1/r², so the big pulley needed for speed *quarters* the motor's contribution to impact resistance. You're trading impact robustness for top speed through the same parameter.

### Spec

- 2× NEMA 23, e.g. **23HS22-2804S** (1.26 N·m, 2.8 A) — extra rotor inertia is a feature here
- 2× **DM542T** (50 V, 4.2 A, ~$16, STEP/DIR, hard to kill)
- **48 V 350 W supply** — size for peak burst current, not average
- **36–40T GT2 pulleys**, **9 or 10 mm belt** (not 6 mm — sized for the far-corner span)
- 2× **AS5600 or MT6701** magnetic encoders (~$5 each)

### On the encoders

Don't build a servo loop. Read absolute shaft angle, compare to commanded position, correct when error exceeds threshold — a slow ~100 Hz outer loop while the Teensy keeps doing step generation unchanged.

$10 for the difference between "mysteriously loses accuracy over a match" and "self-heals after every hard shot." Also a genuinely good embedded deliverable to present at a check-in.

### Aside: steppers, backlash, and brushless

Worth being precise, since this came up:

- **Backlash is a gearbox property, not a motor property.** No motor "has" or "prevents" backlash. Any motor direct-drive has zero backlash; any motor with a spur gearbox has backlash, stepper included.
- The correct claim is: **steppers make enough torque at the needed speeds without a gearbox**, so one is never introduced. Cheap brushed DC motors can't, so they arrive with a gearbox attached.
- **A stepper *is* a brushless motor.** Same physics — PM rotor, no commutator, electronically switched stator. The difference is pole count: hybrid stepper ~50 pole pairs (200 steps/rev) vs BLDC 7–14.

| | Pole pairs | Direct-drive torque | Practical top speed | Gearbox needed? |
|---|---|---|---|---|
| Stepper | ~50 | High (1.26 N·m, NEMA 23) | ~1500–2000 RPM | No |
| BLDC | 7–14 | Moderate | 5,000–15,000 RPM | Often |
| Brushed DC (hobby) | — | Very low | 5,000–20,000 RPM | Almost always |

Torque per amp scales with pole count; max speed scales inversely (electrical frequency = mechanical speed × pole pairs). The stepper deliberately trades top speed for low-speed torque — which is exactly why speed was the binding constraint and torque had 8× margin.

Two consequences:

- **Direct-drive BLDC has no backlash either.** BLDC was rejected on cost and schedule risk, *not* backlash. With $300 and six spare weeks it would be the better machine.
- **The belt drive is a transmission, and it's fine.** GT2 belts have essentially zero backlash — the curvilinear tooth profile seats without clearance. **Belts give reduction without backlash; gear trains don't.** That's why the architecture works.

**The stepper's equivalent failure mode** isn't lost motion, it's **lost steps** — a discrete, unrecoverable 4-step jump when pull-out torque is exceeded. Arguably worse than backlash (which at least bounds its error), but it's *detectable*, which is what the encoders buy. The stepper's elastic deflection (up to one full step under load, 0.4 mm at the paddle) is recoverable and load-proportional, and is mostly swamped by belt compliance anyway.

---

## 5. Sensing

**Chosen: overhead global-shutter mono camera.**

### Alternatives considered

| Alternative | Why not |
|---|---|
| **Ultrasonic array** | 20–40 Hz poll rate, wide cones, cross-talk between units, and a ~6 mm puck is a poor reflector. |
| **120 fps USB webcam** | Two independent killers. **Rolling shutter**: at 10 m/s with 5 ms exposure the puck smears into a 50 mm skewed streak — centroid is garbage exactly when needed. **Frame rate ≠ latency**: MJPEG encode/decode plus buffering commonly adds 30–60 ms, and the box tells you nothing about how old the frame in hand is. |
| **Stereo / two cameras** | Unnecessary — the puck is constrained to a plane. |
| **Event camera** | Ideal, far out of budget. |

### Spec

**Arducam OV9281-based global shutter**, 1280×800 mono @ 120 fps over CSI (~$40).

Mono is better, not worse — black puck on white surface makes detection a threshold plus connected components, cheap enough to run at full frame rate.

### Supplement (not replacement)

A couple of **IR break-beam lines** across the table. Sub-millisecond "puck crossed X at time T" events to validate camera velocity estimates, plus goal detection for scoring.

### Practical

- **Mask the opponent's half** or you'll track their hand.
- **Diffuse lighting** — the glossy white surface glares.

---

## 6. Compute, control, strategy

### Two-tier split

- **Pi** — vision, prediction, strategy, at 100+ Hz
- **Teensy 4.0 (~$25)** — step generation and motion profiles

Linux is not real-time; bit-banging steps from Python gives audible, visible stutter. Send setpoints or short trajectory segments over serial.

### Latency budget ≈ 30 ms

| Stage | Time |
|---|---|
| Exposure | 2 ms |
| Transfer | 5 ms |
| Detect | 3 ms |
| Plan | 1 ms |
| Serial | 1 ms |
| Mechanism response | ~20 ms |

A 10 m/s puck travels 0.3 m in that time. **Command where the puck will be, with measured latency baked in as a constant.** Command where it *is* and you lose every point.

Start moving the instant the puck leaves the opponent's mallet, not at midfield — 200–400 ms instead of 100. **Prediction quality matters more than raw speed.**

### Plan trajectories in motor space, not Cartesian

Convert target to `(A, B) = (x + y, x − y)` first, then run an ordinary per-axis trapezoidal/S-curve planner with each motor's real limits.

In motor space the constraint genuinely *is* a box — one limit per physical motor — so a standard planner is correct unmodified, and the Cartesian constraint falls out automatically. This is what Klipper does for CoreXY.

### Why that matters: the diamond, not the box

CoreXY's achievable acceleration set is:

```
|aₓ| + |a_y| ≤ a_max
```

A **diamond**, not a box. Per-axis limits permit the corner `(a_max, a_max)`, which is **double** what the machine can do — that's how you lose steps on diagonals.

### Is the anisotropy a problem?

Not really.

- Diagonals get **71%** of axis acceleration (`F_A = (F_x + F_y)/2`, `F_B = (F_x − F_y)/2`; a 45° move needs `F_A = F/√2`, `F_B = 0`, so it's capped at `f√2` vs `2f`).
- Against a **Cartesian with the same motors**, CoreXY is **2× better on the axes and exactly equal on the diagonals** — never worse in any direction. The anisotropy is a bonus on the axes, not a penalty on diagonals.
- Cost: a pure-diagonal move is ~19% slower (`t ∝ √(d/a)`), about 30 ms on a 155 ms move.
- **Velocity is the one real loss** — CoreXY diagonal tops out at `0.707·v_max` vs Cartesian's `1.41·v_max`. But accel-limited defensive moves never reach top speed, and long diagonal repositioning happens while the puck is on the opponent's half where time is abundant.

### Two strategy constraints that fall out of the numbers

1. **Full-width moves don't fit in a shot window.** A 400 mm move takes 253 ms and needs 3.16 m/s ≈ 2370 RPM, which the steppers won't deliver. Do full-width repositioning **while the puck is on the opponent's half**. Within a shot window, only goal-mouth-scale corrections are feasible. Design the strategy layer around this now, not in week 9.
2. **Attack strokes are diagonal**, which is where the diamond costs real strike velocity, and strike velocity sets shot power. Bias strikes toward axis-aligned where possible; straight-ahead strikes get the full `2f`.

### Hard shots will score

At 12 m/s the 6 ft window collapses to 122 ms, below the 155 ms move time. Every air hockey robot has this property. The fix isn't speed — it's **earlier prediction**, e.g. detecting the opponent's mallet accelerating toward the puck, which buys 50–100 ms before contact.

### State machine sketch

```
DEFEND     → track predicted crossing point on the defensive line
INTERCEPT  → drive through the puck at an angle
RETURN     → back to goal-center home position
```

---

## 7. Impact physics

This is what sizes the structure.

### It's an impulse problem, not a torque problem

Control bandwidth is 20–50 Hz; contact lasts 1–3 ms. **The motors contribute nothing during impact.** Peak force is 200–500 N, but peak force isn't the design driver — what matters is whether torque demand exceeds holding torque.

### The system is a mass on a spring, and the belt is the spring

| Element | Stiffness at carriage |
|---|---|
| Motor magnetic (2× NEMA 23, 40T) | ~780 N/mm |
| Belt (9 mm, realistic spans) | ~100 N/mm |
| **Series combination** | **~89 N/mm** |

The belt dominates by ~8× and acts as a **shock absorber protecting the motor** — the carriage can move millimetres while the shaft barely rotates.

A stepper is not a rigid brake; it's a nonlinear spring with restoring torque ≈ `T_hold · sin(50·Δθ)`, peaking at **one full step** of error and falling to zero at two, where it slips a pole.

### For a 0.7 kg carriage

- Natural frequency ≈ **57 Hz** (quarter period 4.4 ms)
- `Δv = Δp / m`
- `x_peak = Δv / ω`
- `F_peak = Δv · √(k·m)`

| Shot | Puck speed | Δv | Peak force | Torque demand | Slips? (2.52 N·m avail) |
|---|---|---|---|---|---|
| Casual | 5 m/s | 0.49 m/s | 121 N | 1.54 N·m | No |
| Firm | 8 m/s | 0.78 m/s | 194 N | 2.47 N·m | Borderline |
| Hard, centered | 12 m/s | 1.17 m/s | 291 N | 3.70 N·m | **Yes** |

**So it slips on hard shots, by design.** Hence the encoders. A system that occasionally slips and recovers is a legitimate architecture, not a failure.

Dead-center hits are worst case and aren't the common case — most impacts are oblique, where only the normal component transfers.

> **Useful knob:** `F_peak = Δv·√(k·m)` — a *softer* belt lowers peak motor torque at the cost of more excursion and a lower resonant frequency. Don't over-tension.

### Structure is sized by impact, not drive

Drive-induced racking moment ≈ 14 N·m. A 300 N impact 0.4 m off beam center ≈ **120 N·m** — nearly an order of magnitude more.

Levers, in order of effect:

1. **Bearing block spacing on each Y rail** — dominant term, stiffness goes roughly as spacing². Target **250–300 mm**. Sets rail length: 400 mm travel + 300 mm spacing + block length ≈ **750 mm Y rails**.
2. **Beam torsional stiffness** — closed section over open.
3. **Preloaded MGN12H blocks, not V-wheels** — V-wheels have ~10× the compliance and will brinell under repeated impulse.
4. **Short mallet standoff** — an in-plane impact `h` below the beam makes a pitch moment `F·h`. Free stiffness.

### Position-dependent stiffness

Belt free-span length varies with position in CoreXY, so effective stiffness varies maybe 2× across the workspace. **Run impact numbers at the far corner, not center** — halving `k` raises excursion ~40%.

---

## 8. Budget

| Item | Est. |
|---|---|
| 6 ft table, used | $100 |
| 2× NEMA 23 | $50 |
| 2× DM542T | $32 |
| 48 V 350 W supply | $30 |
| 2× magnetic encoders | $10 |
| Belts, pulleys, idlers | $35 |
| MGN12 rails + 5 blocks (~2.5 m) | $90 |
| Extrusion, brackets, feet | $70 |
| Arducam OV9281 | $40 |
| Teensy 4.0 | $25 |
| Misc (printing, fasteners, wiring, E-stop, limits) | $50 |
| **Subtotal** | **$532** |
| Raspberry Pi, if not owned | +$80 |

**~$130 over even with flexibility.** Levers, best first:

1. **Scavenge from the robotics club** — extrusion, fasteners, printing, maybe rails and a Pi. Highest-leverage move; could be worth $150+.
2. **Use a laptop for vision** instead of a Pi — also gives far more CV headroom.
3. **MGN9 instead of MGN12** — saves ~$30, costs stiffness (acceptable on X, less so on Y).
4. **5 ft table** — saves ~$30 plus shorter rails, but only 3% timing margin.
5. **V-slot wheels** saves ~$60 — *resist this one*, it directly attacks the thing that matters most.

---

## 9. Numbers: measured vs assumed

**Verify these early.** Several are load-bearing and were guessed at.

| Quantity | Status | How to verify |
|---|---|---|
| Restitution e ≈ 0.7 | **Assumed** | Film a puck bouncing off the mallet, measure in/out speeds |
| Puck mass 40–42 g | **Assumed** | Weigh it — home tables vary 20–45 g |
| Belt stiffness ~100 N/mm | **Estimated** | Hang a known weight from the carriage, measure deflection |
| Carriage mass 0.7 kg | **Design target** | Weigh once built |
| Latency ~30 ms | **Estimated** | Flash an LED in frame, timestamp detection vs command |
| Contact time 1–3 ms | **Assumed** | Hard to measure; accept the range |
| Puck speeds 5–12 m/s | **Assumed** | Measure actual opponents from camera data |
| Acceleration 25 m/s² | **Design target** | Determined by what the drivetrain achieves |
| Stepper torque curves | **Datasheet** | Trust, but verify at 1455 RPM |
| Kinematics, geometry | **Derived** | Solid |

**Latency and belt stiffness are the two to measure first** — everything downstream depends on them.

---

## 10. Suggested 11-week schedule

| Weeks | Milestone |
|---|---|
| 1–2 | Buy and measure table; build frame; square and level |
| 3–4 | Gantry moving, homing, jog over serial — **visible progress checkpoint** |
| 5 | Camera mounted; homography; puck detection at full frame rate |
| 6 | Camera→gantry calibration; closed-loop "follow the puck" |
| 7 | Prediction with wall reflections; interception |
| 8 | Strategy state machine; attack strokes |
| 9 | Encoder correction loop; robustness |
| 10 | Tuning, goal detection, scoring, safety guard and E-stop |
| 11 | Buffer and demo prep |

**"Follow the puck" by week 6 is the demo that de-risks everything** — it proves sensing, calibration, and motion all work together, and it's impressive to a grader well before game logic exists.

---

## 11. Safety

Non-optional, and graders like seeing it:

- **Guard** over the robot's half
- **Hardware E-stop** cutting motor power
- **Driver current limits**

A 2 m/s paddle near someone's hand is a real hazard.

---

## 12. Corrections log

Figures that were wrong during earlier discussion. Use the values in this document instead.

| Claim | Correction |
|---|---|
| Step-loss via "126 N brake, compute coast distance" | Wrong twice — a stepper is a nonlinear spring (`T_hold·sin(50Δθ)`, peaking at one full step), and the belt was ignored despite being 8× softer and dominant. Corrected model in §7. |
| `v_peak = √(a·d/2)` | Not any profile's formula. Correct: **`v_peak = √(a·d)`**. Everything was low by 41%. |
| Table margin table | Move time was never actually compared to available time, and half-table-width (400 mm) was used as the defensive move when it should be goal-mouth scale (150 mm). The 6 ft recommendation survives, for a different reason. |
| CoreXY diagonal force "roughly half" | **71%** (1/√2). |
| "Set separate per-axis limits" | Exactly wrong — that's the box constraint. Use the L1 diamond, or plan in motor space. |
| CoreXY resists impact better than H-bot | **No.** Identical structure → identical stiffness. CoreXY removes a *drive-induced* moment only. |
| "Offset between belt line of action and beam center" (H-bot racking) | Misleading — implies centering the clamp would fix it. The couple originates at the beam ends from unequal segment tensions. |

---

## Open questions

- [ ] Team sign-off on gantry vs five-bar
- [ ] Actual table sourced and measured
- [ ] Confirm what can be scavenged from the robotics club
- [ ] Measure latency and belt stiffness once hardware exists
- [ ] Decide Pi vs laptop for vision

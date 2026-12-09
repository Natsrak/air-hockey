# Air-hockey simulation coordinates

All distances are meters. The origin is the bottom-left corner of the rectangular
playing-surface bounds at the robot end: +x spans the width, +y points toward the
opponent, and +z points upward. The current XML surface spans x = 0–0.6564 and
y = 0–1.358. Its center is (0.3282, 0.679).

To migrate an old centered position, add (0.3282, 0.679). Velocities do not change.
The XML's slide-joint `ref` values equal their body x/y positions, so `qpos`, body
world positions, and position-actuator targets all use the same coordinates.
The `home` keyframe provides matching initial actuator targets when using the XML
directly; the Python wrappers synchronize controls during reset.

The mallet center spans x = 0.0367–0.6197 and y = 0.0367–0.6423: full width,
robot half, inset by the existing 0.0367 m radius. These rectangular limits do not
model the rounded corners or establish safe physical gantry limits. Rail contact
still applies. The previous XML accidentally restricted half the width instead.

The playing surface is in the first quadrant. The physical rails extend beyond
its bounds, and puck joint limits retain runout behind both goals (including
negative y behind the robot goal). These are intentional, so goal crossings can
be detected. Existing rail names `end_neg` and `end_pos` mean robot and opponent
ends respectively. Capsule endpoints are 160 mm apart at each goal, but their
8 mm radii leave a 144 mm clear opening; RL goal checks use that clear gap.

## Dimensions to reconcile before calibration

This coordinate migration preserves existing geometry, masses, and contact
settings. Sources currently disagree:

| Source | Width × length | Puck radius | Mallet radius |
|---|---|---|---|
| Simulation XML | 656.4 × 1358 mm | 27.5 mm | 36.7 mm |
| Study test metadata | 660.4 × 1348.74 mm | 28 mm | — |
| `docs/gantry-current-state.md` | 655 × 1340 mm | 28 mm | 49.5 mm |

Confirm the final measured geometry before changing dimensions or treating the
simulated mallet workspace as a hardware command envelope.

## Contact study handoff

### Measured corner insert and nubs

Karstan measured the upper-right corner (x-max, y-max); all four corners are
identical mirrored assemblies. Both nubs are the same material as the curved
insert, and the puck contacts them.

| Measurement | Opponent-end-rail nub | Right-long-rail nub |
|---|---:|---:|
| Band width along rail | 9.525 mm | 9.525 mm |
| Inward protrusion | 1.5 mm | 1.5 mm |
| Band location from imaginary inner-rail intersection | approximately 104.775 mm | approximately 104.775 mm |
| Additional location reference | 152 mm from goal | — |
| Start of corner material from intersection (clarified) | approximately 55 mm | approximately 55 mm |
| Clearance under nub above table | less than 1 mm | less than 1 mm |

The 104.775 mm measurement locates the **band center**, using a rectangular
piece of paper aligned with the straight rails to establish their imaginary
intersection. The puck cannot pass beneath the bands.

Eight `nub_*` collision geoms now model the bands. Each is a capsule along the
rail, with radius 1.5 mm and endpoint separation 6.525 mm, giving total width
9.525 mm and maximum inward protrusion 1.5 mm. The centerline lies on the nominal
inner rail face at puck-center height, z=0.8 mm. This is a rounded planar contact
approximation, not a reconstruction of the band's full 3D shape or clearance.
The existing simulation constrains the puck to planar motion.

Corner segments and straight insert portions use the `corner` default class;
nubs inherit it through `corner_nub`. Their contact values remain placeholders.
Karstan subsequently confirmed an approximate **63.5 mm inside puck-contact
radius** (127 mm diameter), excluding the nubs. This now defines a circular
quarter-arc on each corner, approximated with 24 capsule segments. The capsule
centerlines use radius `inside_radius + rail_capsule_radius`, so capsule
thickness is accounted for. The polygonal approximation is slightly inward of
the ideal circle between vertices (less than 0.04 mm with current settings).

Straight insert sections connect the curve to each band. Their material boundary
is provisionally at the band center (104.775 mm); this is a modeling assumption,
not a separately confirmed measurement. The earlier 55 mm material-start reading
is retained above for provenance but is not used as a radius or boundary. The
reference point on the goal for the 152 mm measurement remains unspecified.

### Updating measurements

Edit `decision_making/physics/table_geometry.json`. All distances there are in
**millimeters**, including:

| Setting | Current value | Meaning |
|---|---:|---|
| `corner_inner_radius_mm` | 63.5 | Inside circular contact radius, excluding nubs |
| `corner_segments` | 24 | Number of capsule segments per quarter-circle |
| `corner_material_extent_mm` | 104.775 | Material transition distance along either rail from imaginary intersection; provisional |
| `nub_center_from_corner_mm` | 104.775 | Band-center distance along the rail |
| `nub_width_mm` | 9.525 | Total band width, including rounded ends |
| `nub_protrusion_mm` | 1.5 | Maximum extension inward from the straight rail face |

From `src/` (same on macOS and Windows), run:

```sh
python decision_making/physics/generate_geometry.py
python decision_making/physics/generate_geometry.py --check
python -m pytest decision_making/tests -q
```

Generation updates all four curves, connecting rail sections, material
transitions, and eight nubs together. It preserves XML outside the marked
boundary block, including contact defaults, masses, joints, and actuators.
`--check` reports stale XML without writing. Invalid dimensions are rejected
before writing. The generator requires only Python's standard library.

Keep contact tuning in the XML defaults; edit measured corner/nub geometry in
JSON, then regenerate. Nub rounding is an approximation tied to protrusion, not
a separately measured edge radius. This configuration does not yet parameterize
table/puck/mallet dimensions: those still require coordinated XML and Python
wrapper changes as described above. The generator reads table size, rail
thickness, goal endpoints, and puck height from the existing XML.

`physicsStudy/review_trials.py` (removed; see [docs/ARCHIVE.md](../../../docs/ARCHIVE.md)) defined camera-oriented wall labels. Map these by
axis, not by their names as viewed in the simulator:

| Study label | Boundary | Simulation geometry |
|---|---|---|
| top | x-min | `rail_left_straight` |
| bottom | x-max | `rail_right_straight` |
| left | y-min | `rail_end_neg_left`, `rail_end_neg_right` |
| right | y-max | `rail_end_pos_left`, `rail_end_pos_right` |

The local result CSVs inspected on 2026-11-09 give these descriptive fits, using
accepted rows and `sum(v_normal_in * v_normal_out) / sum(v_normal_in**2)`:

| Result set | Accepted bounces | Normal restitution fit |
|---|---:|---:|
| trial1_top | 10 | 0.4704 |
| trial2_top | 1 | 0.4752 |
| trial3_top | 5 | 0.4699 |
| trial4_bottom | 10 | 0.4035 |
| trial5_bottom | 8 | 0.4450 |
| trial7_left | 6 | 0.6157 |

These are measured velocity-ratio targets, not fitted MuJoCo `solref`/`solimp`
values. Generated `results/` files were ignored by Git; this table records the
local snapshot rather than promising those files exist in every checkout. The
measured trials are now kept in `data/physics_study/`.
Synthetic `gui_*_smoke` results are excluded. No accepted normal-restitution rows
were available in `trial6_right.csv`. Corner combined-speed results do not identify
a unique material restitution; see [data/physics_study/README.md](../../../data/physics_study/README.md) for limitations.

Next calibration work should reconcile geometry, choose reviewed physical trial
sets, and fit simulated incoming/outgoing velocities at the intended timestep.
Check each wall's normal and tangential response and validate on held-out bounces.
The existing `solref`, `solimp`, and friction values remain placeholders in this
migration; no measured paddle or corner contact parameters have been installed.

## RL environment variants and opponent model

The canonical XML now includes an opponent mallet (blue in the raw XML, coral in
the project viewers; `opponent_x/y` joints,
`opponent_x/y_target` actuators), mirroring the robot workspace about midfield.
Its X range is 0.0367–0.6197 m and Y range 0.7157–1.3213 m. The `home` keyframe
includes both mallets. Opening the XML directly displays both.

The Python wrapper keeps single-mallet loading as its default for existing
interception/physics callers: it removes the opponent before compiling the XML.
Use `AirHockeyPhysics(two_mallets=True)` to retain both. Reset accepts opponent
position/velocity; step accepts opponent_target; state then includes opponent
x/y/vx/vy. Both variants share the canonical table and contact settings.
The original one-mallet XML was saved unchanged in
`decision_making/old/air_hockey_single_mallet_before_two_player_2026-11-11.xml`
(since removed; see [docs/ARCHIVE.md](../../../docs/ARCHIVE.md)).
See `decision_making/rl/README.md` for the three separate task interfaces.

## Canonical gantry motion limits

`gantry_motion.MotionLimits` is the source of defaults for newly constructed
interception, return, and match robot planners: speed **1.5 m/s**, CoreXY motor
acceleration **11 m/s²**, X acceleration **11 m/s²**, and Y acceleration **7 m/s²**.
The coupled motor constraints still apply during diagonal motion and checked
braking. Planner constructors and new velocity-campaign generators inherit these
values rather than maintaining separate speed/acceleration defaults.

Explicit environment overrides and saved checkpoints keep their recorded values.
Legacy motor-only checkpoints retain their original feasible envelope when
loaded; these defaults do not reinterpret or certify historical policies.

# Part 2A — vision to shot planning, with a fake controller only

The current puck/paddle HSV settings are unchanged. This step connects one calibrated puck observation to the existing `trajectory_planning.shot_planner.plan_shot()` and shows its result on the live image. It imports the team's planner, but does not import `serial_controller.py`, open a serial port, upload firmware, or move the mechanism. Simulation replies are immediate and do not represent controller or physical motion timing.

## Run

From the ECE459 root with the Mac Python environment activated:

```sh
python puckTracking/tracking.py --dry-run
```

The saved version-2 millimeter calibration is required. Keep the camera in its calibrated position. This entry point needs the full repository so it can import `trajectory_planning`; use Python 3.9+ with compatible NumPy for that external module (the current Mac environment is 3.11). The earlier standalone capture/calibration tools retain their separate compatibility.

1. Click the exposed paddle surface to select its cyan proxy. This is for visual exclusion/identity, not a physical paddle position measurement.
2. Put the puck stationary on the LEFT, inside the displayed provisional purple robot workspace, with room behind it for staging and ahead for follow-through.
3. Press **p** once. The following fresh frame supplies the puck observation. Multiple qualifying red objects, a missing paddle proxy, or an invalid/stale position reject the attempt.
4. A successful plan is drawn in magenta: staging point, contact point, and strike target. The thin gray puck-to-goal line indicates the intended shot direction. The guides connect waypoints only: they are not the firmware's full cubic path or an obstacle collision check.
5. The plan is frozen with its source frame number, even if the puck moves afterward. Further presses of p do nothing until **r** explicitly resets. Press p again after reset to test another placement.
6. **q** closes the preview. Existing x/m controls clear the paddle selection and show its mask.

No automatic repeated shots, velocity estimation, interception, or live motor backend is included.

## Coordinates and provisional geometry

Vision is millimeters with upper-left origin, X down across width, and Y right along length. The robot defends left and shoots right. This matches the documented gantry axis directions for an upper-left robot-end corner, so the default `table_to_planner_mm` is explicitly identity. No stale right-defending assumption or length reflection is applied. The bridge then divides by 1000 for the meter-based shot planner. Fake wire commands multiply planner meters by 1000. Heading is computed by the planner in its own coordinate frame.

`configs/dry_run.json` supports a signed axis swap/reflection plus translation for a later explicitly verified motor frame. The inverse mapping places the planner's points back on the camera image. It disallows hidden scale changes. Calibration and shot-configuration rink orientation must agree.

The initial configuration is **provisional and simulation-only**:

- Table bounds 655 mm wide by 1340 mm long, from `docs/gantry-current-state.md`.
- Puck radius 28 mm and paddle radius 49.5 mm, from the documented measured diameters.
- Staging 120 mm behind contact; follow-through endpoint 40 mm beyond the puck. These are geometric starting values, not strike-speed settings.
- Mallet-center workspace X=54.5–600.5, Y=54.5–600 mm, copied as estimates from `gantry/config.h`.
- Simulated start `(327.5, 300)` mm near the center of that workspace. The purple start cross is NOT the measured paddle position.
- Goal `(327.5, 1340)` mm at the far/right end. Verify actual goal geometry before any physical integration.
- Freshness limit 250 ms after host frame receipt. It does not bound unknown sensor/USB buffering age.

Both `geometry_verified` and `workspace_verified` remain false. The table-frame coordinates, dimensions, physical home, software walls, firmware signs and reachable region still require hardware verification. These flags do not unlock a live mode: no live implementation exists here.

The team planner checks full-table paddle margins; the bridge separately checks staging/contact/follow-through against the provisional mallet-center workspace without applying the paddle radius twice. This is an endpoint check, not proof that a firmware trajectory is feasible or safe. The fake controller also checks commanded endpoints. Actual timing, acceleration, CoreXY motor-space limits, braking and full-path validation remain the real gantry firmware's responsibility.

## Simulated JSON sequence and reports

For a successful attempt, the fake controller records:

1. `SET_POS` for the simulated initial mallet position, and `ACCEPTED`.
2. `MOVE` to staging, `ACCEPTED`, `DONE`.
3. `MOVE` to follow-through, `ACCEPTED`, `DONE`.

Each command has an ID and uses the existing JSON field/unit conventions. Moves arrive at rest (`v_mm_ms: 0`); the real intended strike would contact the stationary puck before arrival. This dry run does not predict contact speed. No message is transmitted. See `configs/gantry_commands.example.json` for an illustrative sequence.

If a fake movement is rejected, the sequence stops and records a fake STOP; it does not issue the remaining strike. If observation/geometry validation fails, no movement messages are generated. Rejected attempts also require r before retrying.

An attempt writes one timestamped JSON report under `puckTracking/logs/dry_run/` with the source frame/observation, configuration, planner/table millimeter waypoints, simulated messages/replies, status, and host planning/total processing times. `physical_motion_ms` and `controller_planning_ms` are null: no physical movement or Pico planning was measured. Logs are ignored by Git. The preview saves no video or camera frames.

## External blockers — no files outside puckTracking edited

Before Part 2B (real motion), coordinate these with the team:

- `trajectory_planning/demo.py` uses `x`/`y` where `move_and_wait` requires `x_m`/`y_m`. The bridge calls the planner directly and does not run that broken demo.
- `trajectory_planning/serial_controller.py` lacks startup SET_POS/CONFIG handling, state-stream dispatch, speed/time parameters, and complete PREEMPTED/ABORTED handling. Its blocking response reader discards unrelated messages. The fake bridge does not use it.
- `gantry/` JSON firmware requires actual hardware bring-up; the repository says it has not yet run on hardware. `corexy_pico/` is a different text-command bench controller and is not a JSON fallback.
- Firmware signs differ across bench/game sketches; physical direction checks and measured walls are mandatory before interpreting a vision target as a motor target.
- Firmware state is derived from commanded step counts; there are no encoders, so it does not prove physical arrival or identify lost steps. The current visual paddle proxy is also not a true paddle-center measurement.
- Existing planner defaults use illustrative dimensions/radii. The bridge supplies explicit dry-run configuration without modifying the external defaults.
- The external planner uses dataclasses, NumPy typing, and built-in generic annotations that do not run unchanged on Ubuntu 18.04's Python 3.6. Nano integration needs a separate agreed dependency/compatibility approach.
- Root requirements include both `serial` and `pyserial`; reconcile dependencies with the team before a real serial environment. Do not install the unrelated `serial` package for this bridge; it needs no serial library.

Read the current hardware docs before touching physical firmware. No motor tests are authorized by this dry-run command.

## Offline checks

From `puckTracking`:

```sh
python -m unittest test_shot_bridge test_calibration_paddle test_diagnostics test_nano test_puck_tracker test_rink_tracker test_pico_link -v
```

Tests use the team's real planner and a fake controller. They cover mm/meters and axis conversion, known waypoint geometry, one-trigger/one-frame behavior, missing/ambiguous/stale observations, workspace rejection, a rejected staging command preventing follow-through, serialized command lengths and IDs, simulation-only reports, and absence of a serial import. Hardware state and physical motion are not tested.

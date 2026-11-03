# Contact-goal packet preview — trajectory planning belongs to gantry/

> Current first-test mode is **arrive at rest**. `contact_speed_mm_ms` defaults to 0; the MOVE omits `v_mm_ms` and `t_ms`, matching the unchanged shared SerialGantry client. The contact angle still offsets the paddle-center target geometrically, but does not constrain arrival direction when speed is zero. This tests positioning/touching, not a reliable strike. Explicit nonzero-speed packet generation remains available for later, but is not used by the current shared-client wrapper.
>
> `rest_gantry.py` adds scoped SET_POS initialization around an existing SerialGantry instance. Give it a hardcoded **physical paddle-center position in meters**, declare that stopped position once after boot, and wait for the matching controller STATE before sending MOVE. Do not use the visible-sector proxy centroid as the physical center. The user-specified hardcoded paddle start is X=0.34805 m, Y=0.3429 m (348.05, 342.9 mm); physically place the stopped paddle there before initialization. No physical port is opened by the dry-run command.

The architecture is now:

**HSV puck center → calibrated table millimeters → paddle-center contact geometry → gantry MOVE packet → `gantry/trajectory.cpp` plans motion.**

`puckTracking` does not import the Python `trajectory_planning` package, create staging/follow-through points, calculate motor paths, choose trajectory durations, generate speed ramps, or generate steps. The maintained bridge prepares the requested end position and velocity only. `gantry/trajectory.cpp` is the authoritative motion planner; the controller's step-generation layer executes that trajectory.

## Preview the packet without connecting motors

From the ECE459 root:

```sh
python puckTracking/tracking.py --dry-run
```

1. Click the exposed paddle surface for its cyan identity proxy. That centroid is not used as the physical motor origin.
2. Place the puck stationary inside the left purple workspace, **beyond the simulated purple start cross along the rightward strike direction**. With the configured start Y=342.9 mm, the puck must be more than 77.5 mm ahead (Y>420.4 mm) so its contact point is ahead of the start.
3. Press **p**. One fresh, unambiguous puck observation prepares one contact request. It does not replan continuously or command motors.
4. The magenta point is the **paddle center at contact**. Its arrow is the desired arrival heading, 100 mm long, not a path. The actual path is not calculated or drawn in this host-only preview.
5. **r** resets for a new explicit request; **q** quits. The prepared goal stays frozen to its source frame until reset.

The purple rectangle and start cross are provisional simulation inputs, not measured hardware limits or current physical paddle position. No serial library or serial device is opened in this mode. There is no live-mode option.

## Contact geometry and packet

For the selected angle in table coordinates:

```text
direction = [cos(angle), sin(angle)]
contact_center_mm = puck_center_mm - (puck_radius_mm + paddle_radius_mm) * direction
```

The adapter maps this contact position and direction into the gantry frame. Positions include the origin offset; directions do not. A heading is recomputed with atan2 in the gantry frame after any swap/reflection. All positions stay in **millimeters** throughout; there is no conversion to/from meters.

The default frame is identity because the robot defends left, scores right, and uses upper-left origin, +X down across width, +Y right along length. Verify actual firmware signs and origin before physical operation.

A puck at `(327.5, 450)` mm, with radii 28 and 49.5 mm and heading +Y, produces contact center `(327.5, 372.5)` mm. The packet is:

```json
{"id":2,"cmd":"MOVE","x_mm":327.5,"y_mm":372.5,"angle_rad":1.5707963267948966}
```

`contact_speed_mm_ms=0` means arrive at rest; speed is omitted from the default wire packet. A positive value would request a moving arrival and would require extending the shared client or using another explicit packet sender. The gantry receives one newline-terminated JSON object and determines whether the trajectory is feasible under its current limits. Heading matters only with a nonzero arrival speed.

`arrival_time_ms` defaults to null, so `t_ms` is omitted: the firmware chooses a feasible duration. A positive configured value is sent as `t_ms`; the host still does not generate a trajectory. Encoding disallows NaN and caps each line at the existing 255-byte contract.

The firmware owns the current commanded state, trajectory duration, cubic generation, per-motor speed/acceleration checks, whole-path/workspace checks, braking after contact, and motor stepping. Validating a contact endpoint here does not prove the path or braking is safe. The controller can reject the request; a production host must handle that result. The first test assumes the real paddle is already behind the stationary puck; this bridge does not route it around the puck.

## Settings and one-time initialization

`configs/dry_run.json` is now **version 2**. Old version-1 host-planner configuration is deliberately rejected; old reports are retained as historical artifacts.

- `table_to_gantry_mm`: explicit signed axis mapping and translation, default identity.
- `contact_angle_table_rad`: default pi/2, toward the right goal.
- `contact_speed_mm_ms`: default 0, arrive at rest for the first test.
- `arrival_time_ms`: null by default; let the Pico planner choose duration.
- `start_position_gantry_m`: `[0.34805, 0.3429]`, the user-specified hardcoded paddle-center start in meters. The loader derives `[348.05, 342.9]` mm for the preview; no duplicate start is stored in the JSON.
- Physical geometry remains provisional: table 655×1340 mm, puck radius 28 mm, paddle radius 49.5 mm, mallet-center workspace X=54.5–600.5 and Y=54.5–600 mm.
- Freshness limit: 250 ms from host frame receipt, excluding unknown sensor/buffer age.

No `staging_distance_mm`, `follow_through_mm`, or planner-meter settings are used. Both verification flags remain false; they do not unlock live motion.

The fake controller records a simulated SET_POS acknowledgment, then **one MOVE acknowledgment**. It does not calculate a path, report DONE, update its position to the target, or claim physical arrival. Reports explicitly state `trajectory_planned: false`, `host_generated_path: false`, and `trajectory_owner: gantry/trajectory.cpp`.

For real hardware, SET_POS is separate initialization after boot: declare a known, stopped physical paddle position once. Do not resend SET_POS for each shot or use the partial visible paddle centroid as that position. Subsequent MOVE requests start from the gantry's own current commanded state.

The fake dry run includes SET_POS in each independently reset simulation only. This is not the intended per-shot command sequence on an already initialized physical gantry. See `configs/gantry_commands.example.json` for the initialization-plus-contact example.

## Reports and boundaries

A trigger writes `logs/dry_run/contact_<UTC timestamp>.json` inside `puckTracking`. It contains the source observation, requested contact geometry, canonical fake packet/replies, and host contact-calculation timing. No images/video are saved. `controller_planning_ms` and `physical_motion_ms` are null because no firmware or physical movement was run.

Missing/ambiguous/stale puck observations, a missing paddle identity proxy, out-of-workspace contact targets, and a simulated start on the wrong side of contact are rejected. Reset with r before retrying. The visible paddle proxy is required here only to avoid mistaking the red paddle for the puck; manual selection remains temporary and is not a requirement of the MOVE packet.

The integration target is exclusively **`gantry/`**. `corexy_pico/` is a separate demonstration/bench program and is not used as a fallback. No files outside `puckTracking` have been edited. No firmware has been uploaded.

Before a physical test, verify gantry initialization, physical origin/directions, measured walls, and conservative speed/acceleration limits. The existing shared serial client can send this rest-arrival goal unchanged. The scoped RestGantry wrapper adds SET_POS/state confirmation without changing the shared client; broader production state/rejection handling remains future work. The existing Python demo/shot planner is no longer a dependency or blocker for this contact-goal bridge.

## Offline checks

From `puckTracking`:

```sh
python -m unittest test_shot_bridge test_calibration_paddle test_diagnostics test_nano test_puck_tracker test_rink_tracker test_pico_link -v
```

The contact tests check millimeter units, coordinate/heading mapping, radius-offset contact geometry, zero-speed omission and optional positive speed, optional arrival time, newline/size/finite-number packet validation, next-frame one-shot behavior, rejected inputs, a single MOVE only, absence of fake completion/path claims, and blocked imports of both `trajectory_planning` and serial. The gantry C++ planner has its own tests in `gantry/test`; this Python preview neither replaces nor duplicates that planner.

Use the same settings for initialization rather than repeating the numeric start elsewhere:

```python
settings, adapter = load_shot_settings(DEFAULT_SHOT_CONFIG)
link = RestGantry.from_settings(existing_serial_gantry, settings)
link.initialize_start()  # Declare known physical start, then verify controller state.
```

Constructing the wrapper itself does not connect a port or move hardware. These coordinates are a software declaration, not homing or an instruction to move there.

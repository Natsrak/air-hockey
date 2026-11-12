# Pico switch homing

Current safety behavior is documented in [LIMIT_INTERRUPTS.md](LIMIT_INTERRUPTS.md). Both active Pico images now share GPIO-interrupt stopping and one HOME-only recovery attempt; homing is 30/3/15 mm/s. `home_pico.py --home` defaults to home only; add `--park` explicitly. Earlier disabled-switch, old-pin, old-speed and automatic-parking notes below are historical and superseded by that guide and homing_settings.json. New firmware must be flashed before these protections apply.

Source implementation is integrated into gantry.ino and motion.cpp. No homing occurs on boot. HOME explicitly starts it. The checked-in generated header is disabled because physical configuration is incomplete. This implementation has not been compiled or tested on hardware. No firmware upload is part of preparing these files.

## Files

- homing_settings.json: editable six-switch measurements, wiring, reference groups, phase bounds, and safe workspace.
- validate_homing.py: settings validation, no hardware access.
- generate_homing_config.py: translates settings into homing_config_generated.h. This generates text; it does not compile/upload firmware or contact hardware.
- homing.h/cpp: per-axis seek/release/latch/pull-off/clear state machine.
- motion.cpp/h: core-1 switch sampling, bounded homing steps, mailbox start/cancel/status, coordinate reset and normal limit protection.
- gantry.ino: HOME/SWITCHES commands, STOP handling, progress, final STATE position, and normal-motion gating.
- home_pico.py: USB host utility; read-only switch query by default, explicit --home for motion.
- test/test_homing.cpp and test/test_homing_settings.py: offline regression sources for a later validation session.

## Confirmed wiring and geometry

| Name | Current GP | Axis/direction | Absolute endpoint mm |
|---|---:|---|---:|
| top_left | 22 | -Y | 55.245, BOTH left switches |
| bottom_left | 0, rewire pending | -Y | group only |
| top_right | 20 | +Y | 639.445, BOTH right switches |
| bottom_right | 15 | +Y | group only |
| top_middle | 21 | -X | 54.864 |
| bottom_middle | 10 | +X | 608.076 |

Coordinates are paddle center, X down/Y right, millimeters from upper-left inner playing-surface corner. +Y endpoint=674.37-34.925=639.445. +X endpoint=660.4-52.324=608.076. All entered contacts are NC-to-ground, internal pull-up, active HIGH. Verify actual electrical behavior later: LOW unpressed, HIGH pressed or disconnected. GPIOs are GP numbers, not header pin numbers.

TODO: rewire bottom_left from reserved GP0 to a verified free pin, update gpio, then clear rewiring_required. It is not silently reassigned. All generated switch inputs and homing stay disabled while validation fails.

## Settings still required

Choose axes.x.home_endpoint and axes.y.home_endpoint, such as x_min and y_min, and confirm homing_order. The selected group supplies the reference coordinate; legacy home_switch/use_for_homing fields are informational and not used by the new generator. Fill seek/release/latch maximum travel, clearance, phase timeout, and measured_safe_workspace_mm. Safe normal bounds must be inside switch endpoints, with clearance sufficient to reach those bounds. Speeds are mm/s, timeouts seconds, debounce milliseconds. Defaults 5/1/2 mm/s are provisional. Do not enable until wiring and these mechanical limits are reviewed.

## Homing operation

Core 1 homes one axis at a time in configured order. It seeks slowly, stops on the first raw switch activation, confirms the stopped switch state, backs off until released, approaches again at latch speed, assigns the measured paddle-center coordinate, pulls off until released, and moves the additional clearance. An initially pressed reference starts by releasing. Both axes must finish within the safe workspace with switches clear before homed becomes true. The Pico then holds the final step-count position and reports it through STATE; host planning can use that position without SET_POS.

Paired Y policy is require_both_at_first_contact: either raw switch immediately inhibits steps toward that endpoint. At the stopped debounce/latch point BOTH must be pressed before accepting a shared coordinate; otherwise ERROR paired_switch_mismatch. It never continues pushing into one stop to reach the other, and does not square the gantry. If pairs cannot activate together mechanically, measure a single-switch reference or design a separate squaring procedure before using this policy.

Firmware checks phase time and counted travel, inconsistent/opposite switches, switch release, step timing faults, and final workspace. STOP cancels homing, holds the current counted position, and leaves homed=false. This is a slow constant-speed homing routine; emergency edge stopping is immediate rather than normal trajectory braking. Step counts cannot detect a disconnected motor or skipped steps. Normal MOVE uses firmware trajectory planning; neither host nor camera performs homing decisions.

## Commands for a later hardware session

After completing settings, generate the header (no compilation or USB):

```sh
puckTracking/.venv/bin/python gantry/validate_homing.py
puckTracking/.venv/bin/python gantry/generate_homing_config.py
```

To intentionally keep an incomplete configuration disabled, --disabled-template writes a disabled header. Never hand-enable the generated header. Regenerate after every settings change, then compile/upload in a separate session with motor power off.

On the NEW firmware only, inspect inputs without motion:

```sh
puckTracking/.venv/bin/python gantry/home_pico.py --port YOUR_PICO_PORT
```

An actual homing request, only when hardware setup is ready:

```sh
puckTracking/.venv/bin/python gantry/home_pico.py --port YOUR_PICO_PORT --home
```

Equivalent serial commands:

```json
{"id":1,"cmd":"SWITCHES"}
{"id":2,"cmd":"HOME"}
{"cmd":"STATE"}
{"cmd":"STOP"}
```

HOME replies ACCEPTED, publishes type=homing progress with axis/phase, then DONE or ERROR. homed=false throughout motion and after failure. MOVE, SET_POS, LIMITS, and a second HOME are refused during homing. CONFIG exposes homing_enabled and homing_config digest. STATE exposes homing and home_phase during homing, plus position_source: unknown, manual_set_pos, or switch_homing. Successful HOME establishes switch_homing; SET_POS changes it to manual_set_pos; switch trips or homing errors invalidate it. SWITCHES reports each named input; disabled inputs report pressed=null. SWITCHES replies can exceed the 255-byte command-input limit; the host reads full newline-terminated replies.

Use puckTracking/stationary_puck_test.py after homing: it preserves controller STATE, requires position_source=switch_homing, uses CONFIG workspace, and does not send SET_POS. The original camera_contact.py known-start workflow remains available separately and will overwrite the reference if used directly. See puckTracking/HARDWARE_DEMO_SEQUENCE.md.

## Offline validation commands for later

```sh
puckTracking/.venv/bin/python -B -m unittest discover -s gantry/test -p 'test_homing_settings.py'
clang++ -std=c++17 -Igantry gantry/test/test_homing.cpp gantry/homing.cpp -o /private/tmp/test_homing
/private/tmp/test_homing
```

These new integration sources and regression cases are prepared but have not been compiled or executed in this source-only session.

## First powered-run configuration

User confirmed standalone six-switch input test works. Current pins: top_left GP21, top_right GP20, bottom_left GP7, bottom_right GP15, top_middle GP22, bottom_middle GP6. GP6/GP7 are explicitly repurposed from future encoder reservations. The checked-in settings/header now enable homing with X-min first, Y-min second. Seek/latch/backoff are 5/1/2 mm/s. Release/latch travel bounds are 10 mm, post-release clearance 5 mm. Seek bound is measured endpoint span plus 20 mm; phase timeout is ceiling(seek bound / 5 mm/s + 10 s). The normal workspace is provisionally inset 5 mm from measured switch endpoints, not independently measured. Earlier disabled/GP0 paragraphs describe previous preparation status; these values supersede them.

Paired-Y policy remains strict: stop at first raw edge; require both reference switches during the stopped debounce/latch point. ERROR paired_switch_mismatch means do not force the mechanism further.

## Current homing speed update

User requested faster homing after the first slow run. Current seek/latch/backoff values are 20/2/10 mm/s for both axes. Phase timeout is ceiling(max(seekTravel/20, latchTravel/2, releaseTravel/10)+10 seconds). These supersede the earlier 5/1/2 defaults. Reference coordinates, travel bounds, paired-switch policy and clearance are unchanged. Stop any running homing sequence and upload the rebuilt firmware with motor power OFF before retrying; speed changes are not live serial settings.

## Current first-pressed reference policy

User selected use_first_pressed_reference after paired_switch_mismatch. Either Y reference switch now stops approach and can complete the stopped debounce/latch. The shared endpoint coordinate is used: Y-min 55.245 mm, Y-max 639.445 mm. These measurements were originally taken with both switches pressed; applying them to the first switch is an explicit approximation and may introduce a repeatable offset. This supersedes strict-pair instructions above. No pushing to a second switch or automatic squaring occurs. Release requires all switches in the selected group to clear, then the configured clearance is applied. Normal direction-sensitive limit protection continues stopping on any switch.

## Parking after homing

The host command home_pico.py --home now parks the paddle after successful homing at the midpoint of the defensive blue dots, derived from puckTracking/configs/rink_measurements.json: table X=330.2 mm, Y=207.645 mm. It rechecks switch-homed stopped STATE and CONFIG workspace, uses the existing table-to-gantry transform and shared SerialGantry meter API, and requests one rest-arrival MOVE. Parking uses normal movement limits, separate from slow homing. No hardcoded SET_POS is sent. --no-park keeps the paddle at homing clearance instead. A raw JSON HOME command by itself still ends at clearance; the host utility adds parking.

If the Pico remains homed, puckTracking/park_paddle.py --port YOUR_PICO_PORT parks without rehoming. If power/reset, manual movement, or a fault invalidates the physical reference, re-home first. Future use of encoders is separate; homed positions remain step-count estimates.

# Gantry serial protocol (J1010 ↔ Pico)

The contract between the strategy/vision side (J1010) and the gantry controller
(Pico, `gantry/gantry.ino`). Firmware owner: Patrick.

## Transport

- USB serial (the Pico's native USB). Baud rate is ignored; 115200 is fine.
- One JSON object per line, `\n`-terminated, in both directions. Lines are at most 255 bytes.
- Opening the port does **not** reset the Pico (unlike the Uno), so there's no need to sleep after opening.

## Frame and units

- **Table frame**, same as `trajectory_planning/`: origin at the corner of the playing surface on the robot's end, x across the table, y toward the opponent.
- Positions in **mm** and speeds in **mm/s**. Times in **ms**. Angles in **rad**, measured from +x toward +y (`atan2(vy, vx)`, as in `trajectory_planning/geometry.py`).
- All positions are the **mallet center**.
- Soft walls (from `gantry/config.h`, placeholders until measured): x 54.5–600.5, y 54.5–600. Ask with `CONFIG`.

## Commands (J1010 → Pico)

`id` is optional on every command. It is an integer that's echoed in replies, so use a fresh one per MOVE.

| cmd | Fields | Does |
|---|---|---|
| `MOVE` | `x_mm`, `y_mm` (required); `angle_rad`, `v_mm_s`, `t_ms` (optional) | Go to (x, y) and arrive moving at `v_mm_s` along heading `angle_rad`, `t_ms` after the Pico receives the line. Without `v_mm_s` it arrives at rest. With `t_ms` absent or 0 it goes as fast as the limits allow. |
| `STOP` | none | Brake to a stop in a straight line at full deceleration. |
| `SET_POS` | `x_mm`, `y_mm` | Declare where the mallet is now. Only allowed while stopped. **Required once after boot** before any MOVE (no homing switches yet). |
| `LIMITS` | `v_mm_s`, `a_mm_s2` (either) | Set the per-motor speed and acceleration limits. Only allowed while stopped. Capped at 2500 mm/s and 40000 mm/s². |
| `CONFIG` | none | Reply with the limits, the walls and `homed`. |
| `STATE` | none | Send one state line now. |
| `STREAM` | `hz` | State lines per second. 0 turns them off. Default 100. |

Example:

```json
{"id": 7, "cmd": "MOVE", "x_mm": 330, "y_mm": 420, "angle_rad": 1.5708, "v_mm_s": 1200, "t_ms": 180}
```

## Replies (Pico → J1010)

Replies carry `status` (and `id` when the command had one):

| status | Meaning |
|---|---|
| `ACCEPTED` | Planned and queued. For MOVE, `t_ms` is the planned arrival time after receipt, which is useful when you didn't give one. |
| `DONE` | The MOVE reached its goal state (position and velocity). The mallet may still be braking afterward. |
| `PREEMPTED` | A newer MOVE (or SET_POS) replaced this one before it arrived. |
| `ABORTED` | A STOP replaced this one. |
| `ERROR` | Rejected, with `reason`. **The previous motion continues unchanged.** |
| `CONFIG` | Reply to CONFIG. |

Error reasons:

| reason | Meaning |
|---|---|
| `not_homed` | No SET_POS since boot. |
| `too_fast` | A motor would exceed the speed limit. |
| `too_hard` | A motor would exceed the acceleration limit. |
| `out_of_bounds` | The path, or the braking after arrival, would leave the soft walls. |
| `no_solution` | No arrival time up to 5 s works. This usually means arriving fast near a wall. |
| `too_late` | `t_ms` is shorter than the ~3 ms the Pico needs to start the move. |
| `bad_time`, `missing_xy`, `bad_json`, `unknown_cmd`, `line_too_long`, `moving` | Malformed or ill-timed command. |
| `stop_leaves_bounds` | STOP would brake into a wall. The current path already ends stopped inside the walls, so it continues. |

### State stream

Sent at the STREAM rate (default 100 Hz):

```json
{"type":"state","t_ms":123456,"a":4000,"b":-2000,"x_mm":50.0,"y_mm":150.0,"vx_mm_s":0,"vy_mm_s":812.5,"moving":true,"homed":true,"move_id":7}
```

- `t_ms`: the Pico's clock (ms since boot), for latency measurement and time sync.
- `a`, `b`: motor step counts, which are what was actually stepped. x/y come from these (20 steps/mm).
- `vx_mm_s`, `vy_mm_s`: the planned velocity at this instant. There are no encoders yet, so lost steps are invisible.
- `move_id`: the MOVE in progress. It's absent once that MOVE is DONE.
- `faults` (only when nonzero): count of segments where step generation fell behind or was clamped. A nonzero value is a firmware bug.

State lines have `type` and no `status`, so code that waits for replies can skip them.

## Motion semantics

- **A new MOVE replaces the current one.** You don't need to wait for DONE. The Pico plans from where the mallet is *commanded* to be ~3 ms from now (position and velocity), so motion stays smooth. Sending a corrected MOVE every camera frame is the intended use.
- **Path shape:** each axis follows a cubic in time that matches the current position/velocity and the goal position/velocity. It is not a straight line in general.
- **After arrival**, unless a new MOVE comes, the mallet brakes in a straight line at full deceleration, then holds. Braking distance from per-motor speed v is v²/(2a), along the direction of travel. Plan strikes so this stays inside the walls, or the MOVE is rejected.
- **Limits are per motor.** CoreXY: motor A = x + y, motor B = x − y. A move along x or y uses both motors equally. A 45° diagonal loads one motor twice as hard, so diagonals are about 1.19× slower for the same distance.

### Sizing moves (for the planner)

For a move from rest to rest over `D = max(|Δx + Δy|, |Δx − Δy|)` (the busier motor's travel), the cubic needs:

- peak motor acceleration `6·D / T²`
- peak motor speed `1.5·D / T`

So the fastest rest-to-rest time is `T = max(sqrt(6·D / a_max), 1.5·D / v_max)`. That is about 22% slower than an ideal bang-bang profile. A trapezoidal profile for rest-to-rest moves is a possible later upgrade.

## Startup

1. Power: Pico (USB) first, 36 V last. Off in reverse.
2. Put the mallet at a known spot by hand, e.g. the goal-mouth center.
3. `{"cmd":"SET_POS","x_mm":327.5,"y_mm":100}`
4. Optionally `{"cmd":"LIMITS","v_mm_s":1500,"a_mm_s2":15000}`. Defaults are 300 and 3000 (gentle).
5. Send MOVEs.

## Notes for `trajectory_planning/serial_controller.py`

`SerialGantry` already speaks this protocol: `MOVE` with `x_mm`/`y_mm`/`angle_rad`, waiting on `ACCEPTED` then `DONE`, and `STOP`. To use the rest of it:

- Add `v_mm_s` (mm/s, i.e. m/s × 1000) and `t_ms` to the MOVE message.
- Send `SET_POS` once after connecting, or every MOVE fails with `not_homed`.
- `move_and_wait` raises on `ERROR`, which is correct. `PREEMPTED` and `ABORTED` will time it out, since it only looks for `DONE`.

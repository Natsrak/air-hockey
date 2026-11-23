# Interception

Run the complete hardware pipeline from `refactor/`.

```sh
bash run_continuous.sh
```

Edit the launcher’s model path, serial port, camera, and session duration at the top of [run_continuous.sh](../run_continuous.sh). A model path in the script can be absolute or relative to the launcher. The model stays separate from the runtime and can be changed without rebuilding firmware. Use `bash run_continuous.sh validate` to check settings without opening devices. The live runner supports 8- and 12-input policies. Models requiring the 16-input `opponent_position_v1` schema are rejected before motion. Goal events and score counters remain zero in this runner.

Set `trigger_mode` and `trigger_y_mm` in `settings.json`. The launcher’s optional `TRIGGER_MODE` and `TRIGGER_Y_MM` values override JSON only when filled in. A blank launcher value keeps one active setting in JSON.

| `trigger_mode` | When policy control starts |
| --- | --- |
| `crossing` | The puck arms beyond the trigger, then starts on an incoming crossing. |
| `visible` | A reliable puck on the defensive side of both the trigger and return lines starts control. If the measured puck passes the return line toward the opponent’s half, the paddle returns to center. Requires continuous mode. |
| `approach` | A measured incoming puck starts control anywhere in the eligible area. |

For `match_2d_v4` exports, the live runner accepts the 12-input `goal_v1` contract and maps the two actions to X/Y targets. It runs the selected trigger mode and does not supply live score events.

The launcher sets its listed options explicitly. Other settings, including tracking grace and goal-directed speed, come from `settings.json`. To use only JSON settings, call `python3 refactor-intercept/intercept.py` from the root and set `execute` in that file. With `execute` off, the runner uses a virtual stationary mallet and leaves the serial port closed. Relative model paths in JSON are resolved beside that JSON file. Workspace clamping is available for 2D policies and applies to execution targets while retaining trained observation and action scaling. `seconds: 0` allows continuous sessions until Ctrl+C. Keep `log` set to `null` for terminal-only output. Set `PRINT_DECISIONS="true"` in the launcher to see every policy decision.

Set `PADDLE_ONLY="true"` in the launcher for paddle reports, a short READY line, and fault or recovery messages. Routine homing progress, calibration details, trial transitions, move acknowledgements, and policy decisions are hidden in this mode. Set it to `false` to restore routine runner output. This is a terminal filter and has no effect on control or optional file diagnostics.

In visible mode, `visible_return_y_mm: null` uses the measured rink midpoint (674.37 mm with the bundled measurements). To move only the return line, enter a Y coordinate in millimeters. If the puck disappears during an active visible-mode trial with a 2D model, the runner can request one bounded forward search in +Y after the tracking grace period. The default is up to 25 mm over one second, from fresh idle telemetry and inside the configured motion workspace. Policy control resumes when the puck is reliably measured again and the next policy move can replace the search. If the search ends without a detection, the runner returns to center. Set `occlusion_search_mm` to 0 to disable it.

Set `min_motion_y_mm` to add a lower Y boundary during 2D policy operation. For example, 66 keeps targets and planned paths at or beyond the 66 mm parking line, including approach and braking. The runner raises its parking target if the configured floor is higher than the model’s parking Y. Physical HOME and the initial park from HOME use the measured firmware workspace. The Pico must report `move_y_floor: true` in CONFIG when the option is enabled. Use `null` to disable the extra floor.

For a timing experiment, set `CAMERA_INTERCEPT_TIMING="true"` in the launcher or `camera_intercept_timing: true` in interception JSON. It requires `crossing` mode and a 2D model without its own timing output. The host assumes straight, constant-speed puck motion and predicts first contact at the model’s target using its trained contact radius. It sends the remaining time at serial dispatch, subtracting `camera_timing_lead_ms` (5 ms default) as an adjustable USB allowance. It skips targets with no measured puck, no predicted contact, or less than 20 ms remaining. Infeasible timed moves follow the existing planner rejection path. Parking and centering remain untimed. Set `PADDLE_ONLY="false"` and `PRINT_DECISIONS="true"` to see predicted contact times, skips, and accepted MOVE durations.

Set `GOAL_DIRECTED_SPEED_M_S="0.2"` in the launcher to aim policy moves at the opponent’s goal. A blank value uses `goal_directed_speed_m_s` in this folder’s `settings.json`. Zero disables goal aiming. The policy still chooses X and Y. The worker computes the angle from that target, after any workspace clamping, toward the midpoint of the far end and sends it with a nonzero arrival speed. This is the direction of motion **at arrival**, so the Pico planner may approach from a different direction. The worker caps speed for the CoreXY motor limit. For a velocity-output model this replaces its arrival velocity while preserving its position target and any requested duration. Parking and return-to-center moves do not use goal aiming.

Tracking grace and planner rejections follow the legacy trial behavior. Camera or motion faults discard the interrupted trial. Recovery checks fresh camera data and valid idle, switch-homed telemetry before parking and rearming. A camera reopen requires recalibration. Limit HOME belongs to the Pico. A failed recovery leaves the process paused with the reason in diagnostics. Ctrl+C exits and requests STOP for a live motion session.

Keep the gantry travel clear during a live session. If the same Pico reconnects in a clean, idle, unhomed state after an apparent reset, the runner reports and sends HOME automatically. After successful HOME and switch verification, it reapplies the model limits, parks, and resumes with a fresh trial. Active or failed firmware limit recovery follows its separate recovery path.

# Interception

Run the complete hardware pipeline from `refactor/`.

```sh
bash run_continuous.sh
```

Edit the launcher’s model path, serial port, camera, trigger mode, and session duration at the top of [run_continuous.sh](../run_continuous.sh). A model path in the script can be absolute or relative to the launcher. The model stays separate from the runtime and can be changed without rebuilding firmware. Use `bash run_continuous.sh validate` to check settings without opening devices. Live opponent-position models require an additional sensor and fail validation before HOME.

| `trigger_mode` | When policy control starts |
| --- | --- |
| `crossing` | The puck arms beyond the trigger, then starts on an incoming crossing. |
| `visible` | A reliable puck on the defensive side of the trigger starts control. Policy targets remain limited to that side. Requires continuous mode. |
| `approach` | A measured incoming puck starts control anywhere in the eligible area. |

The launcher sets its listed options explicitly. Other settings, including tracking grace and goal-directed speed, come from `settings.json`. To use only JSON settings, call `python3 refactor-intercept/intercept.py` from the root and set `execute` in that file. With `execute` off, the runner uses a virtual stationary mallet and leaves the serial port closed. Relative model paths in JSON are resolved beside that JSON file. Workspace clamping is available for 2D policies and applies to execution targets while retaining trained observation and action scaling. `seconds: 0` allows continuous sessions until Ctrl+C. Keep `log` set to `null` for terminal-only output. Set `PRINT_DECISIONS="true"` in the launcher to see every policy decision.

Tracking grace and planner rejections follow the legacy trial behavior. Camera or motion faults discard the interrupted trial. Recovery checks fresh camera data and valid idle, switch-homed telemetry before parking and rearming. A camera reopen requires recalibration. Limit HOME belongs to the Pico. A failed recovery leaves the process paused with the reason in diagnostics. Ctrl+C exits and requests STOP for a live motion session.

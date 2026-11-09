# Air hockey physics study

**Record first, analyze offline.** See [COMMANDS.md](COMMANDS.md) for individual commands and stationary-paddle/corner studies.  Full-resolution camera capture is separate from puck detection and physics calculations. No real-time control or motors.

Run the complete wall study from the Mac repository root:

```sh
puckTracking/.venv/bin/python physicsStudy/run_wall_study.py
```

It prompts for collision type, wall/corner when relevant, name and readiness, records on the Jetson, transfers and processes on the Mac, opens trial review, plots, then offers video pruning. Use `--collision wall --wall top`, `--collision paddle --paddle-mode stationary`, or `--collision corner --corner top-left`; add `--name` to choose an output basename. Use `--wall top --name trial2_top` to specify choices, and `--prune` for cleanup without a final prompt.

See [STUDIES.md](STUDIES.md) for examples and the individual stages:

1. On the Jetson: `python3 physicsStudy/record_study.py --seconds 30 --air-state on`
2. On the Mac: fetch recordings with `sync_jetson.py fetch`.
3. Extract calibrated positions with `process_study.py`, then use `review_trials.py` on the Mac: Space marks trial start/end, `n`/`b` step frames, `p` plays, and `q` saves a named PNG/CSV pair in `results/`. Choose `--wall top|bottom|left|right` and an optional `--name`; otherwise the next `trialN_wall` name is assigned. `study_analysis.py` provides the broader automatic friction report.

The Mac is the source of truth; `sync_jetson.py deploy` sends only the recorder and puck-radius config to `~/air-hockey-study`. Generated recordings stay in ignored `runs/` folders and are fetched to `runs/jetson/` on the Mac.

`calibrate_study.py` retains the earlier standalone calibration check; the current recording workflow calibrates offline on the Mac. It reuses the puckTracking landmark detector and table measurements.

Earlier camera diagnostics are retained in `camera_test.py`, `linux_camera_probe.py`, and the native Swift experiments. [CAMERA_FINDINGS.md](CAMERA_FINDINGS.md) records the investigation. The working study capture mode is Linux/V4L2 native MJPEG at 1280×720, 120 FPS; full decoded MJPEG processing is intentionally deferred until after capture.

[STUDIES.md](STUDIES.md) documents velocity-fit windows and frame counts, restitution for different collision types, the automated test suite, and explicit post-review video cleanup.

Generated recordings/results are ignored by Git. A small `examples/` folder keeps selected top/bottom PNG/CSV pairs. Paddle/corner impact detection uses sharp velocity changes; `i` can override impact and paddle centers are clicked manually.

# Removed in the December 2026 cleanup

These paths were removed from this branch because they're superseded, one-off, or unused by anything live. Nothing is lost: every file is still on `main` at commit `8a551c3` (Dec 7, 2026). To view one:

```sh
git show 8a551c3:<path>
```

To check out the whole old tree:

```sh
git worktree add ../aha-archive 8a551c3
```

These two commands are the same on macOS and Windows.

## Removed paths

| Removed path | What it was | Replaced by |
|---|---|---|
| `gantry/` | First Pico firmware, before homing, scoreboard and arrival timing were added | `src/refactor/refactor-movement/gantry/`. Its Arduino/Pico test stubs are in `src/refactor/tests/stubs/`. |
| `gantry/HOMING.md`, `LIMIT_INTERRUPTS.md`, `MOTOR_PULLDOWNS.md` | November firmware notes: old switch pins, home-only trip recovery, and procedures using the removed bring-up tools | Current settings in `src/refactor/refactor-movement/gantry/homing_settings.json`; procedures in `src/refactor/README.md`, `refactor-homing/README.md` and `refactor-movement/README.md` |
| `scoreboard/` | Standalone scoreboard Pico | The scoreboard is built into the gantry firmware (`scoreboard_io.cpp`, `goal_detector.h`). The goal-detector test now lives in `src/refactor/tests/`. |
| `puckIntercept/`, `puckTracking/` | Early vision and analytical-intercept prototypes (Oct–Nov) | `src/refactor/refactor-vision/` and `refactor-intercept/` |
| `trajectory_planning/`, `tests/test_shot_planner.py`, `tests/test_units.py` | Early shot planner and its tests | The firmware planner plus `src/refactor/air_hockey_control/` |
| `decision_making/hardware/run_policy.py`, `run_continuous.sh` | November single-shot Jetson policy runner | `src/refactor/refactor-intercept/intercept.py`. The workspace helpers it held are now `src/decision_making/hardware/workspace.py`. |
| `decision_making/old/` | Snapshots of Nov 13 environments and observation code | Current environments in `src/decision_making/rl/` |
| `decision_making/blender/` | Blender renders and convex decomposition used to build the table mesh | `src/decision_making/physics/air_hockey.xml` (generated from `table_geometry.json`) |
| `decision_making/physics/table.stl` | Table mesh, not referenced by the XML | — |
| `decision_making/hardware/scripted_defender.py`, `cluster/defensive_imitation.py`, `cluster/defensive_line.py`, `cluster/moving_defender_replays.py` | Unused, undocumented experiment code | — |
| `decision_making/rl/configs/interception_{1d_banks_fast,1d_banks_fast_centered,2d_banks_fast,2d_long}.json` | Unreferenced configs | — |
| `tools/campaign_automation/{deep_learning_diagnosis,recovery_report}.py`, `tools/compare_match_opponent_position.py` | One-off analysis scripts | — |
| `physicsStudy/` (code) | Wall-bounce recording and review tools (depended on `puckTracking/`) | The measured trials are kept in `data/physics_study/`. |
| `corexy_pico/`, `gantry_uno_test/`, `pin_test/`, `upload.py` | Bring-up sketches (buffer check, Uno bench test, FastAccelStepper demo) and their uploader | `src/refactor/refactor-movement/movement.py build/flash` |
| `recovery/velocity_20261116/` | One-off recovery of a Nov 16 cluster run | — |
| `.venv-corexy/` | A Python virtual environment that had been committed by accident | `requirements.txt` + `SETUP.md` |
| `pico-usb.log`, `pico-squares.log` | Serial logs from Dec 3 square tests | — |
| `benchmarking/movement_square_20230302T135650_422763Z*` | Byte-identical copies of the Dec 3 K4 run | `data/benchmark_results/2026-12-03/k4/run-01/` |
| `Jetson_Deployment.md`, `EMBEDDED_TODO.md` | Deployment guide and to-do list for the `puckIntercept` runtime | `src/refactor/README.md` |
| `docs/background-design-sept.md` | September design reasoning, largely superseded | `docs/gantry-current-state.md` |
| `docs/report-*.md`, `decision_making/DEV_PIPELINE.md` | Internal report-drafting notes and an outdated folder guide | `README.md` (Evaluation), `src/decision_making/README.md` |
| `physicsStudy/STUDIES.md` | Recording and review procedure for the wall-bounce study | `data/physics_study/README.md` (results only) |
| `decision_making/visualization/test.py` | Scratch script | `src/decision_making/visualization/run_simulation.py` |

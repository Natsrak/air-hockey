# Known issues

## Running the tests on Windows

The project was developed on macOS and Linux, where the full suite runs (the cluster and the Jetson are Linux). On Windows the simulation, training, evaluation and viewers work, but about 50 tests fail for platform reasons, not code bugs. All of them fail the same way on `main`. From `src/`:

```sh
python -m pytest decision_making/tests tools refactor/tests touchscreen --ignore=tools/campaign_dashboard
```

The Windows-only failures fall into these groups:

| Cause | Affected tests |
|---|---|
| Tests call `bash` on shell scripts (`*.sh`, `*.sbatch`). On Windows, `bash` is usually WSL's, which can't open the Windows path it is given. | `refactor/tests/test_launcher.py`, the cluster setup and upload tests (`test_cluster_account`, `test_cluster_sweep`, `test_campaign`, `test_velocity_actions`, `test_timed_actions`, `test_curriculum_v2`, …), `touchscreen/test_controller_picker.py` |
| `signal.SIGUSR1`/`SIGUSR2` don't exist on Windows | `touchscreen/test_home_screen.py` (score and camera-warning tests) |
| Creating symlinks needs Windows Developer Mode (`WinError 1314`) | `test_extensions`, `test_campaign::test_real_campaign`, `test_hardware_curriculum` |
| Windows can't replace a file that is still open (`WinError 32`) | `tools/test_import_benchmark.py`, `test_deep_velocity_campaigns` |
| SSH host keys for the cluster | `test_cluster_account::test_dashboard_refresh_uses_netid`, `tools/campaign_dashboard` |
| Process memory (RSS) isn't measured on Windows | `test_policy_benchmark::test_benchmark_reports_latency_budget_and_memory` |
| Path separators in an expected-output list | `test_campaign5::test_failed_cycles_restart_from_last_promotion_with_fresh_seeds` |

Running the suite under WSL avoids all of these. The dashboard tests also need `--import-mode=importlib` (`python -m pytest tools/campaign_dashboard --import-mode=importlib`).

## Fails on every platform

- **`match_2d_recorded` config:** `decision_making/rl/configs/match_2d_recorded.json` points at a placeholder capture (`trajectory-capture.REPLACE_ME`), so `test_policy_viewer` and `test_interactive_puck` fail for that one config until a real recorded capture is put there.
- **C++ parity tests** (firmware planner vs. Python model) are skipped when no C++ compiler is on `PATH`.
- **macOS passive viewers** need `mjpython` instead of `python` (see [SETUP.md](../SETUP.md)).

## Outside this repository

- **Training outputs aren't in git.** Every run writes to `src/decision_making/runs/`, and the cluster dashboard caches to `.campaign-dashboard/` in the working directory. Both are git-ignored because of their size. Experiment reports that cite them (`EXPERIMENT_HISTORY.md`, `EXPERIMENT_INVENTORY.md`) give the paths as plain text.
- **The model last selected for play** (`models/campaign_4/rank01_task533_full_rail_speed_cap6_seed523000_ft524000.npz`) is in the repo only as its NumPy export. Its `.pt` checkpoint is on the cluster, so the simulation viewer can't open it (see [models/README.md](../models/README.md)).
- **The Jetson's copies** of `refactor/`, `touchscreen/` and the vision settings may carry edits that aren't in this repository.

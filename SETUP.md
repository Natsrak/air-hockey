# Setup

Everything in this guide runs on a laptop (macOS or Windows). You don't need the robot to train or watch the policies. Hardware setup (the Jetson, Pico firmware and touchscreen) is at the end.

## 1. Requirements

- **Python 3.10 or newer.** The project is tested with 3.12.
- **Git.**
- Optional:
  - a C++ compiler (`c++`/`clang++` on macOS; MSVC or MinGW `g++` on Windows), for the firmware parity tests;
  - [arduino-cli](https://arduino.github.io/arduino-cli/latest/installation/), to build the Pico firmware;
  - **Windows only:** [Git Bash](https://git-scm.com/downloads) or WSL, for the `.sh` scripts and `rsync`.

## 2. Install

macOS (Terminal):

```sh
git clone <repository-url> air-hockey-autonomously
cd air-hockey-autonomously
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
git clone <repository-url> air-hockey-autonomously
cd air-hockey-autonomously
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`torch` installs the CPU build by default. For an NVIDIA GPU, install the matching CUDA wheel from [pytorch.org](https://pytorch.org/get-started/locally/) before installing the requirements.

## 3. Conventions used in every guide

- **Run commands from the repository root.** Each command calls the virtual environment's Python directly (`.venv/bin/python` on macOS, `.venv\Scripts\python.exe` on Windows), so the environment never needs to be activated.
- **`PYTHONPATH=src`.** The packages (`decision_making`, `refactor`, `tools`, `touchscreen`, `benchmarking`) live in `src/` and import each other by those names, so each command puts `src/` on Python's path:
  - macOS: prefix the command with `PYTHONPATH=src`.
  - Windows: start the line with `$env:PYTHONPATH = "src";` (it then stays set for that PowerShell window).
- **Paths** are relative to the repository root, e.g. `models/...` and `src/decision_making/...`. Forward slashes work in PowerShell too.
- **Guides inside `src/`** (for example `src/decision_making/rl/README.md`) were written to run from `src/`, as `python -m ...` with `../models/...` paths. Either run them from `src/` with the environment activated (`source ../.venv/bin/activate` on macOS, `..\.venv\Scripts\Activate.ps1` on Windows; if PowerShell refuses, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once), or run them from the root as above, changing `../models/` to `models/`.
- **macOS MuJoCo viewer:** a passive viewer window (seeded playback, `view_policy` without `--interactive`/`--self_play`) must be started with `.venv/bin/mjpython` instead of `.venv/bin/python`. `mjpython` is installed with `mujoco`. The interactive and self-play viewers use plain `python` everywhere.
- **Shell scripts** (`*.sh`, `*.sbatch`) run on macOS, Linux, the Jetson and the Duke cluster. On Windows, run them from Git Bash or WSL.
- **Long commands** are written on one line, so they paste as one command.

## 4. Check the install

macOS:

```sh
PYTHONPATH=src .venv/bin/python -m pytest src/decision_making/tests -q
PYTHONPATH=src .venv/bin/python src/decision_making/physics/generate_geometry.py --check
```

Windows:

```powershell
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m pytest src/decision_making/tests -q
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe src/decision_making/physics/generate_geometry.py --check
```

Some tests are skipped automatically:

- the C++ parity tests, when no compiler is found;
- the MJX tests, when `mujoco-mjx`/JAX is not installed;
- the MPS test, when you're not on Apple silicon.

Windows-specific limits are listed in [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md).

## 5. Watch a trained policy (smoke test)

macOS:

```sh
PYTHONPATH=src .venv/bin/python -m decision_making.visualization.view_policy models/campaign_4/rank01_task533_full_rail_speed_cap6_seed523000_ft524000.pt --self_play
```

Windows:

```powershell
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m decision_making.visualization.view_policy models/campaign_4/rank01_task533_full_rail_speed_cap6_seed523000_ft524000.pt --self_play
```

A window opens with two frozen policies playing each other. Drag the puck with the mouse; press **N** for a new rally.

## 6. Watch a recorded video

The demo and technical walkthrough are on YouTube ([demo](https://www.youtube.com/watch?v=Dk5R0mwvGyE), [technical walkthrough](https://www.youtube.com/watch?v=Yuqxo8Va94A)). The hardware recordings are in [videos/](videos/). To open one in QuickTime Player (macOS) or the default video player (Windows):

macOS:

```sh
open -a "QuickTime Player" videos/hardware_runs/trajectory-overlay-self_play_first_goal.mp4
```

Windows:

```powershell
Start-Process videos\hardware_runs\trajectory-overlay-self_play_first_goal.mp4
```

## 7. Open the notebook

[notebooks/campaign0_training_curves.ipynb](notebooks/campaign0_training_curves.ipynb) is saved with its plots, so GitHub shows them. To rerun it, install Jupyter once and open it:

macOS:

```sh
.venv/bin/python -m pip install notebook
.venv/bin/python -m jupyter notebook notebooks/campaign0_training_curves.ipynb
```

Windows:

```powershell
.venv\Scripts\python.exe -m pip install notebook
.venv\Scripts\python.exe -m jupyter notebook notebooks/campaign0_training_curves.ipynb
```

## 8. Hardware (optional)

The robot side is documented beside its code:

| Task | Guide | Where it runs |
|---|---|---|
| Deploy the gameplay runtime to the Jetson and flash the Pico | [src/refactor/README.md](src/refactor/README.md) | Laptop → Jetson over SSH |
| Touchscreen app (home screen, model picker, benchmarks) | [src/touchscreen/README.md](src/touchscreen/README.md) | Jetson |
| Hardware benchmarks K1–K6 | [src/benchmarking/README.md](src/benchmarking/README.md) | Jetson + laptop |
| Pico firmware settings, homing and flashing | [src/refactor/refactor-movement/README.md](src/refactor/refactor-movement/README.md), [src/refactor/refactor-homing/README.md](src/refactor/refactor-homing/README.md) | Laptop or Jetson |
| Hardware wiring and the serial protocol | [docs/gantry-current-state.md](docs/gantry-current-state.md), [docs/serial-protocol.md](docs/serial-protocol.md) | — |

To install arduino-cli:

- **macOS:** `brew install arduino-cli`
- **Windows:** `winget install ArduinoSA.CLI` (then open a new terminal)

Install the Pico core and ArduinoJson once, on both systems:

```sh
arduino-cli config add board_manager.additional_urls https://github.com/earlephilhower/arduino-pico/releases/download/global/package_rp2040_index.json
arduino-cli core update-index
arduino-cli core install rp2040:rp2040
arduino-cli lib install ArduinoJson
```

## 9. Duke cluster (optional)

Large training campaigns ran on the Duke Computer Science cluster under Slurm. Setup and submission are in [src/decision_making/cluster/README.md](src/decision_making/cluster/README.md). Cluster jobs run on Linux. From a laptop you only need `ssh` and `rsync`; on Windows, use WSL.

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
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
git clone <repository-url> air-hockey-autonomously
cd air-hockey-autonomously
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

`torch` installs the CPU build by default. For an NVIDIA GPU, install the matching CUDA wheel from [pytorch.org](https://pytorch.org/get-started/locally/) before installing the requirements.

## 3. Conventions used in every guide

- **Run Python from `src/` with the virtual environment active.** The packages (`decision_making`, `refactor`, `tools`, `touchscreen`, `benchmarking`) import each other by those names, so `src/` must be the working directory:

  ```sh
  cd src
  ```

  Commands written as `python -m ...` are identical on macOS and Windows. Forward slashes in paths work in PowerShell too.
- **Trained models** are in the top-level `models/` folder, so from `src/` they are `../models/...`.
- **macOS MuJoCo viewer:** a passive viewer window (seeded playback, `view_policy` without `--interactive`/`--self_play`) must be started with `mjpython` instead of `python`. `mjpython` is installed with `mujoco` into the venv. The interactive and self-play viewers use plain `python` everywhere.
- **Shell scripts** (`*.sh`, `*.sbatch`) run on macOS, Linux, the Jetson and the Duke cluster. On Windows, run them from Git Bash or WSL.
- **Long commands** are written on one line, so they paste into both shells.

## 4. Check the install

From `src/`, on either OS:

```sh
python -m pytest decision_making/tests -q
python decision_making/physics/generate_geometry.py --check
```

Some tests are skipped automatically:

- the C++ parity tests, when no compiler is found;
- the MJX tests, when `mujoco-mjx`/JAX is not installed;
- the MPS test, when you're not on Apple silicon.

Windows-specific limits are listed in [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md).

## 5. Watch a trained policy (smoke test)

From `src/` (same command on macOS and Windows):

```sh
python -m decision_making.visualization.view_policy ../models/good/good_pt/CAMPAIGN_3/xy_selfplay_seed402_task185_step000262144.pt --self_play
```

A window opens with two frozen policies playing each other. Drag the puck with the mouse; press **N** for a new rally.

## 6. Hardware (optional)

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

## 7. Duke cluster (optional)

Large training campaigns ran on the Duke Computer Science cluster under Slurm. Setup and submission are in [src/decision_making/cluster/README.md](src/decision_making/cluster/README.md). Cluster jobs run on Linux. From a laptop you only need `ssh` and `rsync`; on Windows, use WSL.

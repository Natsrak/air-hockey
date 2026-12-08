# Attribution

## AI development tools

The team used AI coding agents heavily, as the course allows. The team set the goals, designed the experiments and the hardware, ran and checked every result, and decided what to keep. The agents wrote much of the code and the experiment write-ups to the team's specifications. Who used what:

| Tool | Used by | Main use |
|---|---|---|
| OpenAI Codex (chat and agent modes) | Karstan Bock, Jonah Wolf | Simulation, RL training and evaluation, cluster campaigns, benchmarks |
| Claude Code (Claude Opus) | Patrick Zheng | Pico firmware, hardware benchmarks, touchscreen, Jetson runtime fixes, this repository's reorganization |

### Codex: simulation, RL and the cluster (Karstan, Jonah)

**What was hand-written.** Karstan wrote these by hand, with guidance from AI assistants: [rl/networks.py](src/decision_making/rl/networks.py), [rl/ppo_agent.py](src/decision_making/rl/ppo_agent.py), [rl/rollout_buffer.py](src/decision_making/rl/rollout_buffer.py) and the first version of [rl/train_ppo.py](src/decision_making/rl/train_ppo.py).

**What was generated.** Everything else in `src/decision_making/` and `src/tools/` was generated with Codex from the team's plans, including later revisions of `train_ppo.py`. The commit history records examples:
- environments and physics updates (`cfb1b55`, Nov 11);
- the PPO training and evaluation scripts (`aaaf3f6`, Nov 12: "Codex implemented the train and evaluate files as well as helped work through PPO challenges");
- the Slurm upload and job code for the Duke cluster (`16b8524`, Nov 13);
- the campaign runners, Optuna sweeps and the training dashboard;
- unit tests, first generated and then reworked by hand (`f533d1e`, Oct 16: "vibe coded test cases that pass. Gonna rework and understand what is going on");
- an early benchmarking script (`4fd5698`, Dec 3);
- the Campaign 4–5 self-play and bank-shot training (branch `codex/jonah-next`).

**How it was used.** [src/decision_making/workflow.md](src/decision_making/workflow.md) is the loop the team followed for each experiment:
1. Choose the environment or reward change and draft it with Codex in Plan mode, using the [reward-experiment prompt](src/decision_making/rl/REWARD_EXPERIMENT_PROMPT.md).
2. Answer Codex's questions and approve the plan.
3. Have Codex implement it, submit and monitor the cluster jobs, then rank, download and export the top models.
4. Watch the models in the MuJoCo viewer and decide the next change.

**What the team designed, checked or reworked.**
- **The PPO core started from a course homework template.** The homework's network became the actor-critic. The order in which the pieces were filled in (network, action sampling, GAE buffer, update, training loop) is recorded in [rl/TEMPLATE_GUIDE.md](src/decision_making/rl/TEMPLATE_GUIDE.md).
- **Bugs found through evaluation and fixed:**
  - a puck–paddle collision bug that could jam the two together. Fixing it meant rerunning the 84-run refire experiment.
  - floating-point rounding at the velocity limit;
  - planner rejection rising to 99.8% while contact looked good. After that, rejection became a tracked metric.

  All three are in [EXPERIMENT_HISTORY.md](src/decision_making/EXPERIMENT_HISTORY.md).
- **The team chose** the observation set (audited in [rl/OBSERVATION_AUDIT.md](src/decision_making/rl/OBSERVATION_AUDIT.md)), the rewards and curricula, and the promotion gates.

### Claude Code: firmware, hardware tests, runtime (Patrick)

**What was generated.** 33 commits on `main` carry a `Co-Authored-By: Claude` trailer. They cover:
- the K1–K6 benchmark tools and their analysis (`src/benchmarking/`);
- the K6 ring detector;
- Pico firmware changes (limit-switch configuration, travel limits, homing speed, the scoreboard reset);
- the touchscreen benchmark screens and the music player fix;
- the lost-puck search loop in the Jetson runtime;
- the report notes.

Patrick specified each change, flashed and ran it on the table, and decided pass/fail rules himself. For example, he restated K2, K3a, K5 and K6 on Dec 7 after seeing what the original rules actually measured.

**What was reworked.** Several benchmark analyses were corrected after review against hardware data: the K6 caliper drift formula (`2a40bc5`), missing wall offsets in the K6 ground truth (`3e09745`), and K4 results filed under the wrong date (`cf5a7cc`).

**This reorganization (Dec 2026).** Claude Code:
- merged `codex/jonah-next`;
- moved the code into the course's folder layout and removed stale files (listed in [docs/ARCHIVE.md](docs/ARCHIVE.md));
- wrote this file, `README.md`, `SETUP.md` and the folder READMEs, and updated the guides with macOS and Windows commands;
- made the training code import on Windows ([portable_lock.py](src/decision_making/portable_lock.py));
- moved the workspace helpers into [hardware/workspace.py](src/decision_making/hardware/workspace.py);
- gave every simulation view the self-play viewer's look ([visualization/theme.py](src/decision_making/visualization/theme.py)). Colors and layout are Jonah's; only the sharing is new.

Those files say so in their headers.

**Code comments.** Every code file in `src/decision_making/` and `src/tools/` starts with an attribution comment: "AI attribution: generated with AI coding assistance (OpenAI Codex)…", or "hand-written by Karstan Bock…" for the four files above. The files written for this reorganization say so in their module docstring.

## Libraries

| Library | Use | License |
|---|---|---|
| [MuJoCo](https://github.com/google-deepmind/mujoco) | Table physics and viewers | Apache 2.0 |
| [PyTorch](https://pytorch.org/) | Actor-critic networks and PPO training | BSD-3 |
| [Gymnasium](https://gymnasium.farama.org/) | Environment API | MIT |
| [Optuna](https://optuna.org/) | Hyperparameter sweeps | MIT |
| [NumPy](https://numpy.org/) | Jetson inference, analysis | BSD-3 |
| [OpenCV](https://opencv.org/) | Puck detection, calibration, video | Apache 2.0 |
| [Matplotlib](https://matplotlib.org/) | Plots | PSF-based |
| [Plotly](https://plotly.com/python/) | Training dashboard | MIT |
| [pyserial](https://github.com/pyserial/pyserial) | USB serial to the Pico | BSD-3 |
| [GLFW](https://www.glfw.org/) (via the `glfw` package) | Interactive viewer windows | zlib |
| [pytest](https://pytest.org/) | Tests | MIT |
| [arduino-pico](https://github.com/earlephilhower/arduino-pico) | Pico W Arduino core | LGPL 2.1 |
| [ArduinoJson](https://arduinojson.org/) | Pico JSON protocol | MIT |

## Data, models and other resources

- **All data was collected by the team.** That includes the wall-bounce trials in `data/physics_study/`, the benchmark runs in `data/benchmark_results/` and the hardware videos. No external datasets were used.
- **All models in `models/` were trained by the team** from random initialization or from the team's own earlier checkpoints. No pretrained models were used.
- **The PPO structure follows the course homework template** (see above) and the standard PPO algorithm (Schulman et al., 2017, "Proximal Policy Optimization Algorithms"), including generalized advantage estimation (Schulman et al., 2016).
- **Training ran on Duke's compute cluster** (Slurm) and on the team's laptops.
- **The backup PCB** was milled by Chris Bingham.

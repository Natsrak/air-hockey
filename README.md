# AHA: Air Hockey, Autonomously

An autonomous air-hockey robot that plays against a person on a real 54-inch table. A camera tracks the puck, a reinforcement-learning policy trained in a MuJoCo simulation decides where the mallet should go, and a CoreXY gantry moves the mallet there.

## What it Does

A global-shutter camera above the table feeds a Jetson Nano, which finds the red puck in each 120 fps frame, maps it to table coordinates and estimates its velocity. Every decision, a small actor network (a tanh MLP trained with our own PPO implementation) reads 8 values (puck and mallet position and velocity) and outputs an XY target for the mallet. A Raspberry Pi Pico W plans a smooth, limit-checked trajectory to that target and drives two stepper motors through a CoreXY belt system. The policies were trained entirely in simulation: a calibrated MuJoCo model of the table, the gantry's speed and acceleration limits, and the Pico's planner. Training progressed from contacting a moving puck, to returning it, to scoring against scripted and self-play opponents, using curricula, Optuna sweeps on the Duke compute cluster, and transfer from earlier policies. Trained actors are exported to NumPy so the Jetson can run them in under a millisecond without a deep-learning framework. A touchscreen picks the model and shows the score. The robot recovers by itself from a lost puck, a stalled puck, a limit-switch trip and a dropped camera.

![The simulated table, in the shared viewer style (robot mallet teal, opponent coral)](docs/images/sim_table.png)

## Quick Start

Every command below runs from the repository root and calls the virtual environment's Python directly, so nothing needs to be activated. `PYTHONPATH=src` lets Python find the project's packages in `src/`. Install details, GPU notes and troubleshooting are in [SETUP.md](SETUP.md).

**macOS** (Terminal):

```sh
# Install once
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# Watch two trained self-play policies play each other (drag the puck with the mouse; N = new rally)
PYTHONPATH=src .venv/bin/python -m decision_making.visualization.view_policy models/campaign_4/rank01_task533_full_rail_speed_cap6_seed523000_ft524000.pt --self_play

# Grab and throw the puck at a trained policy with the mouse
PYTHONPATH=src .venv/bin/python -m decision_making.visualization.view_policy models/campaign_4/rank01_task533_full_rail_speed_cap6_seed523000_ft524000.pt --interactive

# Train a small PPO interception policy from scratch (the run folder is printed at the start), then evaluate it
PYTHONPATH=src .venv/bin/python -m decision_making.rl.train_ppo --config src/decision_making/rl/configs/interception_1d_banks.json --device cpu
PYTHONPATH=src .venv/bin/python -m decision_making.rl.evaluate src/decision_making/runs/<run-folder>/checkpoints/best.pt --episodes 100

# Run the test suite
PYTHONPATH=src .venv/bin/python -m pytest src/decision_making/tests -q
```

**Windows** (PowerShell):

```powershell
# Install once
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# Watch two trained self-play policies play each other (drag the puck with the mouse; N = new rally)
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m decision_making.visualization.view_policy models/campaign_4/rank01_task533_full_rail_speed_cap6_seed523000_ft524000.pt --self_play

# Grab and throw the puck at a trained policy with the mouse
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m decision_making.visualization.view_policy models/campaign_4/rank01_task533_full_rail_speed_cap6_seed523000_ft524000.pt --interactive

# Train a small PPO interception policy from scratch (the run folder is printed at the start), then evaluate it
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m decision_making.rl.train_ppo --config src/decision_making/rl/configs/interception_1d_banks.json --device cpu
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m decision_making.rl.evaluate src/decision_making/runs/<run-folder>/checkpoints/best.pt --episodes 100

# Run the test suite
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m pytest src/decision_making/tests -q
```

Campaign 0's training curves are in [notebooks/campaign0_training_curves.ipynb](notebooks/campaign0_training_curves.ipynb), saved with its plots. Running on the physical robot (Jetson runtime, Pico firmware, touchscreen) is covered in [src/refactor/README.md](src/refactor/README.md).

## Video Links

- **Project demo (4:24):** https://www.youtube.com/watch?v=Dk5R0mwvGyE
- **Technical walkthrough (15:12):** https://www.youtube.com/watch?v=Yuqxo8Va94A
- Hardware trajectory overlays (policy target vs. the gantry's planned path): [videos/hardware_runs/](videos/hardware_runs/)

## Evaluation

The project was evaluated at three levels: the learned policy in simulation, the deployed system's timing and accuracy on the hardware, and play on the real table. Simulation results are on held-out feeds unless noted; full experiment records are in [src/decision_making/EXPERIMENT_HISTORY.md](src/decision_making/EXPERIMENT_HISTORY.md).

### Training campaigns (Campaign 0 → Campaign 5)

Each campaign started from the previous campaign's best model; every best model is in [models/campaign_N/](models/README.md). All results are simulation results.

| Campaign | What it trained | Best model | Recorded result |
|---|---|---|---|
| **0** | Action interface: XY target vs. XY target + arrival velocity, interception stage, 144 runs each (48 configurations × seeds 201–203) | `xy_i05_seed202` | Final evaluation success of the best run 98% (XY) vs. 96% (XY + velocity); median run 39% vs. 29% ([notebook](notebooks/campaign0_training_curves.ipynb)). The top recipe (i25), averaged over the three tuning seeds on a separate 300-episode suite: 94.9% contact with XY vs. 91.8% with XY + velocity, and 1.6% vs. 5.0% of commands rejected. XY was kept for every later campaign. |
| **1** | First-contact placement | `xy_first_contact_placement_seed103` | Supplied the hardware and transfer baselines ([history](src/decision_making/EXPERIMENT_HISTORY.md)) |
| **2** | First-contact quality on slower feeds | `xy_campaign2_ppo00_original_reward_seed402` | 98.5% and 98.0% contact (seeds 401 and 402) on the 600-feed suite. Seed 402: 588/600 contacts, 60/600 returns at or above 1.5 m/s ([record](data/training/campaign5/README.md#project-history-and-why-we-are-here)) |
| **3** | Two-mallet full-rally self-play against frozen opponents (192-task screen); 3.2 added corner recovery | `xy_selfplay185_task185_step000262144` (from 3.2) | Shortlisted tasks 047, 134 and 185; the first round did not show reliable improvement over frozen seed 402, so task 185 seeded 3.2 |
| **4** | Self-play with hit-speed and aim bonuses against frozen Campaign 3.2 task 133 | `xy_campaign4_selfplay_task533_step000196608` | Screening, 80 rallies vs. frozen 133: 25 scored, 3 conceded (net +22), 13/80 hard returns; the frozen 133 baseline was 9–9 with 5/80 ([record](data/training/campaign5/README.md#provisional-campaign-4-screening-models-saved-on-the-mac)) |
| **4 (fine-tuned)** | Karstan's forward-speed reward-cap sweep and full-rail bank-defense fine-tune of the Campaign 4 best | `rank01_task533_full_rail_speed_cap6_seed523000_ft524000` (selected for play on the table) | 768 held-out rallies against an aggressive human-like scripted mallet: 41 scored, 240 conceded (−199), best of 12 fine-tunes; tied its parent's differential with 4 fewer goals conceded, and conceded 14/144 corner doubles vs. the parent's 18/144. It did not meet every promotion gate ([record](data/training/campaign4/README.md#fine-tune-of-the-campaign-4-best-model)) |
| **5** | Alternating self-play and bank-shot drill cycles, from the Campaign 4 best | `xy_campaign5_banks_task386_cycle01_step000016384` | Training still in progress at submission. Cycle 1 vs. frozen task 533: +13 goal differential over 80 rallies at 65,536 learner steps, repeated on fresh seeds; +11 over 80 rallies after the 16,384-step bank-shot fine-tune, which promoted it (this model). Cycle 2 peaked at +2 and ended at −8 at its 1,048,576-step cap, so it stopped at the self-play gate ([method](data/training/campaign5/README.md)) |

### Other experiments (simulation)

| Experiment | Result |
|---|---|
| Transfer vs. training from scratch (return task, 1M steps, one seed each) | 84% best success when started from an interception policy, vs. 23% from scratch |
| Transfer vs. scratch, 8-input environment (12 paired comparisons, 600 held-out feeds) | +42.1 percentage points feasible-return rate, +1.32 reward per episode |
| Refire drill vs. standard drill (14 parents × 2 arms × 3 seeds, corrected physics) | +46.15 net goals per 100 episodes on the refire drill; −0.52 on the standard drill |
| First-contact training on slow feeds (Campaign 2, 600-feed suite) | 98.5% and 98.0% contact (seeds 401 and 402) |
| Fine-tuning self-play actors against a scripted opponent | Fast-bank concessions down 18.08 and 12.75 percentage points |
| Planner rejection as a tracked metric | In one match lineage rejection rose from about 63% to 99.8% while contact still looked good, which is why every later comparison reports rejection alongside contact and goals |

### Deployed system (hardware, Dec 7, 2026)

| Spec | Requirement | Result |
|---|---|---|
| K1 puck position accuracy | every position ≤ 20 mm | Pass: 10 positions, mean 3.54 mm, max 7.63 mm |
| K2 camera latency | p99 ≤ 20 ms | Pass: p99 17.92 ms (puck still), 18.22 ms (puck moving) |
| K3a frame receipt → MOVE sent | ≤ 50 ms | Pass: 1,411 MOVEs, median 27.38 ms, p99 43.98 ms, max 48.39 ms |
| K3b Pico planning decision | ≤ 3 ms | Pass: worst 1,563 µs |
| K4 stop accuracy (Dec 3) | every stop ≤ 20 mm | Pass: 14 stops, max 5.61 mm |
| K5 step timing vs. firmware replay | ≤ 2 ms | Pass: 0–8 µs over 84 moves |
| K6 mallet follows the planned path | every frame ≤ 20 mm | Pass: worst frame 10.3 mm |

- K2, K3a, K5 and K6 were restated by Patrick on Dec 7; the original rules, their verdicts and the reasons are in [src/benchmarking/README.md](src/benchmarking/README.md). K3a was restated from one 120 fps frame (8.33 ms) to 50 ms from frame receipt to MOVE written.
- **Policy inference on the Jetson:** median 0.17 ms (NumPy, no deep-learning framework). The exported NumPy actor matched PyTorch on a 100/100 replay.
- **Jetson power:** 1.5 W idle, 4.2 W during play (module input only).
- **Real table:** a still puck placed at 10 spots on the robot's half was hit 10 of 10 times (observed on Dec 7, not logged).
- Raw data and plots for every run are in [data/benchmark_results/](data/benchmark_results/), e.g. the [K6 path-error plot](data/benchmark_results/2026-12-07/k6/run-01_1144/k6-report/k6_path_error.png).

**Limits.** Simulation scores and table performance are separate questions: no logged games against people exist yet. Several simulation comparisons use one seed. The motion limits (1.5 m/s per motor, 11 m/s² in X, 7 m/s² in Y) are tested values, not measured stall limits.

## Individual Contributions

| Person | Contributions |
|---|---|
| **Karstan Bock** | MuJoCo simulator and table model; RL environments, rewards and curricula; custom PPO actor-critic training; Duke cluster pipeline with Optuna sweeps; NumPy export and Jetson inference; deterministic controller; scoreboard firmware; stall rules and camera-loss recovery; the switch to uncompressed YUYV video; homing and limit-switch recovery (with Jack); fine-tuned the deployed policy (`rank01_task533_…_ft524000`) from Campaign 4's best model. |
| **Jonah Wolf** | Interactive and self-play simulators; created training Campaigns 1–5, including Campaign 4's self-play model (task 533) that the deployed policy was fine-tuned from. |
| **Patrick Zheng** | Gantry mechanics, CAD, electronics and PCB; original Pico firmware (dual-core step generation, JSON protocol, trajectory planner); motion tests and EMI diagnosis; co-designed the 8-input environment; touchscreen home screen; scoreboard state handling; lost-puck recovery loop; this repository's final organization. |
| **Jack Kugler** | Vision pipeline and Jetson runtime; homing and limit-switch recovery (with Karstan); goal-mouth sweep; touchscreen re-home. |
| **Chris Bingham** | Milled the backup PCB. |

## Repository layout

| Folder | Contents |
|---|---|
| [src/decision_making/](src/decision_making/) | Simulation, RL environments, PPO training, evaluation, cluster campaigns, viewers |
| [src/refactor/](src/refactor/) | Robot runtime on the Jetson (vision, policy, homing) and the Pico firmware |
| [src/touchscreen/](src/touchscreen/) | Touchscreen app: model picker, score, benchmarks |
| [src/benchmarking/](src/benchmarking/) | Hardware benchmarks K1–K6 |
| [src/tools/](src/tools/) | Campaign automation and the training dashboard |
| [models/](models/) | Trained policies (`.pt` checkpoints and `.npz` exports): the best of each campaign in `campaign_0/`–`campaign_5/`, the rest in `other_runs/` |
| [data/](data/) | Benchmark results, training campaign records, wall-bounce measurements |
| [notebooks/](notebooks/) | Campaign 0 training-curve notebook |
| [videos/](videos/) | Demo, walkthrough and hardware recordings |
| [docs/](docs/) | Hardware, firmware and protocol references; [what was removed in the cleanup](docs/ARCHIVE.md) |

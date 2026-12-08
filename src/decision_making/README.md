# decision_making: simulation and reinforcement learning

The MuJoCo table, the RL environments, PPO training and evaluation, cluster campaigns, policy export for the Jetson, and the viewers. Run everything from `src/` with the virtual environment active ([SETUP.md](../../SETUP.md)).

| Folder | What's in it | Guide |
|---|---|---|
| `physics/` | The table model (`air_hockey.xml`, generated from `table_geometry.json`), the gantry motion model and the Pico planner model | [physics/README.md](physics/README.md) |
| `rl/` | Gymnasium environments (interception, return, match, self-play, the 8-input environment), rewards and curricula, the PPO actor-critic (`networks.py`, `ppo_agent.py`, `rollout_buffer.py`), `train_ppo.py`, `evaluate.py` and the campaign trainers | [rl/README.md](rl/README.md) |
| `cluster/` | Slurm jobs, Optuna sweeps and staged campaigns on the Duke cluster | [cluster/README.md](cluster/README.md), [cluster/PIPELINE.md](cluster/PIPELINE.md) |
| `hardware/` | Export to NumPy `.npz` for the Jetson, and checks of a policy's workspace against the firmware limits | [hardware/README.md](hardware/README.md) |
| `visualization/` | Viewers: seeded playback, interactive puck, self-play, scripted opponents. All of them share one look (`theme.py`). | [visualization/README.md](visualization/README.md) |
| `tests/` | pytest suite | `python -m pytest decision_making/tests -q` |

Where to start:

- [workflow.md](workflow.md): the loop used for every experiment (plan → train on the cluster → rank and export → watch → next change).
- [EXPERIMENT_HISTORY.md](EXPERIMENT_HISTORY.md): what was tried, in order, and what it showed.
- [EXPERIMENT_INVENTORY.md](EXPERIMENT_INVENTORY.md): the records behind it.

Training writes each run to `decision_making/runs/<timestamp>_<environment>_seed<seed>_.../`: `metrics.csv`, `checkpoints/best.pt` and `latest.pt`, and the frozen config. That folder is not in git. Selected models are copied to the top-level [models/](../../models/) folder.

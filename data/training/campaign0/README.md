# Campaign 0: XY vs. XY + velocity action interfaces

Campaign 0 is the cluster campaign `xy_vs_xy_velocity_resweep_01`, launched November 18, 2026. It trained the interception and return stages with two action interfaces, each with its own hyperparameter search:

- **XY:** the policy outputs a target mallet position.
- **XY + velocity:** the policy also outputs an arrival velocity.

The XY interface performed better, so every later campaign outputs XY only. Its best actor, `xy_i05_seed202`, is in [models/campaign_0/](../../../models/campaign_0/) and is the starting point of Campaigns 1–5. The setup (configurations, seeds, limits, job IDs) is in [ACTION_SPACE_COMPARISONS.md](../../../src/decision_making/cluster/ACTION_SPACE_COMPARISONS.md#stage-wise-re-sweep-xy_vs_xy_velocity_resweep_01).

## Training curves

[notebooks/campaign0_training_curves.ipynb](../../../notebooks/campaign0_training_curves.ipynb) plots them from `runs/` in this folder; the notebook is saved with its plots, so GitHub shows them without running anything.

`runs/` holds each run's `metrics.csv`, `config.json` and `metadata.json` (about 50 MB, no checkpoints) for the interception stage: 144 XY runs and 144 XY + velocity runs (48 configurations × seeds 201–203 each). Karstan copied them from the cluster on Dec 8, 2026. The return-stage runs are not included.

To copy them again, run this from the repository root:

macOS / Linux:

```bash
rsync -am --include='*/' --include='metrics.csv' --include='config.json' --include='metadata.json' --exclude='*'   kdb98@login.cs.duke.edu:/usr/project/xtmp/kdb98/ECE459/action_space_comparisons/xy_vs_xy_velocity_resweep_01/decision_making/runs/xy_vs_xy_velocity_resweep_01/   data/training/campaign0/runs/
```

Windows (PowerShell, through WSL's `rsync`):

```powershell
wsl rsync -am --include='*/' --include='metrics.csv' --include='config.json' --include='metadata.json' --exclude='*' kdb98@login.cs.duke.edu:/usr/project/xtmp/kdb98/ECE459/action_space_comparisons/xy_vs_xy_velocity_resweep_01/decision_making/runs/xy_vs_xy_velocity_resweep_01/ data/training/campaign0/runs/
```

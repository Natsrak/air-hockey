# Notebooks

| Notebook | What it shows |
|---|---|
| [campaign0_training_curves.ipynb](campaign0_training_curves.ipynb) | Campaign 0's training curves (success rate and command rejection rate over training), XY vs. XY + velocity actions. This comparison chose the XY-only action space used by every later campaign. It reads the run data in [data/training/campaign0/runs/](../data/training/campaign0/README.md) and is saved with its plots. |

To rerun it, from the repository root:

macOS:

```sh
.venv/bin/python -m pip install notebook
.venv/bin/python -m jupyter notebook notebooks/campaign0_training_curves.ipynb
```

Windows (PowerShell):

```powershell
.venv\Scripts\python.exe -m pip install notebook
.venv\Scripts\python.exe -m jupyter notebook notebooks/campaign0_training_curves.ipynb
```

Other analysis was done with scripts so it could also run on the Duke cluster and the Jetson:

- Training curves for any run: every run writes `metrics.csv`, and the [campaign dashboard](../src/tools/campaign_dashboard/README.md) plots them across a campaign.
- Policy evaluation: `python -m decision_making.rl.evaluate` and the campaign reports in [data/training/](../data/training/).
- Hardware analysis: the `analyze_*.py` scripts in [src/benchmarking/](../src/benchmarking/) write the plots in [data/benchmark_results/](../data/benchmark_results/).

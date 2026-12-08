# Notebooks

| Notebook | What it shows |
|---|---|
| [campaign0_training_curves.ipynb](campaign0_training_curves.ipynb) | Campaign 0's training curves (success rate and command rejection rate over training), XY vs. XY + velocity actions. This comparison chose the XY-only action space used by every later campaign. It needs the run data copied from the cluster first: see [data/training/campaign0/README.md](../data/training/campaign0/README.md). |

Open it with Jupyter, from the repository root with the virtual environment from [SETUP.md](../SETUP.md) active (same on macOS and Windows):

```sh
pip install notebook
jupyter notebook notebooks/campaign0_training_curves.ipynb
```

Other analysis was done with scripts so it could also run on the Duke cluster and the Jetson:

- Training curves for any run: every run writes `metrics.csv`, and the [campaign dashboard](../src/tools/campaign_dashboard/README.md) plots them across a campaign.
- Policy evaluation: `python -m decision_making.rl.evaluate` and the campaign reports in [data/training/](../data/training/).
- Hardware analysis: the `analyze_*.py` scripts in [src/benchmarking/](../src/benchmarking/) write the plots in [data/benchmark_results/](../data/benchmark_results/).

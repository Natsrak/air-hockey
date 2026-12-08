# Notebooks

This project has no Jupyter notebooks. Exploration and analysis were done with scripts so they could also run on the Duke cluster and the Jetson:

- Training curves: every run writes `metrics.csv`, and the [campaign dashboard](../src/tools/campaign_dashboard/README.md) plots them across a campaign.
- Policy evaluation: `python -m decision_making.rl.evaluate` and the campaign reports in [data/training/](../data/training/).
- Hardware analysis: the `analyze_*.py` scripts in [src/benchmarking/](../src/benchmarking/) write the plots in [data/benchmark_results/](../data/benchmark_results/).

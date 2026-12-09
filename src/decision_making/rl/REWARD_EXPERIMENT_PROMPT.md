# Reusable prompt for ECE459 reward experiments

Copy this prompt and fill in **Requested changes**. Use the optional fields when an experiment needs different settings.

---

Implement a new reward experiment in the ECE459 air-hockey repository. Start from the closest existing environment and reuse the project’s PPO trainer, staged Slurm campaign runner, campaign controller, and dashboard.

## Experiment brief

**Requested changes**

- Environment, reset, or termination changes: `[list changes]`
- Reward changes: `[list each trigger, amount, and whether it applies once, per event, or over simulated time]`

**Optional overrides**

- Base environment or reference campaign: `[name or path]`
- Training mode: `[scratch, weight transfer from named checkpoints, or both]`
- Sweep, training budget, concurrency, or metrics: `[overrides]`
- Deployment: `[local only, cluster smoke test, or production launch]`
- Cluster account or notification email: `[overrides]`

## Implementation defaults

- Inspect the current code and identify the base config before editing. Inherit its observation and action interfaces, physics, motion limits, workspace, defensive line, reset distribution, and control period unless the brief changes them.
- Put the experiment in a named profile or config and preserve historical checkpoint behavior. Define event priority when rewards or endings can coincide. Specify which endings terminate and which truncate. For a running penalty, use actual elapsed simulated time, including partial terminal steps.
- Default to a matched scratch comparison between the base and proposed reward. Use the same PPO settings, training seeds, transition budget, and evaluation scenarios for both. Inherit the closest campaign’s budget. If it has no applicable budget, use three seeds and one million transitions per seed per condition. Run a hyperparameter sweep only when requested. For transfer, record the source checkpoint and hash, initialize from compatible actor weights, and use a fresh critic, optimizer, and training counters.
- Evaluate both conditions on the same held-out seeds and report shared task outcomes such as scoring, concessions, contact, timeouts, and command rejection. Log individual reward components. If two conditions use different reward formulas, rank them using a shared task metric and label each condition’s training return with its formula.

## Cluster and handoff

- Use Duke’s `compsci` partition with **8 CPUs per Slurm job** (`--cpus-per-task=8`). Default to `slurm.concurrency=0` and omit the `%N` suffix on Slurm arrays so the cluster controls concurrency. Keep the existing worker and thread settings unless the workload calls for parallel workers, and record the chosen settings.
- Use a fresh checkout, campaign root, and controller registration. Reuse the existing `campaign` CLI and Slurm launcher. Freeze the source, configs, seed schedules, and task manifest. Register the campaign once through the existing controller so it appears in the dashboard and sends completion or actionable-failure emails to the configured address. Verify that the installed controller agrees with the campaign’s source fingerprint.
- Test reward amounts, event priority, reset behavior, and unchanged interfaces locally. If cluster execution is requested, run a small compute-node smoke test before production. Default to local implementation and campaign preparation. Launch production when the brief explicitly requests it.
- Report the base config, experiment changes, tests, run budget, and any assumptions. For a cluster run, include the campaign name, dashboard visibility, Slurm job IDs, and current state. Keep failed indices and logs visible. Retry only the failed indices with their original frozen configs and seeds.

# Learned arrival-time experiment

Set `NETID` using the [Duke teammate quickstart](README.md#duke-teammate-quickstart) before running the cluster commands.

Version 6 outputs normalized `[x,y,vx,vy,t]`. Position and arrival velocity use
version 5 scaling. Time maps linearly to 0.02–1.0 seconds after command receipt.
It is arrival at the requested position and velocity, followed by braking and
holding. Each accepted decision replaces the trajectory, even when the requested
values repeat. An infeasible duration is rejected without changing the previous
trajectory; no automatic-duration fallback or reward penalty is applied.

Simulation evaluates the requested duration directly. The Pico subtracts its
handoff delay from the receipt-relative duration. Transport latency, handoff,
step quantization, and missed steps remain simulation limitations. Internal
parking/centering commands still use automatic timing. No firmware changes are
required. The existing live match runner still needs external goal events for
score-aware observations.

## Generate matched packages

Run from `src/` (same on macOS and Windows), using fresh output directories:

```sh
python -m decision_making.cluster.timed_curriculum --output-dir decision_making/runs/xy_velocity_time_v1_config
python -m decision_making.cluster.timed_curriculum --baseline --output-dir decision_making/runs/xy_velocity_time_baseline_config
```

Both packages use the v2 stationary-puck curriculum, fixed `[64,64]` actor and
critic, identical search settings and budgets, and final-test seeds 50000–50599.
Keep these seeds untouched during tuning. The generator accepts
`--arrival-time-range-s MIN MAX`; defaults are 0.02 and 1.0, with positive,
ordered bounds no greater than five seconds. Timing bounds are part of the
transfer contract. Four-output checkpoints cannot initialize five-output runs.
Reuse an old baseline only if resolved settings match, including evaluation.

For a deeper policy, pass `--depth 4 --width 128` to either generation command.
Depth accepts 2, 3, or 4; width accepts 64 or 128. The requested architecture is
fixed in interception, return, and match training, including their search spaces
and smoke configurations. Defaults remain two layers of 64 units. For example:

```sh
python -m decision_making.cluster.timed_curriculum --depth 4 --width 128 --output-dir decision_making/runs/xy_velocity_time_d4_w128_config
```

This outputs five actions `[x,y,vx,vy,t]`; deep four-action checkpoints cannot
initialize it. Use a fresh independent campaign and preserve the existing quality
gates. A matched four-action comparison requires the same depth, width, and
evaluation settings with `--baseline`.

## Upload, prepare, and start automation

From `src/` on your laptop (Windows: run from Git Bash or WSL), use a new
revision directory:

```sh
bash decision_making/cluster/setup_hardware.sh -- xy_velocity_time_v1 \
  decision_making/runs/xy_velocity_time_v1_config --reuse-resources
```

Setup prepares the pilot but submits no jobs. **Do not manually run its printed
sbatch command.** Instead, log in. macOS:

```sh
ssh "$NETID@login.cs.duke.edu"
```

Windows (PowerShell):

```powershell
ssh "$env:NETID@login.cs.duke.edu"
```

Then on the cluster (Linux):

```sh
cd "/usr/project/xtmp/$NETID/ECE459/xy_velocity_time_v1"
bash decision_making/cluster/start_timed_automation.sh
```

The helper registers the prepared campaign with the existing external
`/usr/project/xtmp/$NETID/campaign_automation/controller.py`, using the checkout
name as the unique instance name and `$NETID@duke.edu` as the recipient. Override
`CAMPAIGN_AUTOMATION_DIR` and `CAMPAIGN_EMAIL` if necessary. It uses the controller
from `tools/campaign_automation`, already installed outside frozen checkouts;
it does not create a Codex scheduled task.

The controller advances through all 13 enabled stages and emails on completion
or actionable failure, with Slurm failure mail for controller crashes. It checks
qualification and fingerprints, stops on failed tasks, and does not retry them
silently. Do not manually submit stages while automation is active. Monitor on the
cluster (Linux) with:

```sh
cd "/usr/project/xtmp/$NETID/campaign_automation"
python3 controller.py status --name xy_velocity_time_v1
```

For a new matched baseline, repeat setup and automation with revision
`xy_velocity_time_baseline` and its matching package. Review current v1/v2 results
before committing to full training. Do not update active checkouts.

## Verification and comparison

From `src/` (same on macOS and Windows):

```sh
python -m pytest decision_making/tests/test_timed_actions.py -q
python -m unittest discover -s tools/campaign_automation -p 'test_*.py' -v
```

The timed tests cover motion rejection/preemption, compiled Pico planner parity,
all three training stages, both transfers, incompatible transfer rejection,
checkpoint reload, evaluation, and NumPy export. Smoke configs retain a 20,480
transition budget to exercise curriculum phases; these are execution checks,
not evidence of better learning.

Evaluation reports and training CSVs include requested/accepted duration counts
and min/median/95th percentile/max, alongside task scores and rejection rate.
Compare stationary/drifting possession diagnostics and held-out match results.
Live decision logs include inference milliseconds and requested duration;
acknowledgements report accepted duration. Export reports also measure NumPy
inference latency on the export machine; benchmark on the Nano before drawing
hardware latency conclusions. Existing campaign reports retain timing and compute
costs. Full cluster training, inbox delivery, and physical execution require
running the deployment commands above; local tests do not establish those outcomes.

# Hardware-focused PPO curriculum

Keep the existing campaign running in its original, immutable checkout. Put this
code in a **separate checkout** on the cluster: changing source in the old checkout
invalidates its frozen fingerprints, even if the running process already imported it.
No hardware code changes are included here.

## Configure the operating area

The preset generator requires explicit measured/deployed mallet-center bounds and
an inward margin. It has no guessed hardware defaults. All four bounds are in the
same table frame as the camera. Confirm them before using this on hardware.

From `src/` (same on macOS and Windows), replace the uppercase placeholders with
numbers:

```sh
python -m decision_making.cluster.hardware_curriculum --bounds-mm XMIN XMAX YMIN YMAX --margin-mm MARGIN --preset compact --output-dir decision_making/runs/hardware_config
```

The output directory must be new. This writes a campaign with embedded frozen-ready
configs, standalone interception/return configs, and 10,000-step smoke configs.
Effective bounds subtract the margin at both ends, must fit the simulated workspace,
and must contain the defensive parking Y. Both stages use exactly the same bounds.
The template uses the existing nominal 1.5 m/s and 7 m/s² motor limits; reconcile
these with measured sustainable hardware settings in **both** stage configs before
campaign preparation. Standalone files and embedded campaign configs are independent
copies: editing one does not update the other.

`--preset full` retains the original campaign's larger search/confirmation counts.
The compact preset uses two interception search trials, one configuration confirmed
with three seeds and one selected parent; two return trials per parent and one scratch
trial; then one transfer and one scratch finalist, each confirmed with three seeds.
All search and confirmation budgets are one million steps per run. Pilot and local
smoke runs remain 10,000 steps for validation rather than convergence.
Existing quality thresholds remain in force; a failed qualification is not silently relaxed.

## What is trained

Return episodes last ten seconds and use ordinary/fast/possession/recovery weights
40/30/20/10. Interception pretraining uses the ordinary/fast subset normalized to 4/7
and 3/7. Ordinary launches are 0.6–1.4 m/s. Fast launches cover (1.4, 6] m/s in three
equal-width, equally sampled bands. The continuous sampler approaches 6 m/s; it does
not put a point mass at exactly 6. Incoming direct/left-bank/right-bank intents retain
40/30/30 weights. Launch Y remains 0.75–1.15 m.

Incoming proposals use mirrored-wall aiming but **do not reject** shots for missing
the mallet workspace or failing to arrive in time. Bank labels describe launch
intent, not verified collision counts; real corner geometry can change the path.
Consequently scores are not directly comparable to legacy reachability-filtered
interception scores. Incoming speed is measured when the puck first enters the upper
Y operating boundary while moving toward defense; missing arrivals remain null.
For an exact upper-limit drill, reset with
`options={"scenario": "fast", "fast_band": 2, "launch_speed": 6.0}`.

Possession samples stationary/drifting pucks equally in expectation; drift is
0.02–0.35 m/s with random direction. Puck and mallet are placed independently with
non-overlap, allowing side and forward approaches. Recovery starts follow a short
physical strike and separation inside the operating area. Motion/planner state is
preserved, while episode time, sensor history, reward flags, and contact counters
restart. A fresh contact is required for center-clearance credit. Preparatory goal
events are not part of the episode.

Rewards remain +0.25 for the first contacted center clearance, +1 for scoring and
−1 for conceding. Contact itself is not rewarded. There is no automatic reset after
contact. This update does not add sensor noise, latency randomization, or calibrated
physics; those remain subsequent measurement-driven changes.

## Local verification and smoke training

The optional static preview requires matplotlib (`python -m pip install matplotlib`).
From `src/` (same on macOS and Windows):

```sh
python -m pytest decision_making/tests/test_hardware_curriculum.py -q
python -m decision_making.rl.preview_scenarios --config decision_making/runs/hardware_config/return.json --output decision_making/runs/hardware_config/scenarios.png
python -m decision_making.rl.train_ppo --config decision_making/runs/hardware_config/interception_smoke.json --device cpu --output-root decision_making/runs/hardware_smoke
python -m decision_making.rl.train_ppo --config decision_making/runs/hardware_config/return_smoke.json --device cpu --output-root decision_making/runs/hardware_smoke
```

Inspect resets, rewards, command rejection, and learning curves. Smoke runs establish
correct execution and timing, not policy quality. For trained-policy playback:

macOS (the MuJoCo viewer needs `mjpython`):

```sh
mjpython -m decision_making.visualization.view_policy /absolute/path/to/latest.pt --speed .5
```

Windows (PowerShell):

```powershell
python -m decision_making.visualization.view_policy C:/absolute/path/to/latest.pt --speed .5
```

The static preview above does not require a display.

## Cluster workflow

### Reusable setup from your Mac

From `src/` in the local checkout (Windows: run from Git Bash or WSL), run:

```sh
bash decision_making/cluster/setup_hardware.sh NETID hardware_v1
```

Replace `NETID` with your Duke NetID. This creates
`/usr/project/xtmp/NETID/ECE459/hardware_v1` on
`NETID@login.cs.duke.edu`, uploads the current local code and existing
`decision_making/runs/hardware_config/`, creates a dedicated `.venv`, installs
cluster requirements, and prepares the pilot. It sets array concurrency to nine
in the uploaded campaign configuration; other settings and local files remain
unchanged. It prints the submission and follow-up commands but submits no jobs.
Use your intended generated hardware configuration before running setup.

SSH authentication, remote rsync, and Python 3.10+ with venv support must already
be available. If Python requires a cluster module, configure it for noninteractive
SSH sessions. Package installation requires access to the package index.

For another revision, change only the directory-name argument:

```sh
bash decision_making/cluster/setup_hardware.sh NETID hardware_v2
```

NetIDs must start with a letter and contain only letters, digits, underscores,
or hyphens. Directory names accept letters, digits, underscores, and hyphens. Existing
destinations are refused, protecting running campaigns. Failed setups are retained
for inspection; use a fresh name when retrying. Never upload later edits into a
checkout used by an ongoing campaign, including its evaluation stages.

### Manual setup and stage progression

Copy the new checkout and generated configuration to the cluster. From that checkout
(Linux):

```sh
.venv/bin/python -m decision_making.cluster.campaign prepare \
  --config decision_making/runs/hardware_config/campaign.json \
  --root decision_making/runs/hardware_campaign --stage pilot
```

Run the exact `sbatch` command printed by preparation. Preparation does not submit.
Then:

```sh
.venv/bin/python -m decision_making.cluster.campaign status --root decision_making/runs/hardware_campaign
.venv/bin/python -m decision_making.cluster.campaign collect --root decision_making/runs/hardware_campaign --stage pilot
```

Repeat prepare → printed submission → status → collect for `interception-search`,
`interception-confirm`, `parents`, `return-search`, `return-confirm`, `pool`, `test`.
Pass the same config and root at every prepare. See CAMPAIGNS.md for retries and
individual local `run-task` execution.

Use pilot timing plus evaluation time to estimate the whole campaign. Start with CPU
workers: small networks do not guarantee a GPU advantage. Adjust SLURM concurrency
to available independent workers and allocation limits **before freezing** the campaign.
Do not run duplicate copies of a task. Use a new root for config/source changes.

## Selection and deployment handoff

Development/validation/test seeds remain disjoint. Scenario counts and fast-band
counts use deterministic largest-remainder allocation, independent of candidate.
Pool reports include `by_scenario`, `by_fast_band`, `by_shot`, contact counts,
clearance time, arrival/launch speeds, and command rejection rates. Null clearance
times mean no successful clearance; interpret means alongside success rates.
Bootstrap sampling preserves scenario/band/shot strata.

Inspect checkpoint `latest.pt` during training using a copied, completed checkpoint;
do not read a file while it is being written. Final campaign selection continues to
use mean return and concession thresholds. Review per-scenario regressions on
validation **before** freezing your choice, then run the untouched final test.
Do not choose another model using final-test results.

Keep the old campaign's model as a hardware baseline. A changed action workspace
cannot be silently transferred or compared through the strict common-suite adapter.
For this new campaign, train new interception parents in the new bounds, then
transfer them to return. Compare old/new models on the same physical drills and
report the different simulated operating conditions explicitly.

Before deploying: the current hardware tracker rejects apparent speed above 5 m/s,
and the interception exporter/runtime does not support twelve-input return policies.
Address those in a separate hardware update. This curriculum alone does not establish
6 m/s hardware feasibility or eliminate physical motion/vision mismatches.

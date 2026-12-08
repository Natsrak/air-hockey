# Action interface comparisons

`xy_vs_xy_velocity_01` compares native `[x,y]` with `[x,y,vx,vy]`, using the
existing canonical fixed-comparison pipeline. This category is separate from
historical experiments; do not move or edit their folders.

- Remote checkout: `/usr/project/xtmp/kdb98/ECE459/action_space_comparisons/xy_vs_xy_velocity_01`
- Campaign root: `decision_making/runs/xy_vs_xy_velocity_01` inside that checkout.
- Registration name: `xy_vs_xy_velocity_01`.
- Controller home: `/usr/project/xtmp/kdb98/campaign_automation_corrected_20261117`.
- Conditions: `xy` (v3 interception → v4 return/match) and `xy_velocity` (v5 throughout).
- Seeds: 101, 102, 103; all six lineages continue through both stages and match probing.
- Budget: 1,000,000 transitions per stage, seed, and condition; 12,000,000 total.
- Rejection cost: 0.5 per rejected simulated second in training, zero in evaluation.
- Evaluation seed reservation: eight disjoint blocks starting at 80000000, in increments of 10000; the last block is reserved final test and is never consumed here.
- Upload / registration: approved and launched November 18, 2026, about 09:16 America/New_York; controller active.
- Job IDs: initial controller `13839947`; interception training array `13839951` (tasks 0–5); dependent callback `13839952`.
- Initial verification: task `13839951_0` running; tasks 1–5 waiting for resources; callback waiting on the array as expected.
- Cluster runtime verification: all five smoke stages and all six lineages passed; archived under checkout `verification/`, outside campaign discovery.

Preparation (after approved upload and source verification) uses the existing CLI.
On the cluster (Linux):

```bash
cd /usr/project/xtmp/kdb98/ECE459/action_space_comparisons/xy_vs_xy_velocity_01
ln -s /usr/project/xtmp/kdb98/ECE459/xy_velocity_v2/.venv .venv
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m decision_making.cluster.feasible_comparison \
  --comparison-kind action-interface \
  --output decision_making/runs/xy_vs_xy_velocity_01 --seed-start 80000000
.venv/bin/python -m decision_making.cluster.campaign prepare \
  --root decision_making/runs/xy_vs_xy_velocity_01 --stage interception-confirm
```

`prepare` prints a submission command; it does not submit. Register this campaign
once with the existing controller; do not submit a parallel manual array. On the
cluster (Linux):

```bash
cd /usr/project/xtmp/kdb98/campaign_automation_corrected_20261117
python3 controller.py start --name xy_vs_xy_velocity_01 \
  --repo /usr/project/xtmp/kdb98/ECE459/action_space_comparisons/xy_vs_xy_velocity_01 \
  --root /usr/project/xtmp/kdb98/ECE459/action_space_comparisons/xy_vs_xy_velocity_01/decision_making/runs/xy_vs_xy_velocity_01 \
  --email kdb98@duke.edu
```

The existing controller requires a notification address. The approved registration uses
`kdb98@duke.edu`. Use existing
controller status to verify registration and initial progress. Never touch the frozen penalty
sweep or `learning_followup_20261117_01` / array `13822236` for this comparison.
Training diagnostics record task reward, rejection cost, movement, contacts, and
rejection reasons in `training_episodes.jsonl`; the CSV retains separate reward
and cost means and exploration diagnostics. Final inventories retain all native
return actors, including unqualified actors and v4 `.pt` files without NumPy export.

## Stage-wise re-sweep: xy_vs_xy_velocity_resweep_01

- Checkout: `/usr/project/xtmp/kdb98/ECE459/action_space_comparisons/xy_vs_xy_velocity_resweep_01`.
- Campaign root: `decision_making/runs/xy_vs_xy_velocity_resweep_01` inside that checkout.
- Registration: `xy_vs_xy_velocity_resweep_01`, through the same corrected controller home above.
- Canonical robot limits: speed 1.5 m/s; motor/X/Y acceleration **11/11/7 m/s²** throughout.
- Paired search: 48 interception configurations × 3 tuning seeds × 2 interfaces, then 48 return configurations per shortlisted parent branch, seed, and interface.
- Tuning seeds: 201/202/203; independent full-pipeline confirmation seeds: 401–405.
- Budget: up to **1,480,000,000 transitions**, excluding explicit retries.
- Outputs: independently tuned comparison and shared-configuration comparison, followed by frozen match probes for every final actor.
- Evaluation reservation: ten disjoint blocks starting at 90000000, in increments of 10000; final block reserved and unconsumed. Audit before rollout.
- Upload / registration: approved and launched November 18, 2026, at about 12:45 America/New_York; controller active.
- Job IDs: initial controller `13843157`; interception-search array `13843158` (tasks 0–287); dependent callback `13843159`.
- Initial progress: 7 tasks running, 281 waiting for resources; callback waiting on the array as expected.
- Cluster verification: all nine canonical smoke stages passed; exact paired table and tuned limits verified. Numeric audit and smoke artifacts are retained under checkout `verification/`.
- Historical fixed campaign: leave running unchanged; its lower acceleration limits make it historical context rather than a matched physical control.

Use the existing preparation helper with `--comparison-kind action-interface
--search --seed-start 90000000`; register once through the existing controller.
Preserve failed attempts and use explicit retry, never a parallel submission
chain. Keep completed runtime smoke artifacts outside automatic campaign discovery.

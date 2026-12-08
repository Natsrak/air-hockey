# Unattended velocity campaigns

This standard-library controller runs on Duke's cluster. It lives outside the
frozen training checkouts and never changes source, configuration, training
budgets, qualification thresholds, or task retry flags. Instances can manage any compatible staged campaign; v1 and v2 are existing examples. Existing arrays are adopted by checkout, campaign
root, and stage, rather than by their sometimes ambiguous job names.

The [deeper velocity-v2 campaign guide](../../decision_making/cluster/DEEP_VELOCITY.md)
documents four additional fixed-architecture campaigns. Each uses a distinct
checkout, root, and controller registration; existing instances remain independent.

## Use on the cluster

Follow the [Duke teammate quickstart](../../decision_making/cluster/README.md#duke-teammate-quickstart)
to set `NETID` and install the controller. These commands run on the cluster
(Linux) after `ssh`; on Windows, use WSL or Git Bash for `ssh`.

```bash
ssh "$NETID@login.cs.duke.edu"
cd "/usr/project/xtmp/$NETID/campaign_automation"
python3 controller.py status --name xy_velocity_v1
python3 controller.py status --name xy_velocity_v2
python3 controller.py pause --name xy_velocity_v1
python3 controller.py resume --name xy_velocity_v1
```

Pausing allows current training to finish but prevents the controller from
submitting further work. Resume collects finished work and continues. Each
campaign advances independently through the stages enabled in its frozen config,
including match testing. Your laptop and SSH connection can disconnect.

`start` registers a campaign on first use and is idempotent afterwards. On the cluster (Linux):

```bash
repo="/usr/project/xtmp/$NETID/ECE459/xy_velocity_v1"
python3 controller.py start --name xy_velocity_v1 \
  --repo "$repo" \
  --root "$repo/decision_making/runs/xy_velocity_v1_campaign" \
  --email "$NETID@duke.edu"
```

For v2, substitute `xy_velocity_v2` in each location. Do not register the same
root with another installation of the controller, or submit its stages manually
while automation is active. Pause first if you need to intervene.

For the five-output timed campaign, use the registration helper and setup steps in
[XY_VELOCITY_TIME.md](../../decision_making/cluster/XY_VELOCITY_TIME.md). The same
controller advances through interception, return, and match stages and sends
completion/failure notifications for the new instance.

### Matched refire campaigns

Install `refire_physics_controller.py` and `refire_physics_comparison.py` next
to the updated `controller.py`. Use the refire entry point for registration and
subsequent commands. Give it the resolved checkout and both matched campaign
roots on the cluster. Registration schedules the controller. On the cluster (Linux):

```bash
python3 refire_physics_controller.py start --name "$name" --repo "$repo" \
  --root "$corrected_root" --original-root "$original_root" --email "$NETID@duke.edu"
python3 refire_physics_controller.py status --name "$name"
```

Use `--home` to select a different controller installation. The registration
stores the original root for future callbacks. For a running refire campaign
registered with the earlier wrapper, keep its original installation through
completion.

## Execution and failures

Each short controller allocation prepares and submits a stage, then submits its
successor with `afterany` dependency on the entire array. It does not keep a CPU
allocated while training runs. Submission uses argument lists, with Slurm options
before the batch script, and removes inherited Slurm/SBATCH environment overrides.
Preparation and collection always use the original checkout's Python environment.

The controller checks both frozen source and configuration hashes. It skips
collected stages and validates qualification before advancing. After an array
finishes, all manifest tasks must be complete before collection. A failed,
interrupted, or missing task blocks that campaign; tasks are never retried
automatically. Fixing such a failure is a separate operator action. A healthy
campaign continues independently.

`state/NAME/state.json` contains mode, stage, submission IDs, callback IDs, and the
latest error. `events.jsonl` records durable transitions. Batch controller logs
are `state/NAME/controller-JOBID.out` and `.err`. Training logs remain in the
original checkout. `status` is read-only.

An intent is atomically saved and fsynced before every sbatch call. If its outcome
is uncertain, the controller stops instead of risking another submission. An
operator must inspect the journal token (`campaign-auto:TOKEN` in the job's Slurm
comment), `squeue`, and `sacct` before repairing that journal record. Confirmed
submissions must retain their job ID. Never delete an uncertain intent simply to
make resume proceed. Cancelled/crashed callbacks can be restarted with `start`;
already-submitted training is adopted, never blindly repeated.

Notifications go to the registered email address on campaign completion or an actionable
stop. Slurm FAIL mail covers controller crashes and failures to submit mail.
Mail acceptance by the cluster is logged; inbox receipt must be checked by the
recipient. `test-email --name NAME` submits a delivery-test message. Gmail is a
fallback if Duke delivery is shown to fail; pause and update the instance email
before resuming, noting already queued callbacks retain their Slurm mail address.

## Validation

Locally, from `src/` (same on macOS and Windows):

```sh
python -m unittest discover -s tools/campaign_automation -p 'test_*.py' -v
```

The tests mock Slurm and email, covering adoption, partial arrays, progression,
failure stops, fingerprint/configuration changes, uncertain submissions, callback
deduplication, pause, match continuation, and completion notification.

`smoke_setup.py NEW_DIRECTORY` creates an isolated fake campaign with two tiny
two-task arrays and two-second placeholder tasks, exercising actual scheduling,
collection, successor submission, and email without training a policy. Add
`--fail` to exercise the real failure stop. Its fixtures never point at production
campaigns. Production state and smoke artifacts exist only on the cluster.

## Scoring comparisons and dependency waits

See [SCORING_CAMPAIGNS.md](../../decision_making/cluster/SCORING_CAMPAIGNS.md)
for the four matched workflows and registration commands. New workflows declare
an explicit stage list and an upstream artifact dependency. They can all be
registered before their checkpoints exist. Missing unfinished prerequisites
schedule one five-minute delayed callback; producer failure or changed artifacts
cause an actionable stop. Already completed prerequisites are not invalidated by
later producer-stage failures.

New registrations record their start timestamp. Completion, stop, and test emails
include total elapsed wall time, including queue, dependency, and paused time.
Older registrations without a start timestamp report elapsed time as unavailable.

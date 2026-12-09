# Fixed comparisons use the campaign infrastructure

New feasible-learning experiments use the same campaign runner, task attempts,
controller, dashboard, and model download/export path as existing campaigns.
There is no separate feasible-learning submission loop.

## Prepare the rejection-penalty sweep

Use a fresh checkout and output directory. `initializations.json` maps seeds
101/102/103 to the saved, qualified, zero-PPO-step supervised actors. Paths are
resolved on the machine creating the campaign: generate the campaign on its
execution host, rather than moving a frozen manifest containing local paths.
From `src/` or the checkout root (same on macOS, Windows and Linux):

```sh
python -m decision_making.cluster.feasible_comparison --config SHARED_CONFIG.json --initializations INITIALIZATIONS.json --seed-start FRESH_DEVELOPMENT_SEED_START --output CAMPAIGN_ROOT
python -m decision_making.cluster.campaign prepare --root CAMPAIGN_ROOT --stage baseline-evaluation
```

The generator writes `campaign.json` and `comparison_contract.json` only. Submit
the normal `campaign.sbatch` command printed by `campaign prepare`, or register
this root with the existing campaign controller. Never use both submission
methods for the same root. The workflow is:

1. `baseline-evaluation`: evaluate the three initial actors on the common
   development suite. All must meet the 80% success / <=5% rejection gate.
2. `interception-confirm`: train the four penalty conditions with paired seeds.
3. `validation`: evaluate final and initial actors on the same separate validation
   suite; retain every actor, qualification result and paired difference.

The controller collects each stage before preparing the next. Failed attempts
require explicit retry; qualification failure blocks advancement without changing
thresholds or submitting no-op downstream arrays. All normal campaign status,
report, controller, dashboard and model-bundle commands apply.

## What changes between conditions

Only `environment_kwargs.rejection_penalty_per_second`: **0, .1, .5, 1.0**.
The cost is rate times actual rejected decision seconds; automatic movements
are excluded and the previous accepted trajectory continues.

All conditions share 4x128 actors, four-action interface v5, operating workspace,
CoreXY motion/braking limits, rewards, scenarios, PPO settings, initial raw
Gaussian std .1 (trainable), paired actor hashes, and evaluation schedules.
Each receives 50 updates of 2048 transitions (102,400 total); the curriculum
reference stays at one million. Monitoring and checkpointing occur every update.
The twelve runs total 1,228,800 PPO transitions. Teacher data are reused through
verified actor transfer, not regenerated or silently requalified.

The comparison contract freezes shared configuration, declared overrides,
paired source hashes and evaluation-suite identity. Physical/interface/task
changes cannot be hidden among condition overrides. Unexpected differences,
modified source checkpoints, overlapping suites and altered frozen manifests
are errors.

PPO receives an explicit shared evaluation config with rejection cost zero.
It evaluates its actual step-zero actor on the same schedule as later monitoring,
uses that score for best-checkpoint comparisons, and stores evaluation context
in its checkpoints and run artifacts. Teacher/clone qualification remains
separate provenance. A nonzero-step resume cannot switch evaluation context.
Legacy runs without an explicit evaluation config retain their existing behavior.

Qualification requires >=80% success, <=5% rejection, and success within five
percentage points of the corresponding initial actor on the same validation
suite. No threshold changes, seed replacement, automatic budget extension or
final-test consumption occur. Smoke mode exercises execution but cannot qualify
final actors. Diagnostics report exploration std without changing PPO updates.

## Shared preparation tasks and output

The campaign runner also supports `teacher-qualification`, `demonstrations` and
`supervised-initialization` task kinds in the same attempt/status lifecycle.
Preparation artifacts are hashed and checked before dependent stages run.
Prepared actor references bind to their hashes when baseline tasks are frozen.
Existing teacher and closed-loop clone gates remain mandatory.

Validation writes a standard `validation/export/pool.json` inventory containing
all actors, including initial references and unqualified simulation-review models.
The existing downloader verifies hashes and the existing exporter checks NumPy
parity into ignored `hardware/testable_models/<bundle>/`. Hardware promotion and
motion remain operator actions.

## Historical experiments

The dashboard reads the old `experiment.json` layouts without modifying them.
It links recovery to its original experiment, marks reused results, excludes
reused PPO transitions from new-compute totals, and separates clone qualification
from final PPO validation. Unverifiable historical step-zero rows are omitted
from learning curves. Unknown or missing outcomes are not treated as success.
Curve overlays are restricted to matching recorded suites/source context.

Historical feasible-learning jobs were 13822688..13822694; recovery jobs were
13823147..13823153. Their immutable source/checkpoints/results remain in the
original cluster checkouts. `feasible_recovery.py` is a retired compatibility
entry point, not a new launch path. Historical model architectures, tensor keys,
action decoding and NumPy model formats remain supported.

Uploads require user approval after local tests. New launches use fresh checkouts;
existing campaign jobs, frozen artifacts and hardware are not changed.

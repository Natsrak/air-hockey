# Transferring policies between training stages

`transfer.py` initializes a **new experiment** from a trained actor. It does not
continue the source training state or start training automatically. Run commands
from `src/` with the virtual environment active (see [SETUP.md](../../../SETUP.md)),
using trusted checkpoints from this project. `decision_making/runs/` is local run
output, not in git.

## Interception to returns

Choose `best.pt` from a **version-3 sensor 2D interception** run, such as a run using
`interception_2d_banks.json`. Do not use a 1D or continuous-recovery checkpoint.

Same on macOS and Windows:

```sh
python -m decision_making.rl.transfer --source decision_making/runs/SOURCE_RUN/checkpoints/best.pt --target-config decision_making/rl/configs/return_2d.json --output-dir decision_making/runs/transfer_interception_to_return --learning-rate 0.0001
```

The output directory must not already exist. The tool writes:

- `initialized.pt`: the transferred actor with a fresh critic and optimizer,
  target-seeded RNGs, empty rollout buffer, zero steps/updates/early-stop streak.
- `config.json`: the fully resolved target config, including CLI overrides.
- `transfer.json`: source path and SHA-256, source/target configs, input and action
  mappings, reset/copied state, and deterministic baseline evaluation results.

The source checkpoint and original target JSON are not modified. Source bytes
are read once, so a concurrent training process can atomically replace its
checkpoint without invalidating the recorded hash. The target seed determines
fresh initialization; source RNGs and optimizer moments are never restored.

The default copies the actor's learned `log_std` (exploration). Use
`--reset-exploration` to retain the target's default instead. The critic always
starts fresh because the reward objective changed. Hidden-layer sizes must
match; the target config controls learning rate and the rest of PPO.

Before saving, the tool evaluates both the transferred actor and a freshly
initialized actor on the same target-environment seeds. By default it uses the
target config's evaluation seed start and episode count. `--evaluation-episodes`
overrides the count **in both the baseline and saved training config**, keeping
future comparisons consistent. A smaller count is useful for smoke tests but
makes model selection noisier. This initial comparison does not establish which
initialization will perform better after training.

Inspect the initialized policy (a passive MuJoCo viewer). macOS:

```sh
mjpython -m decision_making.visualization.view_policy decision_making/runs/transfer_interception_to_return/initialized.pt --speed 0.5 --episodes 5
```

Windows (PowerShell):

```powershell
python -m decision_making.visualization.view_policy decision_making/runs/transfer_interception_to_return/initialized.pt --speed 0.5 --episodes 5
```

Then fine-tune in a new run directory (same on macOS and Windows):

```sh
python -m decision_making.rl.train_ppo --config decision_making/runs/transfer_interception_to_return/config.json --resume decision_making/runs/transfer_interception_to_return/initialized.pt --device cpu
```

Use the **generated config**, not the original target JSON, when CLI overrides
were applied. The resume loader checks configuration compatibility. Although the
entry point is `--resume`, the initialized checkpoint has zero training counters
and fresh optimizer state, so the full target training budget remains available.

Training records the transferred baseline at step zero in `metrics.csv`, saves
it as the initial `best.pt`, and carries transfer provenance into subsequent
checkpoints and the run's `transfer.json`. Thus if fine-tuning degrades success,
the original initialization remains available as best. For returns, this best
selection still uses return success rate, not goals or concessions; inspect those
metrics separately. Later ordinary resumes retain provenance and training state.

## What the mapping preserves

The verified adapter names the eight physical observations (`puck_x`, `puck_y`,
estimated velocities, and robot telemetry), and the
two XY position-target actions. Action names, order, target bounds and control
period must match. Return v4 appends scored/conceded event flags and cumulative
scored/conceded counts; interception-to-return initializes their four weight
columns to zero. Contact-history flags and episode clocks are not inputs.

For observations encoded as `obs = scale * physical_value + offset`, the adapter
computes the source observation from its target counterpart:

```text
source_obs = (source_scale / target_scale) * target_obs
             + source_offset - (source_scale / target_scale) * target_offset
```

It incorporates this transform into the actor's first-layer weights and bias.
The current sensor contracts have identical scaling, so horizon changes do not
change the input mapping. Later layers and biases are copied. Inputs are mapped
by name rather than position. Missing source inputs fail instead of being silently
dropped. Added target inputs have zero initial influence but remain trainable.

This preserves immediate actions at equivalent physical states; it does not
promise good behavior after the original contact termination or beyond the
source time horizon. Those situations are new to the transferred policy.

## Supported transitions and extension points

Current verified pairs use coordinated CoreXY motion, with interception sensor
interface v3 and return goal interface v4:

| Source | Target |
|---|---|
| `interception_2d` | `return_2d` |
| `interception_2d` | `interception_2d` |
| `return_2d` | `return_2d` |
| `return_2d` | `match_2d` |
| `match_2d` | `match_2d` |

Bank/direct shot mixtures and initial recovery settings may differ. Continuous
recovery is not supported by this adapter. Legacy version-1/version-2 checkpoints and version-3 return checkpoints are
rejected and must be retrained; changing their version field is not a migration.
Unsupported pairs, different hidden architectures, changed motion limits or
workspaces, and changed control periods fail before creating output artifacts.

To add a future transition:

1. Implement the target training environment and its configuration/factory route.
2. Define named `ObservationField` and `ActionField` interfaces, including units,
   scaling, bounds and controller semantics. Validate them against the live env.
3. Write an adapter returning `(source_interface, target_interface)` and register
   its explicit environment pair/version in `ADAPTERS` in `transfer.py`.
4. Test action equivalence at equivalent physical states, new input behavior,
   rejected incompatibilities, and a training/checkpoint round trip.

The four-action joint-control environment controls **both** mallets and remains
unsupported as a transfer target. The two-action `match_2d` environment supplies a
fixed scripted opponent and supports verified return-to-match transfer. Its twelve
observations share named physical/goal semantics with return v4. Robot workspace,
limits and control period must match; the match duration and serve distribution
may differ. Critic and optimizer start fresh. Self-play requires a separate future
opponent-policy workflow. See [match campaigns](../cluster/MATCH_CAMPAIGNS.md).

Adapters use the current local environment implementation, not archived source
from older runs. Update and version adapters when observation semantics change.

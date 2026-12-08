# Download and review campaign models

The downloader discovers existing frozen exports from any campaign in a dashboard
snapshot. It does not select new policies, train, submit jobs, or control hardware.
Run commands from `src/` (see [SETUP.md](../../../SETUP.md)); they are the same
on macOS and Windows. Set `NETID` using the
[Duke teammate quickstart](README.md#duke-teammate-quickstart).

## Future campaigns: one command

```sh
python -m decision_making.cluster.model_bundle list --refresh
python -m decision_making.cluster.model_bundle fetch --campaign 'YOUR_CAMPAIGN_NAME' --output decision_making/runs/downloaded_models/YOUR_NEW_BUNDLE --refresh
```

Quote wildcard campaign names. Repeat `--campaign` to combine campaigns. Optional
`--stage parents --stage pool` limits exports to interception/return pools;
`--policy 'return-confirm:*'` filters policy IDs. With no stage filter all exported
seeds are retained, including scoring actors. Campaigns stopped before exporting
a pool have no exported models to download. `list` displays the snapshot timestamp,
campaign, stage, policy ID, and checkpoint hash. Without `--refresh`, commands use
the cached snapshot, which can be stale. A failed refresh fails the command.

Use the same `--config` as the dashboard for an SSH alias or custom search
directories. `--host` can select a different Duke login for refresh or an alias
for a standalone download. Use `--snapshot` to read an explicit cache file, such
as `.campaign-dashboard/snapshot.json` from an older dashboard installation.

New bundle directories are required. If a fetch is interrupted, resume it with
the same NetID, `--config`, or `--host` used for the fetch.

```sh
python -m decision_making.cluster.model_bundle download --output BUNDLE
python -m decision_making.cluster.model_bundle prepare --output BUNDLE
python -m decision_making.cluster.model_bundle verify --output BUNDLE
```

Verified checkpoints are skipped; mismatched existing files cause an error, never
an overwrite. Transfers use temporary files and verify the recorded SHA-256 before
promotion. Bundle checkpoint paths are relative so the directory can be moved.
The manifest retains original remote paths and configurations; it is a local
provenance artifact, not a scrubbed public report.

`fetch` automatically calls `prepare`, which resolves checkpoint configs, uses
`decision_making/hardware/export_policy.py` to export all supported actors to
`decision_making/hardware/testable_models/BUNDLE_NAME/`, verifies action parity,
and writes the bundle README. This staging directory is ignored by Git. Existing
files in the top-level `models/` folder are never changed. Use `--hardware-output`
to choose another staging directory. After testing, manually copy any preferred
`.npz` into `models/` (`../models/` from `src/`). Pass an explicit staged model
path to the runner; bare filenames resolved in `hardware/models/` in the November
runner, which is now archived (see [docs/ARCHIVE.md](../../../docs/ARCHIVE.md)).

For goal-aware XY v4 return and match checkpoints, run
`python -m decision_making.hardware.export_policy CHECKPOINT OUTPUT.npz`
directly. These exports support offline inference with 12 inputs and two outputs.
The live runner requires separate support for these interfaces. The exporter
selects the task and interface from the saved checkpoint config.

## November 17 review preset

`--preset review-20261117` replaces campaign filters when creating a bundle. It
includes five new interception/return policies, three historical checkpoints,
and all twelve scoring actors. The playback shortlist uses seed 101 from A/B/C/D;
the remaining seeds support diagnosis. This preset is intentionally historical;
ordinary campaign selection has no campaign names or architectures hardcoded.

The prepared bundle is `decision_making/runs/downloaded_models/review_20261117`.
Its README contains local playback commands and Nano command templates. Hardware
sessions remain operator initiated. Match actors need goal/opponent integration
before live match testing. Keep the original firmware/HOME/limit workflow.

Before benchmarking on the Nano, transfer the generated `*.observations.npz`
alongside each actor and run on the Nano:

```sh
python3 -m decision_making.hardware.benchmark_policy MODEL.npz OBSERVATIONS.npz --output benchmark.json
```

Use the benchmark's help for its exact output options. Record target-machine
latency before choosing policy cadence; development-machine timings are separate.

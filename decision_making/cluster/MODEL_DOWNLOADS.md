# Download and review campaign models

The downloader discovers existing frozen exports from any campaign in a dashboard
snapshot. It does not select new policies, train, submit jobs, or control hardware.
Run commands from the repository root. SSH uses your existing cluster login.

## Future campaigns: one command

```sh
.venv/bin/python -m decision_making.cluster.model_bundle list --refresh
.venv/bin/python -m decision_making.cluster.model_bundle fetch \
  --campaign 'YOUR_CAMPAIGN_NAME' \
  --output decision_making/runs/downloaded_models/YOUR_NEW_BUNDLE --refresh
```

Quote wildcard campaign names. Repeat `--campaign` to combine campaigns. Optional
`--stage parents --stage pool` limits exports to interception/return pools;
`--policy 'return-confirm:*'` filters policy IDs. With no stage filter all exported
seeds are retained, including scoring actors. Campaigns stopped before exporting
a pool have no exported models to download. `list` displays the snapshot timestamp,
campaign, stage, policy ID, and checkpoint hash. Without `--refresh`, commands use
the cached snapshot, which can be stale. A failed refresh fails the command.

Use `--host` for an SSH alias and `--snapshot` for another dashboard cache. Custom
cluster layouts can be collected with the dashboard's configuration support and
then supplied via `--snapshot` without `--refresh`.

New bundle directories are required. If a fetch is interrupted, resume it with:

```sh
.venv/bin/python -m decision_making.cluster.model_bundle download --output BUNDLE
.venv/bin/python -m decision_making.cluster.model_bundle prepare --output BUNDLE
.venv/bin/python -m decision_making.cluster.model_bundle verify --output BUNDLE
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
`hardware/models/` files are never changed. Use `--hardware-output` to choose
another staging directory. After testing, manually copy any preferred `.npz`
into `hardware/models/`. Pass an explicit staged model path to the runner;
bare filenames resolve in `hardware/models/`.

Match actors are exported too, but the manifest labels missing live goal/opponent
inputs; an exported file does not make these inputs available on hardware. Legacy
return v4 and other unsupported interfaces retain their `.pt` for simulation,
with their export limitation recorded rather than silently changing the interface.
The saved checkpoint config, not its filename, determines task and interface.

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
alongside each actor and run:

```sh
python3 -m decision_making.hardware.benchmark_policy MODEL.npz OBSERVATIONS.npz --output benchmark.json
```

Use the benchmark's help for its exact output options. Record target-machine
latency before choosing policy cadence; development-machine timings are separate.

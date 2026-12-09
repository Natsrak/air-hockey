# Campaign dashboard

A local, read-only experiment viewer with manual SSH refresh and offline HTML export.
Its code lives outside the campaign fingerprint directories. It does not submit,
resume, cancel, collect, evaluate, or modify cluster experiments.

## Start

From `src/` with the virtual environment active (see [SETUP.md](../../../SETUP.md)); same on macOS and Windows:

```sh
python -m pip install -r tools/campaign_dashboard/requirements.txt
python -m tools.campaign_dashboard.app
```

Open **http://127.0.0.1:8765**. Existing cached data loads immediately. Click
**Refresh from SSH** to fetch a new snapshot. There is no automatic cluster polling.
Stop the server with Ctrl+C. Use `--port 8766` if the port is occupied.

Follow the [Duke teammate quickstart](../../decision_making/cluster/README.md#duke-teammate-quickstart)
to set `NETID`. Refresh uses `$NETID@login.cs.duke.edu` and scans
`campaign_automation` and `ECE459` under your scratch directory. For an SSH alias
from `~/.ssh/config`, set `ssh_host` in a local copy of `config.example.json`
and supply the relevant path lists. Use `--config /absolute/path/to/config.json` to load
that file. Search directories may be a campaign root or a directory containing
`CHECKOUT/decision_making/runs/CAMPAIGN` directories. Controller registrations also
discover nested scoring campaigns.

## Authentication and refresh

The app uses system SSH in batch mode and honors existing SSH configuration and
authenticated multiplexed connections. It never requests credentials in the browser.
If SSH authentication expires, the page displays an exact `ssh -MNf …` command.
Run that command in a terminal, complete your normal login/MFA, and retry refresh.
It creates a reusable control connection with a one-hour idle lifetime. The control
socket is in the local cache; SSH credentials are not written to dashboard files.

Refresh finds campaigns and queries `squeue` using standard-library Python on the
login node. It only transfers new or changed artifacts and merges them with the
local cache, so archived results remain available. A failed refresh keeps the
previous snapshot. Collection notes report unavailable scheduler information,
incomplete writes, and files above the size limit. Limits are 128 MB for campaign
manifests and reports, 24 MB for journals and curves, and 5 MB for other artifacts.
If a refresh reaches the 512 MB transfer limit, the next refresh picks up the
deferred artifacts.

Local cache files are ignored by Git under `.campaign-dashboard/` (relative to the working directory, so `src/.campaign-dashboard/`). They include raw
artifact copies with internal paths; **share the exported HTML, not the raw cache**.
The default cache is keyed by SSH target. To inspect a snapshot from before
NetID configuration was added, use `--cache .campaign-dashboard` for that
session. Use a separate directory for each explicit cache you refresh.
Without account settings, cached viewing, bundle imports, and exports still work.

## Local tests and runs

The dashboard scans `decision_making/runs` (local run output, not in git) on startup. Use **Refresh local runs**
to rescan without SSH or pick **Local tests and runs** in the campaign family
filter. Local entries include saved training curves, structured evaluation
results where available, and filenames for diagnostic reports and test logs.
Test-only evidence contributes no training-run count or runtime.

The local archive can also contain copies of work executed elsewhere. The
dashboard uses known cluster run names, matching job ledgers and artifact
contents to suppress evidence already indexed on the cluster. It skips model
downloads, source snapshots and setup-only directories.

From `src/` (same on macOS and Windows):

```sh
python -m tools.campaign_dashboard.app --cache .campaign-dashboard --refresh-local
```

## Explore and share

- **Campaigns:** stage/task progression, captured scheduler status, reasons for stops,
  architecture and simulator labels, CSV learning curves, and run provenance.
  In **Training curves**, use `mean_return` for evaluation return,
  `mean_episode_return` for rollout return, and `actor_loss` or `critic_loss` for PPO losses.
- **Historical results:** separate development, validation, and test records. Scoring
  sensor variants and all seeds remain separate. Missing data is never treated as zero.
- **Optuna sweep explorer:** existing journals are replayed locally using Optuna public
  APIs and rendered with its Plotly visualization functions. Newer array campaigns
  freeze sampled trials into task manifests instead of persistent journals. Their
  sweep views are reconstructed in memory and labeled accordingly; observed parameter
  values are categorical and original sampling distributions are not invented.
- **Models to download:** original exported pool selections, checkpoint hashes,
  validation evidence, and local remote-path manifest. No checkpoint download or
  new policy selection occurs. Scoring exports retain every seed by design.
- **Export interactive snapshot:** downloads one self-contained HTML file, including
  chart assets. Open it offline or send it to a teammate/grader. Refresh controls,
  raw configurations, and machine paths are omitted. The local model manifest is
  separate and intentionally retains remote paths for manual downloads.
- **Print / save PDF:** prints the currently selected view.

The simulator revision label is inferred from naming. Source revisions are retained
in run metadata; labels do not establish that experiments are scientifically matched.
Development objectives, return success, and match wins must not be compared as if they
were the same metric. The dashboard performs no new tests or evaluations.

The training runtime card sums per-run wall time from trainer timers and completed
training-only Slurm stages, including any evaluations executed inside those jobs.
Separate evaluation and calibration stages and time spent waiting for a job are
excluded. Parallel runs each contribute their own elapsed time. The card shows
how many recorded runs have timing evidence. A configuration-only entry has a
campaign definition and no located training or evaluation artifacts for that copy.

## Command-line snapshots and verification

From `src/`. The refresh and test commands are the same on macOS and Windows:

```sh
# One read-only SSH refresh, then exit.
python -m tools.campaign_dashboard.app --refresh-once

python -m unittest tools.campaign_dashboard.test_dashboard -v
```

Exports differ only in the temporary-file path. macOS:

```sh
# Export cached results without contacting the cluster.
python -m tools.campaign_dashboard.app --export /tmp/campaign-results.html

# Replay a previously captured artifact bundle, without SSH.
python -m tools.campaign_dashboard.app --import-bundle /path/to/artifacts.json --export /tmp/campaign-results.html
```

Windows (PowerShell):

```powershell
# Export cached results without contacting the cluster.
python -m tools.campaign_dashboard.app --export "$env:TEMP\campaign-results.html"

# Replay a previously captured artifact bundle, without SSH.
python -m tools.campaign_dashboard.app --import-bundle C:/path/to/artifacts.json --export "$env:TEMP\campaign-results.html"
```

The app binds only to `127.0.0.1` and validates the Host header, request origin, and
per-process refresh token. It is a local development server, not a shared hosting
service. Offline exports need no server or cluster account.

## Fixed comparisons and standalone history

New fixed comparisons are normal campaigns and appear as soon as their
`campaign.json` is discoverable, including before task preparation. Their
comparison contract lists shared settings, allowed condition changes, paired
source hashes and evaluation suites. Condition labels and suite identities appear
with results and run provenance; curve overlays select one compatible suite at a
time. Qualification-unmet, execution-failed and not-advanced evidence are distinct.

The collector also recognizes the historical feasible-learning `experiment.json`
layout. It is displayed read-only, with original/recovery links, reused-result
counts, and recorded newly trained PPO transitions. Group index files are not
misidentified as campaigns. Historical clone qualification scores remain separate
from PPO validation; unverified step-zero rows are excluded from learning curves.
Missing outcomes remain unknown. This compatibility view never writes campaign
artifacts or submits/retries jobs. Offline snapshots have the same rendering.

## Standalone campaigns and teammate results

Refresh also discovers standalone scripted-opponent jobs under `CHECKOUT/run`,
and self-play or Campaign 5 manifests under `CHECKOUT/results` or directly in a
configured directory. The dashboard shows recorded held-out results and any
saved Slurm job IDs. Self-play sweeps show the number of planned screening tasks
and the saved final rankings. Training curves require their own recorded CSVs.

Each teammate can refresh using their own Duke account and send a path-scrubbed
results summary. Run these commands from `src/` (same on macOS and Windows):

```sh
# On each teammate’s machine, using their own NETID or --config.
python -m tools.campaign_dashboard.app --refresh-once --share-summary teammate-results.json

# On the report author’s machine, with their own cache settings.
python -m tools.campaign_dashboard.app --include-summary /path/to/teammate-results.json --export campaign-results.html
```

The merged export deduplicates campaign IDs and keeps each campaign’s evaluation
suite separate. A shared summary carries results and stage records. Its source
cache keeps the training curves, studies, and downloadable checkpoint paths.

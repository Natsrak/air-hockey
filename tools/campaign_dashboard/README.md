# Campaign dashboard

A local, read-only experiment viewer with manual SSH refresh and offline HTML export.
Its code lives outside the campaign fingerprint directories. It does not submit,
resume, cancel, collect, evaluate, or modify cluster experiments.

## Start

From the repository root:

```bash
.venv/bin/python -m pip install -r tools/campaign_dashboard/requirements.txt
.venv/bin/python -m tools.campaign_dashboard.app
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

Local cache files are ignored by Git under `.campaign-dashboard/`. They include raw
artifact copies with internal paths; **share the exported HTML, not the raw cache**.
The default cache is keyed by SSH target. To inspect a snapshot from before
NetID configuration was added, use `--cache .campaign-dashboard` for that
session. Use a separate directory for each explicit cache you refresh.
Without account settings, cached viewing, bundle imports, and exports still work.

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

## Command-line snapshots and verification

```bash
# One read-only SSH refresh, then exit.
.venv/bin/python -m tools.campaign_dashboard.app --refresh-once

# Export cached results without contacting the cluster.
.venv/bin/python -m tools.campaign_dashboard.app --export /tmp/campaign-results.html

# Replay a previously captured artifact bundle, without SSH.
.venv/bin/python -m tools.campaign_dashboard.app --import-bundle /path/to/artifacts.json --export /tmp/campaign-results.html

.venv/bin/python -m unittest tools.campaign_dashboard.test_dashboard -v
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

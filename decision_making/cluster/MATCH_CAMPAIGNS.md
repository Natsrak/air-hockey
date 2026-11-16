# Scripted-opponent match campaigns

The `match_2d` stage trains against one fixed scripted opponent, from each selected
return actor and from scratch. Self-play and difficulty mixtures are not included.
Defaults are 30-second games, opponent speed 1.5 m/s, acceleration 7 m/s², and goal
rewards +1/−1. New campaign presets vary legal serve X positions reproducibly.
Existing standalone match configs retain fixed serves unless `vary_serves` is true.

## Enable matches in a new campaign

Add `"match": true` to a campaign config, or create a fully expanded config:

```sh
.venv/bin/python -m decision_making.cluster.match_campaign \
  --config /absolute/path/to/source/campaign.json \
  --output /absolute/path/to/new/match_campaign.json
```

This mirrors the return preset's trial/step budgets, finalist counts and pool size.
Robot limits, frame skip and optional workspace come from the return config.
The generated `match` section can be edited independently before preparation.
The hardware preset generator also accepts `--with-matches`.
Do not edit an active campaign or upload into its checkout. Use a new code checkout
and campaign root for this revision. Original checkpoint/config versions are not
rewritten; incompatible policies fail validation.

A new full campaign runs the existing stages through `test`, then:

1. `match-pilot`: scratch and one deterministic return parent.
2. `match-search`: transfer search per return parent, plus scratch search.
3. `match-confirm`: separately selected transfer/scratch finalists, fresh seeds.
4. `match-pool`: common validation, quality filtering, deduplication and diversity.
5. `match-test`: held-out evaluation of the frozen pool.

The parent set always comes from return `pool`; return test scores never select
parents. Existing campaigns without a match section retain their original stages.

## Start from an existing return pool

From the new checkout, create the match config from the campaign that produced
that return pool, then import its exported `pool.json`:

```sh
.venv/bin/python -m decision_making.cluster.campaign from-pool \
  --pool /absolute/path/to/finished/return/pool/export/pool.json \
  --config /absolute/path/to/new/match_campaign.json \
  --root /absolute/path/to/new/match_run
```

This verifies every checkpoint and its transfer interface, copies the parents,
and prints the `match-pilot` submission command. It never submits jobs. The old
interception-pool import still starts at `return-search`. Keep old and new robot
motion constraints in separate campaigns; never pool incompatible policies.
Matching architecture is inherited separately for each transfer branch.

For each stage, submit only the command printed by prepare, then collect after
all tasks complete:

```sh
.venv/bin/python -m decision_making.cluster.campaign prepare \
  --root /absolute/path/to/new/match_run --stage match-search
.venv/bin/python -m decision_making.cluster.campaign status \
  --root /absolute/path/to/new/match_run
.venv/bin/python -m decision_making.cluster.campaign collect \
  --root /absolute/path/to/new/match_run --stage match-search
```

## Evaluation and artifacts

Development, validation and test seeds are disjoint. Initial servers are balanced
(with one extra robot serve for odd counts), and every candidate sees the same
seeded initial positions. Later serves depend on the trajectory and goals.
Scheduled match endings are not timeout failures. Match results report wins,
draws, losses, goal difference and goals per game, with initial-server breakdowns.
These are empirical estimates against one controller, not self-play strength.

Match checkpoint and candidate ranking use win rate first, then goal difference.
The search objective's bounded tie-break term cannot outweigh one additional win
in the fixed development suite. Validation defaults require at least 0.5 win rate
and retain policies within 0.05 of the best qualifying win rate. Duplicate weights
are removed, then action disagreement promotes diversity. Size targets are never
silently relaxed; an empty pool cannot proceed to testing.

`comparison.json` in pilot/search/confirm/pool keeps both scratch and transfer
branches, including validation candidates excluded from the selected pool. It
links learning curves and records initialization metrics and inherited/new steps.
`match-pool/export/pool.json` contains the copied selected checkpoints;
`match-test/test_report.json` records held-out results and the frozen pool checksum.
Training stores the best win rate and goal-difference tie-break in checkpoints.
Campaign candidate metrics describe the final trained checkpoint, as in earlier
stages; `best.pt` remains available independently inside each training run.

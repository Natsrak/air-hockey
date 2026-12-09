# Scripted-opponent match campaigns

The `match_2d` stage trains against one fixed scripted opponent, from each selected
return actor and from scratch. Self-play and difficulty mixtures are not included.
Defaults are 30-second games, opponent speed 1.5 m/s, acceleration 7 m/s², and goal
rewards +1/−1. New campaign presets vary legal serve X positions reproducibly.
Existing standalone match configs retain fixed serves unless `vary_serves` is true.

Commands in this guide run on the cluster (Linux), from the campaign's checkout root.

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

## Scratch-only three-interface research sweep

### XY incoming-shot reward experiment

Generate a single scratch-match preset from the checkout that will run it:

```sh
.venv/bin/python -m decision_making.cluster.match_campaign --incoming-reward \
  --output decision_making/runs/xy_incoming_reward_preset.json
.venv/bin/python -m decision_making.cluster.campaign prepare \
  --config decision_making/runs/xy_incoming_reward_preset.json \
  --root decision_making/runs/xy_incoming_reward --stage match-pilot
```

Preparation prints the pilot's submission command. Check registered evaluation
seed ranges before submitting. Run the pilot first and verify elapsed time,
peak job memory, and collection of its final checkpoint before starting the
existing campaign controller on the same prepared root. The controller then
advances through search, confirmation, validation and held-out testing.

The preset uses interface v4 with goal-aware observations, a 66 mm robot
starting line, and 30-second matches. Incoming shots launch at reset and after
goals, with 50% direct and 25% from each bank side. Speed is uniform between
0.1 and 6 m/s. Stalled pucks stay in play. The experimental reward settings are
independent of opponent placement. The preset hides and disables collisions on
the opponent. To use a stationary paddle, set `opponent_mode` to `stationary`
and `opponent_position` to a legal XY pair in metres. The paddle stays at that
position across contacts and re-serves. For direct environment use, a stationary
position can also be passed as a reset option.

Search uses 48 frozen PPO recipes across four architectures and three training
seeds. The top two complete recipe groups by mean goal difference, then win
rate, are retrained on three fresh seeds each. Validation uses one job per
actor, and test evaluates the three actors from the selected recipe. Each job
requests eight CPUs. Arrays are unthrottled. The default development, validation
and test seed blocks start at 120000000, 120010000 and 120020000.

Dashboard snapshots show goal difference, shaped return, the reward components,
bank-side and launch-speed results. Per-match launched-shot records are also
available in the evaluation artifacts. Use `--incoming-reward --smoke` for a
short local fixture with two recipes and two training seeds. Smoke results are
for pipeline checks.

### Repeat with the distance reward removed

In a fresh checkout, derive the ablation preset from a completed XY
incoming-shot campaign:

```sh
.venv/bin/python -m decision_making.cluster.match_campaign \
  --ablate-approach-from /absolute/path/to/original/campaign.json \
  --output decision_making/runs/xy_incoming_no_approach_preset.json
```

Use the existing pilot and controller workflow. The new preset copies the
original recipes, budgets, training seeds, evaluation schedules, and Slurm
settings. The distance bonus stays at zero while the slow-approach penalty
still uses the original approach condition. The shared evaluation seeds
are intentional for this matched comparison.

Collection writes `reward_ablation.json` in `match-search` with all recipe
and seed pairs and in `match-test` with each campaign's selected recipe,
per-seed outcomes, and shot summaries. The reports show native return and
return with the distance bonus subtracted. Keep the original campaign manifest
and collected reports accessible at their recorded paths.

### Repeat with a parking penalty

Use `--add-parking-penalty-from /absolute/path/to/no-approach/campaign.json`
with the same generator and a new output preset. The penalty uses the measured
robot position at each control step and a fixed point at table center X and the
configured defensive line. It scales from zero at park to −0.1 at the farthest
legal workspace corner. The puck-distance bonus stays disabled.

The resulting `reward_ablation.json` reports compare against the no-distance-bonus
campaign. They include native return and return with the parking penalty removed.

### Matched position, arrival-velocity and timed policies

Generate the matched packages in a fresh run directory (no jobs are submitted):

```sh
.venv/bin/python -m decision_making.cluster.match_campaign --scratch \
  --output decision_making/runs/match_scratch_20261118 \
  --seed-start 100000000
```

This creates `xy/campaign.json`, `xy_velocity/campaign.json`,
`xy_velocity_time/campaign.json`, and one shared `recipes.json`. Check the proposed
seed blocks against existing experiment reservations before generation. Defaults
reserve development 100000000–100000099, validation 100010000–100010299 and test
100020000–100020599, shared across interfaces. The November 18 cached campaign
inventory contained no overlapping reservations.

Each package has `workflow.type = "match-scratch"`, the five canonical match
stages, and no interception/return prerequisite. `match.recipes` freezes complete
PPO/network recipes; `match.search_seeds` declares the complete tuning groups.
The runner uses ordinary train/evaluate tasks, existing manifests, fingerprint
checks, retry handling and controller stage progression. Do not modify a frozen
campaign or reuse an active checkout.

All interfaces train from scratch with `[128,128]` networks, current canonical
motion limits, 30-second games, varied serves, goal rewards +1/−1, and the existing
opponent curriculum. Timed actions use 0.02–1.0 seconds. Evaluation always uses
full opponent strength and balanced initial servers. No command penalty, reward
shaping, transfer, architecture search or self-play is introduced.

The 12 shared recipes comprise three gamma anchors (0.99, 0.995, 0.999) and nine
seeded random proposals over learning rate, gamma, initial exploration and rollout
length. Each runs for one million transitions on seeds 201/202. The two best
complete seed groups are retrained from scratch for two million transitions on
401/402/403. Final-actor development scores rank search recipes by mean win rate,
then goal difference, then recipe ID. Development evaluations occur every 50
updates plus initial/final evaluation, avoiding the excessive cost of the old
five-update schedule for full games.

Validation evaluates all six confirmed actors on 300 games. `match-pool` selects
one recipe and copies **all three** seed actors; it does not select lucky seeds.
`match-test` evaluates these immutable actors on 600 fresh games each. Training
cost is approximately 36M transitions per interface (108M total), plus 20,480-step
pilots. Evaluation simulation is additional compute. Recipe summaries retain
per-seed evidence; averaged duration quantiles are averages of actor summaries,
not pooled distribution quantiles.

Research completion does not certify deployment. Research exports carry
`research_only: true` and `qualification_status: "not assessed"`, without a
performance `target_met` gate; even all-draw experiments reach testing. Existing
transfer campaigns and their quality thresholds are unchanged. Rankings appear
in existing `collected.json`/`comparison.json` reports and dashboard details.

Prepare the first interface using the standard runner:

```sh
.venv/bin/python -m decision_making.cluster.campaign prepare \
  --config decision_making/runs/match_scratch_20261118/xy/campaign.json \
  --root decision_making/runs/match_scratch_xy_run --stage match-pilot
```

Use the existing external controller after successful local smoke verification
and available cluster capacity. Default arrays request two CPUs per task and cap
concurrency at 32. Run XY, then XY-velocity, then timed actions; do not register
all three simultaneously when operating under that aggregate cap. Inspect pilot
throughput/failures before advancing production. Never resume unrelated upstream
campaign controllers to start these scratch campaigns.

### Full overnight comparison

Add `--full-comparison --seed-start 110000000` to the scratch generator command
and choose a new output directory. This opt-in preset reuses the existing
comparison search space, adding gamma 0.999. It freezes 48 unique recipes: 12
for each of 2×32, 2×64, 2×128 and 4×128. Each architecture has the three gamma
anchors plus nine random proposals. Search uses seeds 201–203, then confirms
two recipes per interface on 401–403. Total training is 468M transitions plus
pilots. Evaluate approximately every 100,000 transitions (rounded up to a whole
number of rollout updates), plus initial/final evaluation.

Run all three interfaces concurrently with the existing controller, each capped
at 64 two-CPU tasks: at most 384 training CPUs. Keep controller headroom within
the account quota. Each campaign independently progresses through its pilot,
search, confirmation, validation and held-out test, with existing failure stops
and completion/failure emails. The original smaller preset is unchanged.

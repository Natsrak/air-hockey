# Campaign 4

## Self-play

The self-play arm starts from the Campaign 3.2 task 133 actor with a fresh
critic and optimizer. It trains only against the unchanged task 133 checkpoint.
Both sides still use the same eight observations and two XY actions. Learner
ends and serving ends remain balanced.

Every rally starts with the existing slow wide serve at 0.16 m/s. A goal ends
the rally and pays +10 for scoring or −10 for conceding. The 15-second time
limit truncates the rally. Stall clocks and positioning do not affect payoff
or the end of a rally.

A distinct learner hit can earn two independent bonuses. The existing
goal-alignment curve pays up to +2. The speed bonus uses the outgoing
learner-relative Y velocity from the first physics tick after contact. It pays
zero at or below 1.5 m/s, rises linearly to +3 at 4.0 m/s, and stays capped.
Separate hits can earn both bonuses. The contact itself has no flat reward.

Screening retains the eight PPO settings, 262,144 learner steps and 65,536-step
evaluation intervals. Pass the verified array size explicitly with
`--task-count` for `--campaign campaign4-self-play`. Each task receives one
setting and training seed, with setting counts differing by at most one. The
runtime uses the frozen baseline, screening, selection, continuation and final
evaluation stages in `decision_making.rl.train_self_play`.

Self-play ranking uses goal differential against frozen 133 after the >95%
contact guardrail in each slow-shot band. Evaluation also reports the share of
all fixed evaluation feeds returned above 1.5 m/s forward, including misses in
the denominator. The fixed-feed arm uses the 50/50 ranking described below.

For a local view, open the task 133 checkpoint with `--self_play
--self-play-rules campaign4`. That flag selects the training rules and uses the
original task 133 as the default opponent. Mouse puck controls, **N** for the
next rally and **Tab** to switch learner ends still work.

## Fixed-feed episodes

Use `--campaign campaign4-fixed-feed` with the same trainer and an explicit
`--task-count`. This arm starts from Campaign 3.2 task 133 with a fresh critic
and optimizer. Training has one mallet and no opposing policy. Learners use
the same eight PPO settings and screening schedule as the self-play arm.

The mallet starts at rest with randomized X and Y fixed at 0.207645 m. The
Campaign 2 simulator feed mix is 35% very slow, 25% slow, 23% ordinary and
17% fast. Slow feeds are direct shots. The ordinary and fast mix is 40%
direct, 30% left bank and 30% right bank. A first contact or miss terminates
the episode. Wall bounces leave the episode active. The training time limit
is five seconds for slow and very-slow feeds and three seconds otherwise.

Only the first hit's aim and forward speed contribute to training reward.
An extra physics tick measures the outgoing velocity. Goal alignment pays up
to +0.80. The speed reward is zero through 1.5 m/s, rises linearly to +1.50
at 4.0 m/s and is capped above that. The two terms are independent. Misses,
timeouts, rejected commands and contact itself carry no separate reward.

Both arms use the same evaluation as the submitted self-play sweep, including
its original fixed-feed benchmark settings and the independent full-rally
suite against frozen 133. The per-band slow-shot contact gate remains greater
than 95%. The fixed-feed arm ranks eligible checkpoints by the equal-weight
mean of normalized goal differential, `(net goals per rally + 1) / 2`, and the
fraction of all evaluation feeds returned above 1.5 m/s. The checkpoint,
continuation plateau and final ranking all use the combined score. Results
also include the unscaled metrics.

The local smoke path accepts the same stages as the self-play arm: `manifest`,
`baseline`, `screen`, `select`, `continue`, `final`, and `rank`. Use
`--smoke --task-count 8 --output /path/to/scratch` with each stage and screen
task IDs 0 and 1. Smoke results validate plumbing on tiny budgets and suites.

## Fine-tune of the Campaign 4 best model

`models/campaign_4/rank01_task533_full_rail_speed_cap6_seed523000_ft524000` is
the model selected for play on the real table. It descends from Campaign 4
self-play task 533 through four more training stages, all on the cluster:

| Stage | Checkpoint | Training |
|---|---|---|
| Campaign 4 self-play | task 533, step 196,608 | Started from Campaign 3.2 task 133 and played full rallies against a frozen copy of 133. Every rally opened with a 0.16 m/s wide serve, with learner and serving ends balanced. |
| Fast-bank fine-tune | seed 519002 | 1,048,576 more steps against a human-like scripted mallet. Openings were 75% banks and 25% direct shots. Banks bounced before midfield, and arrival speed rose over four phases from 1.5–2.0 to 3.5–4.25 m/s. |
| Offense pilot, control arm | seed 522002 | 262,144 steps with the same bank curriculum and the original +3 speed cap. 25% of starts were learner possession, half with a stationary puck and half with a moving one; the rest kept the 75/25 bank-to-direct mix. |
| Speed-cap sweep | +6 cap, seed 523000 | 262,144 steps from 522002 with the same openings and possession practice, with the forward-speed bonus cap raised from +3 to +6. |
| Full-rail fine-tune | +6 cap, seed 524000 | 262,144 steps from 523000 in four equal phases. The human-like mallet struck every opening: 75% banks and 25% direct shots, with bank targets balanced across both rails and four segments per rail. Late bounces were allowed, and alternating two-rail banks targeted the last quarter of the opposite rail. The final phase used 3.5–4.25 m/s incoming singles and 2.55–3.10 m/s incoming corner doubles, measured at the defensive line. |

**Final reward.** +10 for scoring and −10 for conceding, with rallies capped at
15 seconds. Each hit can earn up to +2 for aim (a straight-line projection of
the outgoing puck toward the opponent's goal mouth) and up to +6 for forward
speed: zero through 1.5 m/s of outgoing forward velocity, rising linearly to +6
at 4.0 m/s and capped above that. Flat contact rewards, corner-stall penalties
and positioning penalties were off.

**Results.** Held-out evaluation against the aggressive human-like scripted
mallet, 768 live rallies per model ([full_rail_report.json](full_rail_report.json)):

- The fine-tune scored 41 and conceded 240, a goal differential of −199. That
  led all 12 full-rail fine-tunes.
- It tied its parent (speed-cap +6, seed 523000: 45 scored, 244 conceded, −199)
  and conceded four fewer live goals.
- On corner doubles (two-rail banks) it conceded 14 of 144, down from the
  parent's 18 of 144.
- No fine-tune met all of the campaign's promotion gates, this one included.

The parent came from the speed-cap sweep ([speed_cap_sweep_report.json](speed_cap_sweep_report.json)):
12 runs (caps +3 to +6 × seeds 523000–523002) evaluated on 600 live rallies
and 400 bank drills each. Cap +6, seed 523000 was the only run with a positive
live goal differential (48 scored, 43 conceded, +5), against the frozen
522002 control's 57 scored and 70 conceded (−13). It conceded 3 of the 100
fastest bank drills, so it did not pass the sweep's defense gate.

### Files

| File | Contents |
|---|---|
| `speed_cap_sweep_report.json` | Speed-cap sweep: every run's live-rally and bank-drill results, with the frozen control |
| `full_rail_manifest.json` | Full-rail fine-tune specification: parents, reward caps, curriculum phases and held-out openings |
| `full_rail_report.json` | Full-rail fine-tune results: the frozen parents and all 12 candidates, by opening |

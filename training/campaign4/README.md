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

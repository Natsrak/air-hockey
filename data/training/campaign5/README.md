# Campaign 5 handoff prompt

## Progress at submission (Dec 8, 2026)

Training was still running when the project was submitted. The model in
`models/campaign_5/`, `xy_campaign5_banks_task386_cycle01_step000016384`, is the
cycle 1 post-bank checkpoint of task 14130688_386.

| Phase | Result |
|---|---|
| Cycle 1 screening against task 533 | +13 goal differential over 80 rallies at 65,536 learner steps |
| Cycle 1 fresh-seed confirmation | +13 over 80 rallies with the same snapshot |
| Cycle 1 post-bank test | +11 over 80 rallies after the 16,384-step bank-shot retry, which earned promotion |
| Cycle 2 screening against its own promoted model | Best +2 at 393,216 steps; −8 at the 1,048,576-step cap |

Cycle 2 stopped at its self-play gate without triggering confirmation. The
post-bank test used a different rally set from the screening and confirmation
tests.

## Implemented workflow

Campaign 5 starts from Campaign 4 self-play task 533 at step 196,608. The runner
copies it into the output directory, records its checksum, and uses it as a fixed
480-rally benchmark across cycles. Each phase initializes a fresh critic and
optimizer and copies the actor from its starting checkpoint. The initial PPO
settings come from task 533.

| Phase | Training and promotion |
| --- | --- |
| Self-play | Up to 1,048,576 learner steps per cycle, with up to 16 checks. Training mixes wide serves (65%), side-rail feeds (12.5%), end-rail feeds (12.5%), and stationary corners (10%). Wide serves vary from 0.16 to 0.64 m/s. Training and match evaluations end at the first goal or 15 seconds. Every 65,536 steps, screen the current snapshot on the same 80 wide-serve rallies. At +10 net goals or better, confirm that snapshot on 80 fresh rallies, requiring +6 or better against the same opponent. Both suites mirror the table and serving ends in pairs. A goal after a side-rail bounce following the learner's last touch pays +15 in place of +10, on top of hit bonuses. |
| Banks | 32,768 steps. The puck starts before one side-rail bounce. Training proposes launch depths from 0.40 to 1.30 m and speeds from 0.45 to 5.50 m/s. The training speed bands are 0.45–2.0 (5%), 2.0–3.0 (20%), and 3.0–5.5 m/s (75%). Each bank side samples equally across four launch-angle bands of 45–62°, 62–70°, 70–78°, and 78–86° from straight toward the defended end. MuJoCo verifies each feed would score with the defender disabled. |
| Bank reward | The training episode ends on first contact or a goal, with a 3–5 second cap. After first contact, an isolated puck-only MuJoCo rollout checks up to 1.5 seconds of flight. A bank into the far goal pays +15. An own goal in the rollout or a goal conceded before contact pays −10. The first hit can also earn up to +1.5 for aim and a forward speed bonus that rises linearly from zero at 1.0 m/s to +2.5 at 4.0 m/s. |
| Bank promotion | The post-bank policy must win by at least five net goals over one 80-rally suite against the cycle's frozen opponent. Retries reuse the same match suite. |
| Bank retries | If the 32,768-step attempt fails promotion, restart from the saved pre-drill checkpoint for 16,384 bank steps. If that fails, restart again from the same checkpoint for 8,192 bank steps. A successful policy becomes the next frozen opponent and the cycle repeats without a cycle-count limit. The run stops when self-play fails its gate at the cap, the bank retries are exhausted, or Slurm reaches its time limit. |
| Defense specialist | A separate 32,768-step run with 75% single-bank and 25% direct goal-bound feeds and the same speed mix as the bank drill. Direct shots sample equally across 0–10°, 10–20°, and 20–40°. Reward only −10 for an own goal before contact or in the isolated 1.5-second post-contact rollout. Training ends at first contact or a goal, with a timeout cap. Held-out reporting follows the puck after contact and compares actual saves against the source policy. |

### CPU and MJX training backends

The default uses native CPU MuJoCo. Existing serial commands and the
`--bank-workers` CPU process option still work. `--simulators N` collects one
PPO batch across N tables for each training phase. `--bank-workers` can override
the bank table count.

Install the optional backend into a separate environment that has the normal
training dependencies. For a compatible NVIDIA CUDA 12 host:

```bash
python -m pip install "mujoco-mjx==4.1.0" "jax[cuda12]==0.12.1"
```

Use the following command inside that environment and with a GPU allocation,
on that host (Linux shell).

```bash
python -u -m decision_making.rl.train_campaign5 cycle \
  --physics-backend mjx --simulators 8 --bank-batch-steps 4096 \
  --device cpu --output /tmp/ece459-campaign5-mjx
```

`--physics-backend mjx` selects GPU physics for both bank fine-tuning and
self-play. `--device` controls PyTorch separately. `--physics-device cpu` runs
the same MJX implementation on CPU for backend checks. The shot sampler checks
that incoming launches score on the selected training backend. Promotion uses
native CPU evaluation. The live training tables and
the isolated post-contact reward rollouts use the selected training backend.

Both paths save the same PyTorch checkpoint format. The interactive viewer
loads these checkpoints with the original MuJoCo simulator. MJX runs isolated
puck flights on device and synchronizes the controlled table ticks with the
host-side controller and reward logic. End-to-end GPU speed and contact
behavior need to be validated on the intended hardware before comparing runs.
In the local MJX CPU checks, goal crossings and contact timings matched the
tested native cases, while post-contact puck speeds differed on several hits.

Other table campaigns can use the same collector by providing an environment
factory to `TableRollouts`. The environment implements the ordinary reset and
step interface and identifies its trainable tables with `training_physics()`.

### MuJoCo starting-state preview

Run the following from `src/`. On macOS, the cache setting reuses the compiled
modules in the existing viewer cache for files macOS has offloaded.

macOS (Terminal):

```bash
cd "$HOME/Documents/Cool Projects/ECE459/src" &&
export PYTHONPYCACHEPREFIX=/private/tmp/ece459-fresh-viewer-cache &&
PYTHON="$HOME/Library/Application Support/ECE459/viewer-venv/bin/python" &&
MODEL="../models/campaign_4/xy_campaign4_selfplay_task533_step000196608.pt" &&
"$PYTHON" -u -m decision_making.visualization.view_policy "$MODEL" --campaign5-feed banks
```

Windows (PowerShell, with the virtual environment from [SETUP.md](../../../SETUP.md) active):

```powershell
$MODEL = "../models/campaign_4/xy_campaign4_selfplay_task533_step000196608.pt"
python -u -m decision_making.visualization.view_policy $MODEL --campaign5-feed banks
```

The feed opens paused at the starting positions. **Space** plays or pauses.
**N** advances to the next seed and **R** replays the current seed. **0** shows
the chosen curriculum's mixture, **1** and **2** select left and right banks,
and **3** selects direct shots. Drag and release the puck with the mouse.

With the same variables, preview the specialist's feed mix and follow
the puck after first contact. macOS:

```bash
"$PYTHON" -u -m decision_making.visualization.view_policy "$MODEL" --campaign5-feed defense --campaign5-play-out
```

Windows (PowerShell):

```powershell
python -u -m decision_making.visualization.view_policy $MODEL --campaign5-feed defense --campaign5-play-out
```

With the same variables, open the full-rally preview as follows.
The overlay shows the teal learner's most recent hit, cumulative aim and speed
bonuses, and the previous rally's goal reward. **N** starts another rally,
**Tab** swaps ends, and **1–4** select each training start family. The mouse
still controls the puck. Replace the first checkpoint to watch a candidate
against task 533. macOS:

```bash
"$PYTHON" -u -m decision_making.visualization.view_policy --self_play_opponent "$MODEL" "$MODEL" --self-play-rules campaign5
```

Windows (PowerShell):

```powershell
python -u -m decision_making.visualization.view_policy --self_play_opponent $MODEL $MODEL --self-play-rules campaign5
```

### Local training entry points

From `src/`. macOS:

```bash
"$PYTHON" -u -m decision_making.rl.train_campaign5 cycle --output /tmp/ece459-campaign5-cycle
"$PYTHON" -u -m decision_making.rl.train_campaign5 defense --output /tmp/ece459-campaign5-defense
```

Windows (PowerShell):

```powershell
python -u -m decision_making.rl.train_campaign5 cycle --output "$env:TEMP/ece459-campaign5-cycle"
python -u -m decision_making.rl.train_campaign5 defense --output "$env:TEMP/ece459-campaign5-defense"
```

Add `--smoke` and use separate output directories for short wiring checks.
The short cycle test uses four-rally suites, so it ends at the self-play gate.
Use `--self-play-steps` to override the per-cycle self-play budget.
With `--restart-on-failure`, a failed self-play gate or exhausted bank retries
starts another attempt at the same cycle with fresh seeds. It uses the last
promoted checkpoint, or the starter until the first promotion. Failed attempts
and checkpoints remain in the cycle's output directory.
For eight CPU bank simulators, add `--bank-workers 8 --bank-batch-steps 4096`
and allocate eight CPUs to the task. The main bank phase still collects 32,768
actions overall, or eight PPO batches. The bank portions of retries use the
same worker and batch settings. Self-play runs serially unless you select
multiple simulators. Evaluation runs serially on the reference CPU backend.
Use `--starter PATH` to initialize a separate defense specialist from a later
accepted checkpoint. The result files contain checkpoints and hashes, matched
test seeds, goal and scoreless counts, save totals, and promotion decisions.
Rerunning with the same settings and output directory reuses completed phases.
An interrupted phase without a result file restarts from its saved source.
The cycle runner writes the latest accepted checkpoint and hash to
`progress.json` as soon as it passes promotion.
The local Slurm wrapper is [`src/decision_making/cluster/campaign5.sbatch`](../../../src/decision_making/cluster/campaign5.sbatch).

---

Copy everything below into a new chat with the ECE459 repository open, or ask the new chat to read this file as your opening prompt.

---

We’re working on the Duke ECE459 air-hockey project. My Mac checkout is `/Users/jonahwolf/Documents/Cool Projects/ECE459`. The next campaign I want to prepare for Duke Slurm is **Campaign 5, a bank-shot fine-tuning cycle**. Start from our current best model, alternate full-rally self-play with short episodes that teach it to receive banks, and keep promoting the best version that passes the match checks. I also want a separate defense specialist to train against as we work toward tournament training. Start with discussion. I’ll decide the open settings with you before implementation.

## My Campaign 5 idea

1. **Start from the current best and freeze a copy.** Train the learner in full rallies against its frozen starting version with reward weights a little different from, but similar to, the last self-play training. I need a list of the previous weights before we decide what to change. Train until the learner beats its frozen starting version **by a margin of five goals**. Decide with me how many rallies the margin is measured over and how to confirm it.
2. **Fine-tune on short bank-shot episodes.** Take the improved model into a single-mallet fixed-feed phase with varied incoming bank angles and speeds. Start the puck **before the bounce** so the policy has to read the incoming motion and the rebound. Build on the existing first-contact setup. Check whether it saves more banks while still handling direct shots and scoring.
3. **Return to full matches and check promotion.** Play the bank-fine-tuned copy against the original frozen model and check whether it still beats that model. If it does and is the new best, continue the cycle with it. If it fails against the frozen counterpart, go back to the last iteration, pick the model that still beat the frozen one, and try fixed-episode learning again from that version. Keep the last validated winner available for rollback. Discuss with me which checkpoint we mean by “original” at this gate, especially after the first cycle.
4. **Repeat with the new current best.** Alternate full-rally self-play, short fixed-feed bank fine-tuning, and full-match validation. Each self-play phase starts from the current best and trains toward the five-goal margin against its frozen copy. Discuss how to decide whether there is still progress and when to stop.
5. **Build a separate defense specialist for training.** Fine-tune a copy of our current model so it is as hard to score on as possible. Its only purpose is to be a good opponent for training my main model to become a better scorer. It can lose other functionality, including attack, if that improves its defense. Keep it separate from the main training cycle. Discuss how to train and evaluate it before choosing its settings.

Tournament training is the direction I’m working toward. For this step, focus on the alternating training cycle and the defensive opponent.

## How I want to work

- During discussion, keep answers short, precise, and conceptual. Ask a few questions at a time. Put them directly in the chat if a separate question interface may be hard to see. Wait for my answers before making decisions I asked to discuss.
- Read the repository and use the existing simulator, checkpoints, and evaluation code. I’ll approve before you edit implementation files. Once I approve implementation, build it, test locally with real checkpoints, and verify the relevant entry points before asking me to try it.
- Submit to Duke Slurm **only when I explicitly ask**. Check what is already running and confirm the live scheduler limits and account. Give me the job IDs, any dependencies, and a clear status. Prior jobs and approvals apply to their respective runs.
- Keep the Mac simulator usable, including the ability to control the puck with the mouse. Give me exact copy-paste Terminal commands with the correct model filenames and the working Python interpreter.
- Tell me whether reported scores are screening, a final held-out evaluation, or a viewer observation. Include the opponent, the number of rallies or feeds, and the number of scoreless outcomes when relevant.

## Project history and why we are here

**Campaign 2.** The starting best policy was the `ppo-00` original-reward seed 402 checkpoint. It worked on the real table and in continuous simulation, despite training on first-contact episodes. The old reward paid +1 for contact, +0.20 for an opponentward return, up to +0.80 for alignment toward the goal center, and −1 for a miss. Seed 402 had no speed bonus. The held-out direct-launch suite included straight shots and banks. It recorded 588/600 contacts, with 210/210 very slow, 150/150 slow, 138/138 ordinary, and 90/102 fast contacts. There were 60/600 hard returns under Campaign 2’s **at least** 1.5 m/s definition and 65 first hits projected through the goal opening, including 34 on very slow feeds. A separate mixed suite gave 575/600 contacts and cleared the >95% guardrail.

| Campaign 2 held-out feed band | Contact | Returns at or above 1.5 m/s | Median forward speed on opponentward returns |
| --- | ---: | ---: | ---: |
| Very slow | 210/210 | 8/210 | 1.31 m/s |
| Slow | 150/150 | 31/150 | 1.37 m/s |
| Ordinary | 138/138 | 18/138 | 1.09 m/s |
| Fast | 90/102 | 3/102 | 0.91 m/s |

**The original Campaign 3 proposal.** We discussed comparing frozen seed 402 on direct puck launches (A, already measured) and on shots delivered by a scripted second mallet (B), then possibly fine-tuning on those feeds (C). Visual testing with a mouse-controlled mallet showed no obvious degradation, and the two-policy simulator looked viable. We chose full-rally self-play instead of running that planned A/B/C benchmark. That decision came from our viewer observations.

**Campaign 3 full rallies.** Training started from seed 402. The screening used 192 tasks with frozen opposition. The shortlist included tasks 047, 134, and 185. We discussed scored and conceded goals separately from stall and timeout counts. The first self-play round did not establish reliable improvement against frozen seed 402 on its own. Task 185 became the next starting point.

**Campaign 3.2 corner recovery.** We initialized the learner with Campaign 3 task 185 and trained solely against a frozen copy of 185. The 192-task sweep used eight PPO settings and 24 seeds per setting. Its baseline was Slurm job `14028468` and its screen was array `14028469`. The starts were 65% slow wide serves, 12.5% side-rail feeds, 12.5% end-rail feeds, and 10% stationary corner pucks. Corner and rail starts belonged to the learner’s half, with the left and right sides randomized. A moving feed started flush with one rail, had variation along the other coordinate, and traveled along the rail toward a back corner. End-rail feeds could start in front of the learner’s goal and drift sideways toward a corner. Speeds spanned slow through fast. Stationary starts used the two deepest reachable puck corners. An own goal still cost −10.

The Campaign 3.2 learner reward was +10 for a goal, −10 for conceding, up to +0.20 for aim, and zero flat contact bonus. Puck behind the mallet on its own half cost −0.10/s. The third nearest midfield incurred up to −0.10/s and deep own corners up to −0.50/s, including when retrieving the puck. A mallet movement of at least 10 mm reset its corner stall clock. The learner’s mallet incurred −0.50/s after one second of stall and a further −7 when the stall ended the rally at two seconds. A frozen opponent’s corner stall truncated the rally with no learner stall penalty. The learner’s preceding actions still counted in training. We tracked learner stalls as one metric, and a stationary puck could still be played. A goal or the 10-second cap also ended the rally. We favored fewer learner stalls while retaining the slow-shot guardrail. Campaign 3.2 task 133 became the preferred checkpoint because it handled corner recovery better in the viewer. Campaign 3.2 task 185 is another saved candidate. Distinguish it from the original Campaign 3 task 185.

## Campaign 4, the immediate predecessor

The shared objective is more attacking pressure through harder opponentward hits, while retaining the reliable contact and recovery learned earlier. **Both arms warm-start the actor from Campaign 3.2 task 133 with a fresh critic and optimizer.** Its checkpoint SHA-256 is `9b3138029645dba7712eded46ceb76741aa3f83e2b747c9d9bd0addd084f7fc1`. Both preserve the same eight observations and XY actions.

### Self-play arm

- Train against **frozen Campaign 3.2 task 133 only**. Balance the learner’s end and the serving end in evaluation.
- Use 0.16 m/s slow wide serves for all starts. A goal ends the rally and pays +10 to score or −10 to concede. A scoreless rally truncates at 15 seconds. We removed the previous corner, midfield, behind-mallet, and stall penalties, the stall endings, and the flat contact bonus.
- Each distinct learner hit can independently earn up to **+2 for goal alignment** and **+3 for forward speed**. Measure learner-relative outgoing `vy` on the first physics tick after contact. The speed bonus is zero through 1.5 m/s, rises linearly to its maximum at 4.0 m/s, and stays capped. Separate hits in the same rally can each earn the bonuses.
- Rank eligible models by net goals per rally versus frozen 133. Reward is logged alongside the match metrics.

### Fixed-episode arm

- One mallet receives simulated puck launches. It starts at rest with randomized X and defensive Y of 0.207645 m. The feed mix is 35% very slow (0.12–0.30 m/s), 25% slow (0.30–0.60 m/s), 23% ordinary (0.60–1.40 m/s), and 17% fast (1.40–6.00 m/s). The two slower bands start closer and go straight in. For ordinary and fast feeds use 40% direct, 30% left bank, and 30% right bank.
- End on first contact, on a miss when the puck passes behind the reachable workspace by more than the combined puck and mallet radii, or on an own goal. A wall bounce by itself leaves the episode active. Truncate slow and very-slow episodes at 5 seconds and ordinary and fast episodes at 3 seconds. Take one extra physics tick at contact to measure the outgoing velocity. The fixed arm explicitly honors the 5/3-second training limits.
- Reward only **aim up to +0.80** and **forward speed up to +1.50**, with the same linear 1.5–4.0 m/s ramp. Contact, misses, rejected commands, and timeouts add zero. The aim and speed terms are independent.
- Rank eligible checkpoints with a 50/50 score. Half is normalized goal differential `(net_goals_per_rally + 1) / 2` from the common Campaign 4 rally suite. Half is the fraction of all fixed feeds returned with outgoing forward `vy > 1.5` m/s. Checkpoint selection, continuation plateau checks, and final ranking use that score. Evaluation retains the same benchmark configuration as the self-play arm for direct comparison.

### Common Campaign 4 evaluation and stages

- Both arms require **strictly greater than 95% contact in each of the slow and very-slow bands**. Both report hard returns with a strict `> 1.5 m/s` threshold and all feeds in the denominator. This is separate from the full-rally goals.
- Screening uses **80 full rallies** per evaluation against frozen 133, **80 separate simulator feeds** for hard returns, and **24 feeds per slow-shot band** for the guardrail. Held-out final evaluation uses **480 rallies** and the existing **600-feed** suite, including 210 very-slow and 150 slow feeds. The rally schedule uses each seed in all four combinations of learner end and serving end. Screening rally seeds start at 95,020,000, and final rally seeds start at 95,090,000. The frozen task 133 baseline was 9–9 on screening rallies and 55–55 on held-out rallies, with hard returns of 5/80 and 43/600 respectively.
- Screening trains up to 262,144 learner steps and evaluates every 65,536. The implemented workflow is manifest, frozen baseline, screening, selection, continuation, final evaluation, and ranking. Continuation monitors a gain of .03 with patience of five evaluations. Confirm the stages actually run on Slurm before treating outputs as available.
- The wide-serve tournament-style benchmark and the slow-feed guardrail do not measure corner recovery directly. If I want Campaign 5 to assess retention of that skill, discuss a corner stress suite and whether it belongs in the main ranking.

### Campaign 4 reward weights and PPO settings for reference

The two Campaign 4 arms used these weights. Campaign 5 changes are open for discussion.

| Reward or penalty | Self-play | Fixed episode |
| --- | ---: | ---: |
| Actual goal scored | +10 | 0 |
| Actual goal conceded | −10 | 0 |
| Goal alignment | Up to +2 per distinct learner hit | Up to +0.80 on first contact |
| Outgoing forward speed | Up to +3 per distinct learner hit | Up to +1.50 on first contact |
| Flat contact or flat opponentward-return bonus | 0 | 0 |
| Behind-mallet, midfield, corner, and stall penalties | 0 | 0 |
| Separate first-contact miss or timeout penalty | 0 | 0 |

Both speed rewards start above 1.5 m/s and ramp linearly to their cap at 4.0 m/s.

Both arms used these eight PPO recipes. Recipe IDs are the zero-based values in `result.json`.

| Recipe | Learning rate | Gamma | Initial exploration std |
| ---: | ---: | ---: | ---: |
| 0 | 5e-5 | .995 | .12 |
| 1 | 5e-5 | .995 | .25 |
| 2 | 5e-5 | .999 | .12 |
| 3 | 5e-5 | .999 | .25 |
| 4 | 2e-4 | .995 | .12 |
| 5 | 2e-4 | .995 | .25 |
| 6 | 2e-4 | .999 | .12 |
| 7 | 2e-4 | .999 | .25 |

The task 133 checkpoint supplied the other PPO settings. Its actor has hidden sizes `[32, 32]`, with 2,048 rollout steps, 5 update epochs, minibatches of 32, GAE lambda `0.9636600917037358`, clipping epsilon `0.22705515413149296`, value-loss coefficient `0.5`, and maximum gradient norm `0.5`. The checkpoint is XY `interception_2d` interface v3 with frame skip 10. Campaign 4 loaded the actor and started a fresh critic and optimizer at the start of each screening branch.

### Bank-feed code to build on

`ShotSampler` in `src/decision_making/rl/shot_sampler.py` already launches direct, left-bank, and right-bank trajectories. It reflects the target across the relevant rail, starts before wall contact, and uses MuJoCo to verify the approach and wall hits. A left or right bank is verified by one hit on the matching straight rail before the puck crosses the defense line. The sampler also has multi-bank and corner categories. The Campaign 4 scenario-based setup supports direct and single-bank categories, with direct shots for the two slower bands. Inspect `hardware_scenarios.py` and `interception_2d_env.py` when deciding how to add bank speed and angle coverage. Reuse the existing sampler and physics checks where appropriate. The angle range, how early before the bounce to start, speed distribution, bank types, and share of direct practice remain open.

### Provisional Campaign 4 screening models saved on the Mac

These were selected from early screening, before the arrays finished. All three cleared the slow-shot guardrail. The rally scores are against frozen 133 under Campaign 4 rules. The hard-return column uses a **different** set of 80 fixed feeds.

| Checkpoint | Step | Goals scored | Conceded | Scoreless rallies | Net goals | Hard returns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen 133 | 262,144 from Campaign 3.2 | 9 | 9 | 62 | 0 | 5/80 |
| 10134 | 262,144 | 30 | 5 | 45 | +25 | 12/80 |
| 533 | **196,608** | 25 | 3 | 52 | +22 | 13/80 |
| 6909 | 262,144 | 21 | 0 | 59 | +21 | 11/80 |

Task 10134 (recipe 6) led that snapshot on goal differential, task 533 (recipe 5) had the most hard returns among these three, and task 6909 (recipe 5) conceded zero in its 80 rallies. Similar looking motion in the viewer prompted a check of the simulator wiring. On the Mac, all three produced different actions from frozen 133 on each of 100 sampled identical inputs per matchup. A 6909-vs-itself control produced identical actions. The correct policies stayed assigned to their colors when ends were swapped. This verifies the wiring. The 80-rally selections still need fresh head-to-head evidence for Campaign 5.

## Checkpoint paths and simulator

Each campaign's best model is in `models/campaign_N/`; the rest are in `models/other_runs/campaign_N/` (see [models/README.md](../../../models/README.md)). Both formats sit side by side. Use the PT files in MuJoCo. The NPZ files are equivalent actor exports for hardware. The Campaign 4 exports were checksum-verified and passed action parity checks.

| Model | Path relative to `models/` |
| --- | --- |
| Campaign 2 seed 401 | `other_runs/campaign_2/xy_campaign2_ppo00_original_reward_seed401.pt` |
| Campaign 2 seed 402 | `campaign_2/xy_campaign2_ppo00_original_reward_seed402.pt` |
| Campaign 3 task 047 | `other_runs/campaign_3/xy_selfplay_seed402_task047_step000196608.pt` |
| Campaign 3 task 134 | `other_runs/campaign_3/xy_selfplay_seed402_task134_step000065536.pt` |
| Campaign 3 task 185 | `other_runs/campaign_3/xy_selfplay_seed402_task185_step000262144.pt` |
| Frozen Campaign 3.2 task 133 | `other_runs/campaign_3.2/xy_selfplay185_task133_step000262144.pt` |
| Campaign 3.2 task 185 | `campaign_3/xy_selfplay185_task185_step000262144.pt` |
| Campaign 4 self-play task 10134 | `other_runs/campaign_4/self_play/xy_campaign4_selfplay_task10134_step000262144.pt` |
| Campaign 4 self-play task 533 | `campaign_4/xy_campaign4_selfplay_task533_step000196608.pt` |
| Campaign 4 self-play task 6909 | `other_runs/campaign_4/self_play/xy_campaign4_selfplay_task6909_step000262144.pt` |

The existing two-mallet MuJoCo table gives each policy the puck `x, y, vx, vy` and its own mallet `x, y, vx, vy`. The far side uses a 180° rotation around the table center, reversing both position axes and both velocity components. The same rotation maps that policy’s XY position targets back into world coordinates. Preserve this interface and mapping in the training loop and match evaluator.

- `--interactive` lets me click, drag, and release the puck. `--interactive_mallet` lets me hit the puck while dragging the opponent mallet and flick on release. **M** toggles mallet and puck control.
- `MODEL --self_play` runs the same checkpoint on both sides under Campaign 3.2 rules by default. The original syntax also accepts `--opponent MODEL_B`. With explicit `--self-play-rules campaign4` and no opponent path, the legacy `--self_play` mode uses frozen 133 as its opponent.
- `--self_play_opponent MODEL_A.pt MODEL_B.pt` defaults to Campaign 4 rules and uses the two specified checkpoints. Model A is teal and starts near. Model B is coral. **Tab** swaps ends, **N** starts another rally, and the mouse still controls the puck. Use `--self-play-rules campaign3.2` for the older corner-start and stall rules. The terminal prints `Loaded` and `Opponent` paths.
- The slow serve drifts forward toward a point wide of the goal. The underlying continuous two-mallet viewer has a conceding-side serve path. The current training-rules viewer resets from its selected campaign’s serve schedule. The manual two-mallet mode respawns the puck at rest in a random clear spot after a goal. Use unattended fixed seeds and automated resets for tournament results.

The original repo-local `.venv` hung because macOS had offloaded dependencies to iCloud. A fresh environment at `$HOME/Library/Application Support/ECE459/viewer-venv/bin/python` fixed startup. The actual Mac viewer rendered 90 frames of 10134 vs. frozen 133. If startup hangs again, check for `dataless` flags on project files and checkpoints, and use the local viewer environment. Example from any Mac Terminal directory:

```bash
cd "$HOME/Documents/Cool Projects/ECE459/src" && \
M="../models" && \
"$HOME/Library/Application Support/ECE459/viewer-venv/bin/python" -u \
  -m decision_making.visualization.view_policy --self_play_opponent \
  "$M/other_runs/campaign_4/self_play/xy_campaign4_selfplay_task10134_step000262144.pt" \
  "$M/other_runs/campaign_3.2/xy_selfplay185_task133_step000262144.pt"
```

On Windows (PowerShell), from `src/` with the project virtual environment active:

```powershell
python -u -m decision_making.visualization.view_policy --self_play_opponent ../models/other_runs/campaign_4/self_play/xy_campaign4_selfplay_task10134_step000262144.pt ../models/other_runs/campaign_3.2/xy_selfplay185_task133_step000262144.pt
```

## Duke Slurm and last verified status

This snapshot is from December 5, 2026. Query Slurm again for live status. Both arms were submitted under `jw1038` with explicit approval for the fixed arm to share that account. The cluster reported a maximum array size of **50,001** and an account association limit of **500 running jobs**. These limits can change. Size Campaign 5’s training and evaluation workload after we agree on the cycle, then verify the live limits and available resources. The Campaign 4 request was for the largest allowed array even if tasks had to queue.

| Arm | Baseline | Screening array | Last verified screening status |
| --- | --- | --- | --- |
| Self-play | `14043570`, completed | `14043571` | 20,966 complete, 498 running, 28,537 pending resources, zero failed |
| Fixed episode | `14071690`, pending priority | `14071691` | All 50,001 pending on successful baseline completion |

These job IDs cover the baseline and screening stages. At the last check, neither run had produced a shortlist, continuation results, or a final ranking.

Remote frozen run roots:

- `/usr/project/xtmp/jw1038/ECE459/campaign4_selfplay_20261204_01`
- `/usr/project/xtmp/jw1038/ECE459/campaign4_fixed_feed_20261205_01`

Each writes to its own `logs/` and `results/`. Screening outcomes are in `results/screen/task-NNN/result.json`. The `best.checkpoint` entry identifies the actual screened checkpoint to download. The chosen step can precede the last training step, as it did for task 533. Use `sacct -X -n -P -o JobID%80,State` for displayed array task IDs. `JobIDRaw` may return internal numeric job IDs. `squeue` compresses pending ranges, so a single line can represent thousands of tasks.

Authenticate from a local Mac terminal when needed:

```bash
ssh -MNf -S "$HOME/.ssh/ece459.sock" -o ControlPersist=1h jw1038@login.cs.duke.edu
```

Then the assistant can reuse the socket. Third-party VPN use coincided with connection trouble, and SSH worked again with it off. If Duo push times out, the prompt accepts a fresh Duo Mobile passcode. Duke CS OnDemand offers a browser shell for checking jobs. At the last key-only check, Duke rejected the two existing public keys. Recheck auth instead of assuming an old SSH session still exists. Keep each new run in its own remote directory so a deployment cannot change in-flight code.

## Campaign 5 discussion to start the new chat

Start with a brief restatement of the proposed cycle and the Campaign 4 self-play reward weights, then ask me the first few consequential questions in chat. Work through the remaining decisions in later turns.

- **First checkpoint.** Should we wait for Campaign 4’s held-out results, or start with one of the available checkpoints based on fresh head-to-head evidence? “Current best” is a role in the cycle. We haven’t selected an initial Campaign 5 checkpoint.
- **Five-goal gate.** Agree on how many rallies, which starts and match rules, whether the margin must hold on a fresh confirmation suite, and how to handle ties or scoreless rallies. Confirm which reference the bank-fine-tuned copy has to beat. For example, we could compare to the frozen model from the start of that cycle, the accepted post-self-play checkpoint going into the bank phase, or both. Also agree on the minimum margin for bank-phase promotion and the fallback checkpoint when it fails.
- **Self-play tuning.** Decide how to vary the previous +10/−10 goal, +2 aim and +3 speed weights, which PPO recipes to use, whether each phase carries over only the actor or its training state, and how much training to allow before deciding that progress has stalled.
- **Bank practice and retention.** Decide which sides, angles, speeds and launch positions to cover, how much direct practice to keep, and whether to include multi-bank feeds. Define what counts as saving a bank and how to measure progress by side, angle and speed band. Discuss the direct-shot and slow-shot guardrails, corner-recovery stress checks, and full-match scoring. The Campaign 4 fixed-feed 50/50 ranking is a reference from the previous experiment. Decide Campaign 5’s promotion criteria explicitly.
- **Defense specialist.** Decide which version of the current best to copy, what opponents and starts make for useful defensive training, which reward terms to use, and how to rank the resulting defenders by their goals conceded against useful scoring policies. Discuss whether to track how it handles direct shots, banks, and corners, and how to distinguish reliable defense from one that only waits out the clock. I’m willing to trade away attacking ability for this role.
- **Verification and records.** Once we agree on implementation, use fresh paired seeds and balanced table ends and serve ends for head-to-head evaluation. Record the checkpoint and hash used as learner initialization, frozen reference, promoted winner, and rollback target at each phase. Keep phase-specific results so later tournament training can reuse the accepted main models and the defense specialist. For a later frozen tournament, round robin, ranking by wins or goal differential, and a separate corner suite were discussion ideas.

Useful starting files are [Campaign 4 training notes](../campaign4/README.md), [the shared trainer and evaluation code](../../../src/decision_making/rl/train_self_play.py), [rally environments](../../../src/decision_making/rl/self_play_env.py), [the two-mallet table and side mapping](../../../src/decision_making/rl/two_mallet_table.py), [the bank sampler](../../../src/decision_making/rl/shot_sampler.py), [the fixed-feed scenarios](../../../src/decision_making/rl/hardware_scenarios.py), [the viewer guide](../../../src/decision_making/visualization/README.md), [the viewer entry point](../../../src/decision_making/visualization/view_policy.py), [the Slurm launcher](../../../src/decision_making/cluster/self_play.sbatch), and [the policy exporter](../../../src/decision_making/hardware/export_policy.py). Keep the first response at the discussion stage.

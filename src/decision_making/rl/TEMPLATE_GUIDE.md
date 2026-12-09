# Fill-in PPO templates

These files began as fill-in templates and are now implemented, including training,
evaluation, and checkpoint helpers. The outline below describes their ownership,
interfaces, and original implementation order. See the RL README for CPU, MPS,
CUDA, and resume commands.

Suggested order:

1. **networks.py** — your homework's `NeuralNet` becomes `ActorCritic`.
   Check single-observation and batched output shapes.
2. **ppo_agent.py: action_select, predict, value** — replace epsilon-greedy
   with Gaussian sampling and tanh. Evaluation uses tanh of the mean.
3. **rollout_buffer.py** — implement storage and backward GAE. Check a terminal
   transition, timeout, rollout cutoff, and two episodes in one buffer by hand.
4. **ppo_agent.py: update** — implement minibatch policy/value losses and Adam.
   Confirm old statistics and targets remain fixed during all update epochs.
5. **train_ppo.py** — construct environments, collect experience, update and log.
6. **evaluate.py**, checkpoint methods — compare saved iterations fairly.

Configs are example starting points, not tuned hyperparameters. Their schema is
shared: environment + environment_kwargs, network, ppo, and training sections.
Use `make_env()` for construction in both training and evaluation.
All environments share eight sensor observations: scaled for 1D and SI units
for XY. Interception retains interface version 3; return uses version 4 with
four appended goal-event/score features (12 inputs). Match also has 12 inputs.
See OBSERVATION_AUDIT.md. If you introduce observation normalization, apply it consistently during
collection/evaluation and checkpoint its state. Begin with 1D.

Training-state flow:

```text
train_ppo: observation
    -> PPOAgent.action_select -> ActionSample
    -> environment.step -> transition
    -> PPOAgent.store_transition -> RolloutBuffer
    -> RolloutBuffer.compute_advantages
    -> PPOAgent.update: shuffled RolloutBatch objects -> ActorCritic -> losses
    -> evaluate / log / save checkpoint
```

`collect_rollout()` should return:
`(observation, running_episode_return, running_episode_length, completed_episodes)`.
Each completed-episode entry can contain return, length, success and outcome.
The caller increments environment_steps by the number actually collected.
An unfinished episode continues into the next rollout.

Once filled in, launch from `src/` (same on macOS and Windows):

```sh
python -m decision_making.rl.train_ppo --config decision_making/rl/configs/interception_1d.json
python -m decision_making.rl.evaluate decision_making/runs/RUN_NAME/checkpoints/best.pt
```

The two-mallet environment is not
included in training configs: it needs an opponent-policy adapter/self-play loop,
not a single PPO policy trained on robot reward controlling all four actions.

Run artifacts (create when training actually starts; local run output, not in git):

```text
decision_making/runs/TIMESTAMP_TASK_SEED/
    config.json             # Resolved configuration, including env defaults
    metadata.json           # Source revision/interface/library versions
    source.patch            # Relevant uncommitted changes, if present
    metrics.csv             # Step/update counts, losses, returns, evaluation
    checkpoints/
        latest.pt           # Resume recent progress
        best.pt             # Best held-out evaluation success rate
        step_000100000.pt    # Occasional historical snapshot
```

A new seed/configuration is a new run. A checkpoint is a snapshot within a run.
Save after updates with an empty buffer; document that resume resets episodes
unless you additionally serialize environment/controller state. A config file
must capture actual resolved settings, not just overrides: XML geometry/motion
settings and observation/action preprocessing are part of the experiment too.
Run folders and checkpoints are created only when training is invoked.

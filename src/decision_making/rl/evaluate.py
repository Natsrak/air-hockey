# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Exercise 5: evaluate checkpoints without modifying their training state."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence
import numpy as np


def evaluation_context(config):
    """Frozen task and explicit schedule, shared by campaign and PPO evaluation."""
    from decision_making.cluster.pool import schedule
    suite = dict(seed_start=config['training']['evaluation_seed_start'],
                 episodes=config['training']['evaluation_episodes'])
    return dict(interface_version=config['interface_version'], environment=config['environment'],
                observation_schema=config.get('observation_schema'),
                environment_kwargs=config['environment_kwargs'], schedule=schedule(suite, config))


def load_agent(checkpoint_path: Path, device: str = 'cpu'):
    """Load a trusted checkpoint for inference without restoring training RNGs."""
    import torch
    from .ppo_agent import PPOAgent
    from .train_ppo import _resolve_config, make_env, validate_device

    device = str(validate_device(device))
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    # Only format-1 checkpoints are supported.
    if checkpoint.get('format_version') != 1:
        raise ValueError('Unsupported checkpoint format')
    config = _resolve_config(checkpoint['config'], checkpoint=True)
    env = make_env(config)
    try:
        agent = PPOAgent(env.observation_space.shape[0], env.action_space.shape[0],
                         config, device=device)
    finally:
        env.close()
    agent.network.load_state_dict(checkpoint['agent']['network'])
    agent.network.eval()
    return agent, config


def _episode(agent, env, seed, options, callback=None):
    """Play one deterministic episode; return its total reward, length, end flags and info."""
    observation, _ = env.reset(seed=int(seed), options=options)
    total, length = 0., 0
    requested_times, accepted_times = [], []
    # Step the policy until the episode ends.
    while True:
        # Let the caller record each observation.
        if callback is not None:
            callback(observation.copy())
        action = agent.predict(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        # Timed-action modes also log requested and accepted arrival times.
        if getattr(env, 'action_mode', None) == 'xy_velocity_time':
            lo, hi = env.arrival_time_range_s
            duration = float(lo + (np.clip(action[4], -1., 1.)+1)*.5*(hi-lo))
            requested_times.append(duration)
            # Count the arrival time only if the planner accepted the move.
            if info.get('command_accepted', False):
                accepted_times.append(duration)
        total += float(reward)
        length += 1
        # Return the finished episode, with arrival times if any.
        if terminated or truncated:
            # Attach arrival times when the mode produced them.
            if requested_times:
                info['requested_durations_s'] = requested_times
                info['accepted_durations_s'] = accepted_times
            return total, length, terminated, truncated, info


def _initialize_evaluator(config, weights):
    """Build the per-process env and agent for parallel evaluation."""
    global _evaluation_agent, _evaluation_env
    import atexit
    import torch
    from .train_ppo import make_env
    from .ppo_agent import PPOAgent
    torch.set_num_threads(1)
    _evaluation_env = make_env(config)
    atexit.register(_evaluation_env.close)
    _evaluation_agent = PPOAgent(_evaluation_env.observation_space.shape[0],
                                 _evaluation_env.action_space.shape[0], config)
    _evaluation_agent.network.load_state_dict({k: torch.from_numpy(v) for k,v in weights.items()})
    _evaluation_agent.network.eval()


def _evaluate_job(job):
    """Evaluate one seed in a worker process."""
    seed, options, capture = job
    observations = []
    result = _episode(_evaluation_agent, _evaluation_env, seed, options,
                      observations.append if capture else None)
    return result, observations



def duration_metrics(requested, accepted):
    """Summarize requested and accepted arrival times as count and percentiles."""
    result = {}
    # Same summary for requested and accepted times.
    for label, values in (('requested', requested), ('accepted', accepted)):
        result[label + '_duration_count'] = len(values)
        # Percentiles only when there are samples.
        if values:
            # Min, median, 95th percentile and max.
            for name, percentile in (('min', 0), ('p50', 50), ('p95', 95), ('max', 100)):
                result[label + '_duration_' + name + '_s'] = float(np.percentile(values, percentile))
    return result


def evaluate(agent, env, seeds: Sequence[int], *, reset_options=None,
             episode_records=None, observation_callback=None, options_schedule=None) -> dict[str, float]:
    """Measure deterministic actions on fixed seeds, without buffer writes."""
    from .match_2d_env import INCOMING_REWARD_TOTALS, incoming_shot_metrics
    from .interception_2d_env import FIRST_CONTACT_FIELDS, FIRST_CONTACT_SPEED_FIELDS, first_contact_metrics
    # Need at least one seed.
    if len(seeds) == 0:
        raise ValueError('At least one evaluation seed is required')
    returns, lengths, successes, timeouts = [], [], [], []
    shots = []
    return_results = []
    match_results = []
    movement_results = []
    scenario_results = []
    first_contacts = []
    patricks_results = []
    from .patricks_env import PatricksEnv
    patricks = isinstance(env, PatricksEnv)
    command_count = rejected_commands = 0
    requested_times, accepted_times = [], []
    was_training = agent.network.training
    agent.network.eval()
    incoming_match = hasattr(env, 'opponent_motion') and getattr(env, 'shot_sampler', None) is not None
    # patricks_env evaluates on its fixed feed schedule.
    if patricks and reset_options is None and options_schedule is None:
        from .patricks_env import schedule
        options_schedule = schedule(len(seeds))
    # Scenario-mixture envs evaluate on a stratified scenario schedule.
    if getattr(env, 'scenario_mixture', None) is not None and reset_options is None and options_schedule is None:
        from .hardware_scenarios import scenario_schedule
        options_schedule = scenario_schedule(env.scenario_mixture, len(seeds),
                                             env.shot_sampler.mixture if env.shot_sampler else None)
    # Match envs: recorded shots, incoming-shot schedule, or alternating serves.
    if hasattr(env, 'opponent_motion') and reset_options is None and options_schedule is None:
        # Replay recorded shots when the env has them.
        if getattr(env, 'recorded_shots', None):
            from .recorded_shots import evaluation_options
            options_schedule = evaluation_options(env.recorded_shots, len(seeds))
        elif incoming_match:
            from decision_making.cluster.pool import schedule
            config = dict(environment='match_2d',
                          environment_kwargs=dict(incoming_shots=dict(mixture=env.shot_sampler.mixture)))
            options_schedule = [dict(shot_type=row['shot_type']) for row in
                                schedule(dict(seed_start=int(seeds[0]), episodes=len(seeds)), config)]
        else:
            options_schedule = [dict(server='robot' if i % 2 == 0 else 'opponent') for i in range(len(seeds))]
    results = None
    workers = getattr(env, 'training_config', {}).get('execution', {}).get('evaluation_workers', 1)
    # Evaluate episodes in parallel worker processes when configured.
    if workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        import copy
        config = copy.deepcopy(env.training_config)
        # Pool evaluation uses common environment settings but candidate-specific networks.
        config['network']['hidden_sizes'] = [layer.out_features for layer in agent.network.actor if hasattr(layer, 'out_features')][:-1]
        weights = {k: v.detach().cpu().numpy().copy() for k, v in agent.network.state_dict().items()}
        jobs = [(int(seed), options_schedule[i] if options_schedule is not None else reset_options, observation_callback is not None)
                for i, seed in enumerate(seeds)]
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=mp.get_context('spawn'),
                                 initializer=_initialize_evaluator, initargs=(config, weights)) as pool:
            results = list(pool.map(_evaluate_job, jobs))
    try:
        # Gather every episode's result and per-episode records.
        for index, seed in enumerate(seeds):
            options = options_schedule[index] if options_schedule is not None else reset_options
            # Use the parallel result, or play the episode here.
            if results is not None:
                result, observations = results[index]
                # Replay captured observations to the caller.
                if observation_callback is not None:
                    # Forward each captured observation.
                    for observation in observations:
                        observation_callback(observation)
            else:
                result = _episode(agent, env, seed, options, observation_callback)
            total, length, terminated, truncated, info = result
            requested_times.extend(info.get('requested_durations_s', []))
            accepted_times.extend(info.get('accepted_durations_s', []))
            command_count += info.get('command_count', 0)
            rejected_commands += info.get('rejected_commands', 0)
            # Matches report match outcomes.
            if 'elapsed_seconds' in info:
                match_results.append(info)
            # Movement-tracking envs report path and contact stats.
            if 'path_length_m' in info:
                movement_results.append(info)
            returns.append(total)
            lengths.append(length)
            successes.append(bool(info.get('is_success', False)))
            shots.extend(info.get('shot_results', []))
            # Hit-shaping envs record each episode's first contact.
            if getattr(env, 'first_contact_shaping', None) is not None:
                first_contacts.append(info['shot_results'][0] if info['shot_results'] else {})
            # Return-drill episodes report contacts and returns.
            if 'successful_return' in info:
                return_results.append(info)
            timeouts.append(bool(truncated and not terminated))
            # Scenario feeds are grouped by scenario label.
            if 'scenario' in info.get('shot', {}):
                scenario_results.append(dict(info, episode_return=total,
                    timeout=bool(truncated and not terminated and 'elapsed_seconds' not in info)))
            # patricks_env keeps its own per-episode fields.
            if patricks:
                from .patricks_env import EPISODE_FIELDS
                patricks_results.append(dict(
                    info['shot'], **{key: info[key] for key in EPISODE_FIELDS},
                    goals_scored=info['goals_scored'], goals_conceded=info['goals_conceded'],
                    successful_return=info['successful_return'], episode_return=total,
                    length=length, timeout=bool(truncated),
                    command_count=info['command_count'], rejected_commands=info['rejected_commands']))
            # Write a per-episode record when the caller asks for one.
            if episode_records is not None:
                episode_records.append(dict(
                    seed=int(seed), shot_type=(options or {}).get('shot_type',
                        info.get('shot', {}).get('shot_type', 'unknown')),
                    episode_return=total, length=length,
                    success=bool(info.get('is_success', False)),
                    goals_scored=int(info.get('goals_scored', 0)),
                    goals_conceded=int(info.get('goals_conceded', 0)),
                    contacted=bool(info.get('contacted', info.get('is_success', False))),
                    successful_return=bool(info.get('successful_return', False)),
                    timeout=bool(truncated and not terminated and 'elapsed_seconds' not in info)))
                # Match episodes add outcome, serve and score difference.
                if 'elapsed_seconds' in info:
                    episode_records[-1].update(outcome=info['outcome'],
                        initial_server=info['initial_server'], initial_serve_position=info['initial_serve_position'],
                        score_difference=info['goals_scored']-info['goals_conceded'])
                    # Copy any movement and reward totals the match reports.
                    for key in ('command_count', 'rejected_commands', 'rejection_reasons',
                                'path_length_m', 'stationary_seconds', 'contact_count',
                                'goal_reward_total', 'rejection_penalty_total', 'elapsed_seconds'):
                        # Only keys present in info.
                        if key in info:
                            episode_records[-1][key] = info[key]
                # Back-wall drills record their outcome.
                if getattr(env, 'back_wall_drill', False):
                    episode_records[-1]['outcome'] = info['outcome']
                # Record refire counts when the env tracks them.
                if 'refire_count' in info:
                    episode_records[-1]['refire_count'] = info['refire_count']
                # Aimed-shot drills add aim fields.
                if 'aimed_shot' in info:
                    from .return_2d_env import AIM_EPISODE_FIELDS
                    episode_records[-1].update({key: info[key] for key in AIM_EPISODE_FIELDS})
                # Add first-contact fields when hit shaping is on.
                if first_contacts:
                    episode_records[-1].update({key: first_contacts[-1].get(key, default)
                        for key, default in zip(FIRST_CONTACT_FIELDS, (False, False, None, 0.))})
                    episode_records[-1].update({key: first_contacts[-1].get(key)
                                                for key in FIRST_CONTACT_SPEED_FIELDS})
                # Copy any movement, reward and rejection totals present.
                for key in ('path_length_m', 'stationary_seconds', 'contact_count',
                            'task_reward_total', 'rejection_penalty_total', 'command_count',
                            'rejected_commands', 'rejection_reasons', *INCOMING_REWARD_TOTALS):
                    # Only keys present in info.
                    if key in info:
                        episode_records[-1][key] = info[key]
                # Tag recorded-shot episodes with their shot ID.
                if 'recorded_shot_id' in info:
                    episode_records[-1]['recorded_shot_id'] = info['recorded_shot_id']
                # Incoming-shot matches record launch speed and shot results.
                if incoming_match:
                    episode_records[-1].update(launch_speed=info['shot']['launch_speed'],
                                               incoming_shots=info['shot_results'])
                # Add arrival-time summaries for timed-action episodes.
                if 'requested_durations_s' in info:
                    episode_records[-1].update(duration_metrics(info['requested_durations_s'], info['accepted_durations_s']))
                # Scenario episodes include the scenario fields.
                if 'scenario' in info.get('shot', {}):
                    episode_records[-1].update(info['shot'])
                    episode_records[-1].update({k: info[k] for k in (
                        'contact_count', 'command_count', 'rejected_commands',
                        'clearance_time', 'incoming_speed')})
                # patricks_env episodes include its summary row.
                if patricks:
                    episode_records[-1].update(patricks_results[-1])
    finally:
        agent.network.train(was_training)
    count = len(seeds)
    metrics = {'success_rate': sum(successes) / count,
            'mean_return': sum(returns) / count,
            'mean_length': sum(lengths) / count,
            'timeout_rate': sum(timeouts) / count}
    # Arrival-time stats for timed-action modes.
    if requested_times:
        metrics.update(duration_metrics(requested_times, accepted_times))
    # Planner rejection rate when commands were sent.
    if command_count:
        metrics['command_rejection_rate'] = rejected_commands/command_count
    # Continuous play scores per shot rather than per episode.
    if getattr(env, 'continuous', False):
        # A scheduled episode horizon is not a shot timeout. Unfinished shots
        # at that horizon are excluded; completed shot counts are reported.
        metrics['success_rate'] = sum(s['outcome'] == 'contact' for s in shots)/max(1, len(shots))
        metrics['timeout_rate'] = sum(s['outcome'] == 'timeout' for s in shots)/max(1, len(shots))
    metrics['evaluated_shots'] = len(shots)
    # Summarize first-contact hit quality.
    if first_contacts:
        metrics.update(first_contact_metrics(first_contacts), contact_rate=metrics['success_rate'])
    # Return-drill contact, return and goal rates.
    if return_results:
        metrics.update(
            contact_rate=sum(r['contacted'] for r in return_results) / count,
            successful_return_rate=sum(r['successful_return'] for r in return_results) / count,
            goals_scored=sum(r['goals_scored'] for r in return_results),
            goals_conceded=sum(r['goals_conceded'] for r in return_results),
            goal_scored_rate=sum(r['goals_scored'] for r in return_results) / count,
            goal_conceded_rate=sum(r['goals_conceded'] for r in return_results) / count,
        )
        # Aimed-shot drills add aim metrics.
        if 'aimed_shot' in return_results[0]:
            from .return_2d_env import aim_metrics
            metrics.update(aim_metrics(return_results))
        # Refire drills add refire metrics.
        if 'refire_count' in return_results[0]:
            from .return_2d_env import refire_metrics
            metrics.update(refire_metrics(return_results))
    # Match win/loss/draw rates and goal stats.
    if match_results:
        metrics.update({name + '_rate': sum(r['outcome'] == name for r in match_results) / count
                        for name in ('win', 'loss', 'draw')})
        metrics.update(scoreless_draw_rate=sum(r['goals_scored'] == 0 and r['goals_conceded'] == 0 for r in match_results)/count,
                       goal_scored_rate=sum(r['goals_scored'] for r in match_results)/count,
                       goal_conceded_rate=sum(r['goals_conceded'] for r in match_results)/count,
                       goals_scored=sum(r['goals_scored'] for r in match_results),
                       goals_conceded=sum(r['goals_conceded'] for r in match_results),
                       mean_score_difference=sum(r['goals_scored'] - r['goals_conceded']
                                                 for r in match_results) / count,
                       timeout_rate=0.)
        # Average any per-match totals every match reports.
        for key in ('path_length_m', 'stationary_seconds', 'contact_count', 'goal_reward_total',
                    'rejection_penalty_total', *INCOMING_REWARD_TOTALS):
            # Only keys every match reported.
            if all(key in r for r in match_results):
                metrics['mean_'+key] = float(np.mean([r[key] for r in match_results]))
    # Average movement stats for movement-tracking envs.
    for key in ('path_length_m', 'stationary_seconds', 'contact_count', 'task_reward_total', 'rejection_penalty_total'):
        # Only keys every episode reported.
        if movement_results and all(key in r for r in movement_results):
            metrics['mean_'+key] = float(np.mean([r[key] for r in movement_results]))
    # Per-shot-type success rates (patricks_env reports its own).
    for category in sorted({s['shot_type'] for s in shots} if not patricks else ()):
        group = [s for s in shots if s['shot_type'] == category]
        metrics[f'{category}_success_rate'] = sum(
            s.get('is_success', s['outcome'] == 'contact') for s in group)/len(group)
        metrics[f'{category}_shots'] = len(group)
    # Incoming-shot match metrics.
    if incoming_match:
        metrics.update(incoming_shot_metrics(shots))
    # Per-scenario success, return and rejection rates.
    for label in sorted({r['shot']['scenario'] for r in scenario_results}):
        group = [r for r in scenario_results if r['shot']['scenario'] == label]
        metrics[f'{label}_scenario_success_rate'] = float(np.mean([r['is_success'] for r in group]))
        metrics[f'{label}_scenario_mean_return'] = float(np.mean([r['episode_return'] for r in group]))
        metrics[f'{label}_scenario_command_rejection_rate'] = sum(r['rejected_commands'] for r in group)/max(1, sum(r['command_count'] for r in group))
    # patricks_env summary and per-feed metrics.
    if patricks_results:
        from .patricks_env import GROUP_FIELDS, METRIC_FIELDS, by_feed, summarize
        summary = summarize(patricks_results)
        metrics.update({key: summary[key] for key in METRIC_FIELDS})
        metrics['command_rejection_rate'] = summary['command_rejection_rate']
        # Per-feed breakdown.
        for feed, values in by_feed(patricks_results).items():
            metrics.update({f'{feed}_{key}': values[key] for key in GROUP_FIELDS})
    return metrics


def main() -> None:
    """Evaluate a checkpoint on consecutive seeds and print the metrics."""
    import argparse
    from .patricks_env import FEEDS
    from .train_ppo import make_env
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--seed-start', type=int, default=10000)
    parser.add_argument('--device', default='cpu', help='cpu, mps, or cuda:0')
    parser.add_argument('--shot-type', choices=(*FEEDS, 'multi_bank', 'corner'))
    args = parser.parse_args()
    agent, config = load_agent(args.checkpoint, device=args.device)
    reset_options = None
    # Restrict evaluation to one shot type if requested.
    if args.shot_type and config['environment'] == 'patricks_env':
        # patricks_env only accepts its own feed names.
        if args.shot_type not in FEEDS:
            parser.error('Unsupported patricks_env feed')
        reset_options = {'feed': args.shot_type}
    elif args.shot_type:
        config['environment_kwargs']['shot_mixture'] = {args.shot_type: 1.}
    env = make_env(config)
    try:
        print(evaluate(agent, env, range(args.seed_start, args.seed_start+args.episodes),
                       reset_options=reset_options))
    finally:
        env.close()


# Run as a script.
if __name__ == '__main__':
    main()


# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Common-suite evaluation and empirical near-optimal policy pool selection."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .experiments import checksum, digest, read, write


def schedule(suite, config=None):
    """Expand a seed suite into per-episode options (seed, shot type, server or scenario) for the env."""
    count, start = suite['episodes'], suite['seed_start']
    # Seed range must be a positive count from a non-negative start
    if type(count) is not int or count < 1 or type(start) is not int or start < 0:
        raise ValueError('Invalid evaluation seed range')
    # patricks_env has its own feed schedule
    if (config or {}).get('environment') == 'patricks_env':
        from decision_making.rl.patricks_env import schedule as patricks_schedule
        return [dict(seed=start+i, **options) for i, options in enumerate(patricks_schedule(count))]
    # Matches: recorded shots, an incoming-shot mixture, or alternating serves
    if (config or {}).get('environment') == 'match_2d':
        settings = config.get('environment_kwargs', {})
        # Replay recorded human shots
        if settings.get('recorded_episodes'):
            from decision_making.rl.recorded_shots import evaluation_options, read_episodes
            return [dict(seed=start+i, **options) for i, options in enumerate(
                evaluation_options(read_episodes(settings['recorded_episodes']), count))]
        incoming = settings.get('incoming_shots')
        # Split episodes across shot kinds by mixture weight, largest remainders first
        if incoming:
            mixture = incoming['mixture']
            kinds = sorted(mixture)
            weights = np.array([mixture[kind] for kind in kinds], dtype=float)
            expected = count * weights / weights.sum()
            counts = np.floor(expected).astype(int)
            order = np.argsort(-(expected - counts), kind='stable')
            counts[order[:count - sum(counts)]] += 1
            shots = np.repeat(kinds, counts)
            np.random.default_rng(start).shuffle(shots)
            return [dict(seed=start+i, shot_type=str(shot)) for i, shot in enumerate(shots)]
        return [dict(seed=start+i, server='robot' if i % 2 == 0 else 'opponent') for i in range(count)]
    kw = (config or {}).get('environment_kwargs', {})
    # Hardware-scenario envs use their scenario mixture
    if kw.get('scenario_mixture') is not None:
        from decision_making.rl.hardware_scenarios import scenario_schedule
        return [dict(seed=start+i, **options) for i, options in enumerate(
            scenario_schedule(kw['scenario_mixture'], count, kw.get('shot_mixture')))]
    kinds = ('direct', 'left_bank', 'right_bank')
    weights = np.array([.4, .3, .3])
    counts = np.floor(weights * count).astype(int)
    # Hand leftover episodes to the shot kinds with the largest remainders
    for index in np.argsort(-(weights * count - counts), kind='stable')[:count-sum(counts)]:
        counts[index] += 1
    shots = [kind for kind, n in zip(kinds, counts) for _ in range(n)]
    # Stable interleaving, independent of the candidate and its training RNG.
    np.random.default_rng(0).shuffle(shots)
    return [dict(seed=start+i, shot_type=kind) for i, kind in enumerate(shots)]


def aggregate(records):
    """Average episode records into rates and means, adding metrics each env type records."""
    from decision_making.rl.match_2d_env import INCOMING_REWARD_TOTALS, incoming_shot_metrics
    def mean(key):
        """Mean of one record field."""
        return float(np.mean([r[key] for r in records]))
    result = dict(mean_return=mean('episode_return'), success_rate=mean('success'),
                goal_scored_rate=mean('goals_scored'), goal_conceded_rate=mean('goals_conceded'),
                timeout_rate=mean('timeout'), contact_rate=mean('contacted'),
                successful_return_rate=mean('successful_return'), mean_length=mean('length'))
    # Matches report win/loss/draw; drills report back-wall finishes
    if 'initial_server' in records[0]:
        result.update({kind+'_rate': float(np.mean([r['outcome'] == kind for r in records]))
                       for kind in ('win', 'loss', 'draw')})
        result.update(mean_score_difference=mean('score_difference'), timeout_rate=0.)
        # Share of planner commands the gantry rejected
        if all('command_count' in r for r in records):
            result['command_rejection_rate'] = sum(r['rejected_commands'] for r in records)/max(1, sum(r['command_count'] for r in records))
        # Average whichever motion counters every match recorded
        for key in ('path_length_m', 'stationary_seconds', 'contact_count', 'goal_reward_total', 'rejection_penalty_total'):
            if all(key in r for r in records):  # only if every record has it
                result['mean_'+key] = mean(key)
    elif 'outcome' in records[0]:
        result['opponent_back_wall_rate'] = float(np.mean([
            row['outcome'] == 'opponent_back_wall' for row in records]))
    # Return drills add aim metrics
    if 'aimed_shot' in records[0]:
        from decision_making.rl.return_2d_env import aim_metrics
        result.update(aim_metrics(records))
    # Interception records add first-contact metrics
    if 'opponentward_hit' in records[0]:
        from decision_making.rl.interception_2d_env import first_contact_metrics
        result.update(first_contact_metrics(records))
    # Return drills with refires add refire metrics
    if 'refire_count' in records[0]:
        from decision_making.rl.return_2d_env import refire_metrics
        result.update(refire_metrics(records))
    # Hardware scenarios add contact, rejection and timing means
    if 'scenario' in records[0]:
        result.update(mean_contact_count=mean('contact_count'),
                      command_rejection_rate=sum(r['rejected_commands'] for r in records)/max(1, sum(r['command_count'] for r in records)))
        # Average timing and speed values over episodes that recorded them
        for key in ('clearance_time', 'incoming_speed', 'launch_speed'):
            values = [r[key] for r in records if r.get(key) is not None]
            result['mean_'+key] = float(np.mean(values)) if values else None
        result['incoming_region_reached_rate'] = float(np.mean([r.get('incoming_speed') is not None for r in records]))
    # Average motion and reward counters every record has
    for key in ('path_length_m', 'stationary_seconds', 'contact_count', 'task_reward_total',
                'rejection_penalty_total', *INCOMING_REWARD_TOTALS):
        if all(key in r for r in records):  # only if every record has it
            result['mean_'+key] = mean(key)
    # Overall share of planner commands rejected
    if all('command_count' in r for r in records):
        result['command_rejection_rate'] = sum(r['rejected_commands'] for r in records)/max(1, sum(r['command_count'] for r in records))
    # Total rejections by planner reason
    if any('rejection_reasons' in r for r in records):
        reasons = {}
        for record in records:  # sum each episode's counts
            for reason, count in record.get('rejection_reasons', {}).items():
                reasons[reason] = reasons.get(reason, 0) + count
        result['rejection_reasons'] = reasons
    result.update(incoming_shot_metrics(shot for row in records for shot in row.get('incoming_shots', ())))
    return result


def summarize(records, bootstrap_samples=1000):
    """Aggregate records overall and per group, with stratified bootstrap 95% intervals."""
    result = aggregate(records)
    # Matches: break down by which side served first
    if 'initial_server' in records[0]:
        result['by_initial_server'] = {server: aggregate([r for r in records if r['initial_server'] == server])
                                       for server in sorted({r['initial_server'] for r in records})}
    # Matches: share ending 0-0
    if 'initial_server' in records[0]:
        result['scoreless_draw_rate'] = float(np.mean([r['goals_scored'] == 0 and r['goals_conceded'] == 0 for r in records]))
    result['by_shot'] = {kind: aggregate([r for r in records if r['shot_type'] == kind])
                         for kind in sorted({r['shot_type'] for r in records})}
    possession = [r for r in records if r.get('possession_mode')]
    # Possession drills: break down by stationary or drifting puck
    if possession:
        result['by_possession_mode'] = {kind: aggregate([r for r in possession if r['possession_mode'] == kind])
                                        for kind in sorted({r['possession_mode'] for r in possession})}
    # Hardware scenarios: break down by scenario and fast-shot band
    if 'scenario' in records[0]:
        result['by_scenario'] = {kind: aggregate([r for r in records if r['scenario'] == kind])
                                 for kind in sorted({r['scenario'] for r in records})}
        result['by_fast_band'] = {str(band): aggregate([r for r in records if r.get('fast_band') == band])
                                  for band in sorted({r['fast_band'] for r in records if r.get('fast_band') is not None})}
    # Stratified resampling retains the explicit shot-mixture proportions.
    rng = np.random.default_rng(0)
    strata = lambda r: (r.get('initial_server'), r.get('scenario'), r.get('fast_band'), r['shot_type'])
    groups = [[r for r in records if strata(r) == key] for key in dict.fromkeys(map(strata, records))]
    keys = dict(mean_return='episode_return', success_rate='success',
                goal_conceded_rate='goals_conceded')
    # Bootstrap the extra metrics this env type records
    if 'opponentward_hit' in records[0]:
        keys.update(contact_rate='contacted', opponentward_hit_rate='opponentward_hit',
                    projected_goal_mouth_hit_rate='projected_goal_mouth_hit')
    if 'initial_server' in records[0]:  # match metrics
        keys.update(win_rate='success', mean_score_difference='score_difference')
    intervals = {}
    # One interval per metric
    for metric, key in keys.items():
        draws = np.zeros(bootstrap_samples)
        for group in groups:  # resample within each stratum
            values = np.array([r[key] for r in group], dtype=float)
            draws += values[rng.integers(len(group), size=(bootstrap_samples, len(group)))].sum(axis=1)
        intervals[metric] = np.quantile(draws / len(records), [.025, .975]).tolist()
    result['bootstrap_95_percent_intervals'] = intervals
    return result


def policy_hash(agent):
    """SHA-256 of the actor weights and log_std, to spot duplicate deployed policies."""
    h = hashlib.sha256()
    # Critic and optimizer differences do not constitute different deployed policies.
    state = dict(agent.network.actor.state_dict())
    state['log_std'] = agent.network.log_std
    # Hash each tensor's name, shape, dtype and bytes in a fixed order
    for key, tensor in sorted(state.items()):
        array = tensor.detach().cpu().numpy()
        h.update(key.encode())
        h.update(str(array.shape).encode())
        h.update(str(array.dtype).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def validate_interface(saved, common):
    """Require a candidate's env, observations and actions to match the evaluation suite."""
    from decision_making.rl.train_ppo import make_env
    from decision_making.rl.transfer import planned_xy_adapter
    # Env name and interface version must agree before comparing semantics
    if saved['environment'] != common['environment'] or saved['interface_version'] != common['interface_version']:
        raise ValueError('Candidate and suite environment/interface must match')
    a, b = make_env(saved), make_env(common)
    try:
        source, target = planned_xy_adapter(saved, common, a, b)
        # Named inputs and actions must be identical, with no adapter needed
        if source != target:
            raise ValueError('Candidate and suite observation/action semantics differ')
    finally:
        a.close()
        b.close()


def evaluate_candidates(candidates, common, suite, root, *, device='cpu',
                        probe_limit=1024, bootstrap_samples=1000, probes=True):
    """Evaluate candidates on one seed suite and measure pairwise action disagreement on probe observations."""
    from decision_making.rl.evaluate import load_agent, evaluate
    from decision_making.rl.train_ppo import make_env, _resolve_config
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    common = _resolve_config(common)
    episodes = schedule(suite, common)
    from decision_making.rl.evaluate import evaluation_context
    identity_config = __import__('copy').deepcopy(common)
    identity_config['training'].update(evaluation_seed_start=suite['seed_start'],evaluation_episodes=suite['episodes'])
    suite_id = digest(evaluation_context(identity_config))
    # Reject bad counts and duplicate candidate IDs
    if probe_limit < 1 or bootstrap_samples < 1:
        raise ValueError('Probe and bootstrap counts must be positive')
    ordered = sorted(candidates, key=lambda x: x['id'])
    if len({x['id'] for x in ordered}) != len(ordered):
        raise ValueError('Duplicate candidate IDs')
    write(root / 'suite.json', dict(config=common, schedule=episodes))
    report, reservoir, seen = [], [], 0
    rng = np.random.default_rng(0)

    def observe(obs):
        """Reservoir-sample observations into the probe set."""
        nonlocal seen
        seen += 1
        # Fill the reservoir first, then replace entries with falling probability
        if len(reservoir) < probe_limit:
            reservoir.append(obs.copy())
        else:
            i = int(rng.integers(seen))
            if i < probe_limit:  # keep this observation
                reservoir[i] = obs.copy()

    # Evaluate each candidate on the same episode schedule
    for i, candidate in enumerate(ordered):
        # Checkpoint must match the hash recorded at training time
        if checksum(candidate['checkpoint']) != candidate['checkpoint_sha256']:
            raise ValueError('Candidate checkpoint checksum mismatch')
        agent, saved = load_agent(Path(candidate['checkpoint']), device=device)
        validate_interface(saved, common)
        env = make_env(common)
        records = []
        try:
            evaluation_metrics = evaluate(agent, env, [episode['seed'] for episode in episodes],
                     options_schedule=[{k:v for k,v in episode.items() if k != 'seed'} for episode in episodes],
                     episode_records=records, observation_callback=observe if probes else None)
        finally:
            env.close()
        record_path = root / f'episodes_{i:04d}.json'
        write(record_path, records)
        summary = summarize(records, bootstrap_samples)
        summary.update({k: v for k, v in evaluation_metrics.items() if '_duration_' in k})
        # patricks_env adds its own summary and per-feed breakdown
        if common['environment'] == 'patricks_env':
            from decision_making.rl.patricks_env import by_feed, summarize as summarize_patricks
            summary.update(summarize_patricks(records), by_shot=by_feed(records))
        report.append(dict(candidate, policy_sha256=policy_hash(agent), evaluation_suite_id=suite_id,
                           validation=summary,
                           episode_records=str(record_path.resolve())))
    distances = np.zeros((len(report), len(report)))
    # Compare candidates' deterministic actions on the shared probe observations
    if probes and reservoir:
        observations = np.asarray(reservoir)
        np.savez_compressed(root / 'probes.npz', observations=observations)
        actions = []
        for candidate in ordered:  # each candidate's actions on the probes
            agent, _ = load_agent(Path(candidate['checkpoint']), device=device)
            actions.append(np.asarray([agent.predict(obs) for obs in observations]))
        # Fill the symmetric mean-squared disagreement matrix
        for i in range(len(actions)):
            for j in range(i):
                distances[i, j] = distances[j, i] = float(np.mean((actions[i]-actions[j])**2))
    result = dict(format_version=1, suite=episodes, config=common,
                  candidates=report, distances=distances.tolist(),
                  diversity_metric='mean squared normalized action disagreement',
                  probe_count=len(reservoir), observations_seen=seen)
    write(root / 'evaluation.json', result)
    return result


def select_candidates(evaluation, rules):
    """Pick a diverse pool from near-optimal, unique candidates; record why others were excluded."""
    candidates = evaluation['candidates']
    is_match = evaluation['config']['environment'] == 'match_2d'
    is_return = evaluation['config']['environment'] == 'return_2d'
    metric = 'mean_return' if is_return else 'success_rate'
    score = lambda i: candidates[i]['validation'][metric]
    tie = lambda i: candidates[i]['validation'].get('mean_score_difference', 0.) if is_match else 0.
    eligible = []
    reasons = {}
    # Keep candidates that meet the env's quality threshold
    for i, c in enumerate(candidates):
        v = c['validation']
        good = ((v['mean_return'] > rules['min_return'] and
                 v['goal_conceded_rate'] <= rules['max_conceded_rate']) if is_return else
                v['success_rate'] >= rules['min_win_rate' if is_match else 'min_success_rate'])
        if good:  # passed the threshold
            eligible.append(i)
        else:
            reasons[c['id']] = 'quality threshold not met'
    # Of those, keep only scores within tolerance of the best
    if eligible:
        best = max(score(i) for i in eligible)
        near = []
        for i in eligible:  # compare each to the best score
            if score(i) >= best-rules['tolerance']:  # near-optimal
                near.append(i)
            else:
                reasons[candidates[i]['id']] = 'outside near-optimal tolerance'
        eligible = sorted(near, key=lambda i: (-score(i), -tie(i), candidates[i]['id']))
    unique, hashes = [], set()
    # Drop candidates whose actor weights duplicate a better one
    for i in eligible:
        h = candidates[i]['policy_sha256']
        if h in hashes:  # same weights already kept
            reasons[candidates[i]['id']] = 'duplicate policy weights'
        else:
            hashes.add(h)
            unique.append(i)
    selected, selections = [], []
    distances = np.asarray(evaluation['distances'])
    # Greedy max-min diversity: start from the best, then add the most-different policy
    while unique and len(selected) < rules['max_size']:
        distance = lambda i: min(float(distances[i, j]) for j in selected) if selected else 0.
        winner = min(unique, key=lambda i: (-distance(i), -score(i), -tie(i), candidates[i]['id']))
        selections.append(dict(candidates[winner], selection_reason=(
            'highest qualifying score' if not selected else 'maximum minimum action disagreement'),
            min_action_disagreement=distance(winner)))
        selected.append(winner)
        unique.remove(winner)
    # Whatever is left did not fit in the pool
    for i in unique:
        reasons[candidates[i]['id']] = 'pool capacity reached'
    return dict(selected=selections, excluded=reasons,
                target_met=len(selected) >= rules['min_size'], rules=rules)


def export_pool(evaluation, rules, root):
    """Copy the selected checkpoints and pool.json into a staging dir, then rename it into place."""
    root = Path(root).resolve()
    # Never overwrite an exported pool
    if root.exists():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.pool-', dir=root.parent))
    selection = select_candidates(evaluation, rules)
    # Copy each selected checkpoint, verifying its hash before and after
    for i, candidate in enumerate(selection['selected']):
        source = candidate['checkpoint']
        if checksum(source) != candidate['checkpoint_sha256']:  # changed since evaluation
            raise ValueError('Candidate changed before pool export')
        target = root / f'policy_{i:02d}.pt'
        staged = staging / target.name
        shutil.copyfile(source, staged)
        if checksum(staged) != candidate['checkpoint_sha256']:  # copy does not match
            raise ValueError('Candidate changed while copying')
        candidate['original_checkpoint'] = source
        candidate['checkpoint'] = str(target.resolve())
    result = dict(format_version=1, label=(
        'scripted-match candidates for future self-play' if evaluation['config']['environment'] == 'match_2d' else
        'return-drill candidates for future self-play' if evaluation['config']['environment'] == 'return_2d' else
        'patricks_env selected return policy' if evaluation['config']['environment'] == 'patricks_env'
        else 'interception transfer parents'),
        evaluation_sha256=digest(evaluation), **selection)
    write(staging / 'pool.json', result)
    staging.rename(root)
    return result


def main():
    """Evaluate a candidate list on a config and seed suite from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    evaluate_candidates(read(args.candidates)['candidates'], read(args.config), read(args.suite),
                        args.output_dir, device=args.device)


# Run as a script
if __name__ == '__main__':
    main()

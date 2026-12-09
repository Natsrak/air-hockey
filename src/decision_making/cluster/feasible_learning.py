# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Local-first, gated teacher qualification and demonstration collection.

No SSH, Slurm, uploads, or hardware operations. Outputs are immutable directories.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from .experiments import read, write, digest, checksum, code_fingerprint
from decision_making.rl.train_ppo import _resolve_config, make_env, load_config
from decision_making.rl.constrained_teacher import ConstrainedTeacher, StationaryHold, TEACHER_VERSION

DEFAULT_GATES = dict(max_failure_rate=.01, interception_success=.8, return_success=.4,
                     improvement=.1, clone_max_rejection=.05, clone_success_tolerance=.05)


def teacher_config(config):
    """Resolve a config for the teacher: v5 interface, possession included, no rejection penalty."""
    c = _resolve_config(config)
    # Teacher needs the v5 interception/return interface and discrete scenarios
    if c['environment'] not in ('interception_2d', 'return_2d') or c['interface_version'] != 5:
        raise ValueError('Requires interception/return four-action interface v5')
    if c['environment_kwargs']['continuous'] or not c['environment_kwargs'].get('scenario_mixture'):
        raise ValueError('Requires non-continuous scenario distribution')
    # Qualify/collect possession too: the legacy interception evaluation
    # mixture contains incoming shots only, while its curriculum starts here.
    mixture=c['environment_kwargs']['scenario_mixture']
    # Rescale the mix so possession takes 20%
    if c['environment']=='interception_2d' and not mixture.get('possession',0):
        total=sum(mixture.values())
        c['environment_kwargs']['scenario_mixture']={k:.8*v/total for k,v in mixture.items()} | {'possession':.2}
    c['environment_kwargs']['rejection_penalty_per_second'] = 0.
    c.pop('curriculum', None)
    return c


def contract(config):
    """The interface and environment fields a qualification and dataset must share."""
    c = teacher_config(config)
    return {k:c[k] for k in ('interface_version','environment','environment_kwargs')} | {
        'observation_schema': c.get('observation_schema')}


def schedule(config, count):
    """Scenario options per episode, alternating stationary and drifting possession."""
    from decision_making.rl.hardware_scenarios import scenario_schedule
    c = teacher_config(config)
    result = scenario_schedule(c['environment_kwargs']['scenario_mixture'], count,
                               c['environment_kwargs']['shot_mixture'])
    n = 0
    # Alternate possession episodes between stationary and drifting pucks
    for option in result:
        if option['scenario'] == 'possession':
            option['possession_mode'] = 'stationary' if n % 2 == 0 else 'drifting'
            n += 1
    return result


def rollout(config, seeds, *, controller='teacher', agent=None, collect=False, cap=None):
    """Run the teacher, a stationary hold, or an agent over seeded episodes; optionally record teacher labels."""
    c = teacher_config(config)
    env = make_env(c)
    records, rows = [], []
    try:
        teacher = ConstrainedTeacher(env) if controller == 'teacher' else StationaryHold(env)
        # One episode per seed with its scheduled scenario
        for episode, (seed, options) in enumerate(zip(seeds, schedule(c, len(seeds)))):
            obs, _ = env.reset(seed=int(seed), options=options)
            teacher.reset()
            unavailable = rejected = commands = failures = 0
            total = 0.
            # Step until the episode ends
            while True:
                decision = teacher.decide(obs)
                action = decision.action if agent is None else agent.predict(obs)
                # A teacher label is stored only after exact float32 preview.
                if collect and decision.available and teacher.feasible(decision.action):
                    # Stop recording once the row cap is reached
                    if cap is None or len(rows) < cap:
                        boundary = bool(np.any(np.minimum(obs[4:6]-env.bounds[:, 0], env.bounds[:, 1]-obs[4:6]) < .03))
                        rows.append((obs.copy(), decision.action.copy(), int(seed),
                                     json.dumps(options, sort_keys=True), boundary))
                obs, reward, terminated, truncated, info = env.step(action)
                unavailable += int(not decision.available)
                rejected += int(not info['command_accepted'])
                failures += int(not decision.available or not info['command_accepted'])
                commands += 1
                total += reward
                # Episode over
                if terminated or truncated:
                    break
            record = dict(seed=int(seed), options=options, success=bool(info['is_success']),
                          commands=commands, unavailable=unavailable, rejected=rejected, failures=failures,
                          episode_return=total)
            # Copy any episode diagnostics the environment reported
            for key in ('path_length_m','stationary_seconds','contact_count','goals_scored',
                        'goals_conceded','rejection_reasons','task_reward_total','rejection_penalty_total'):
                if key in info:
                    record[key] = info[key]
            records.append(record)
            # Enough labels collected
            if cap is not None and len(rows) >= cap:
                break
    finally:
        env.close()
    commands = sum(r['commands'] for r in records)
    metrics = dict(success_rate=float(np.mean([r['success'] for r in records])),
                   rejection_rate=sum(r['rejected'] for r in records)/max(1, commands),
                   failure_rate=sum(r['failures'] for r in records)/max(1, commands),
                   commands=commands, episodes=len(records))
    return dict(metrics=metrics, episodes=records), rows


def qualify(config, output, *, seed_start=2000000, episodes=300, gates=None, smoke=False):
    """Compare the teacher against a stationary hold and record whether it passes the gates."""
    output = Path(output)
    # New output only; production runs use exactly 300 episodes
    if output.exists():
        raise FileExistsError(output)
    if episodes != 300 and not smoke:
        raise ValueError('Production qualification requires 300 episodes')
    c = teacher_config(config)
    source_fingerprint=code_fingerprint()
    thresholds = dict(DEFAULT_GATES, **(gates or {}))
    # Gates are finite rates in [0, 1]
    if any(type(v) not in (int,float) or not np.isfinite(v) or not 0 <= v <= 1 for v in thresholds.values()):
        raise ValueError('Invalid qualification thresholds')
    teacher, _ = rollout(c, range(seed_start, seed_start+episodes))
    hold, _ = rollout(c, range(seed_start, seed_start+episodes), controller='hold')
    required = thresholds['interception_success' if c['environment']=='interception_2d' else 'return_success']
    passed = (not smoke and teacher['metrics']['failure_rate'] <= thresholds['max_failure_rate']
              and teacher['metrics']['success_rate'] >= required
              and teacher['metrics']['success_rate']-hold['metrics']['success_rate'] >= thresholds['improvement']-1e-12)
    # Code must not change mid-qualification
    if code_fingerprint() != source_fingerprint:
        raise ValueError('Source changed during teacher qualification')
    report = dict(format_version=1, config=c, config_hash=digest(c), contract_hash=digest(contract(c)), teacher_version=TEACHER_VERSION,
                  code_fingerprint=code_fingerprint(), gates=thresholds, smoke_only=smoke,
                  passed=passed, seed_start=seed_start, episodes=episodes,
                  teacher=teacher, stationary_hold=hold)
    write(output/'qualification.json', report)
    return report


def require_qualification(path, config):
    """Load a qualification report, refusing it unless it passed for this exact contract and code."""
    report = read(path)
    thresholds=report['gates']
    required=thresholds['interception_success' if config['environment']=='interception_2d' else 'return_success']
    tm,hm=report['teacher']['metrics'],report['stationary_hold']['metrics']
    meets=(tm['failure_rate'] <= thresholds['max_failure_rate'] and tm['success_rate'] >= required
           and tm['success_rate']-hm['success_rate'] >= thresholds['improvement']-1e-12)
    # Must pass, be a full production run, and match the current contract, teacher and code
    if (not meets or not report['passed'] or report['smoke_only'] or report['episodes'] != 300
            or report['contract_hash'] != digest(contract(config))
            or report['teacher_version'] != TEACHER_VERSION
            or report['code_fingerprint'] != code_fingerprint()):
        raise ValueError('Teacher qualification missing, failed, stale, or incompatible; supervision is blocked')
    return report


def split_episodes(ids, seed=0):
    """Shuffle episodes 80/10/10 into train, validation and diagnostic holdout splits."""
    ids = np.array(sorted(set(ids)))
    np.random.default_rng(seed).shuffle(ids)
    # Need enough episodes for three splits
    if len(ids) < 10:
        raise ValueError('At least ten labeled episodes required')
    a,b = int(.8*len(ids)),int(.9*len(ids))
    mapping = {int(v): split for split, group in enumerate((ids[:a],ids[a:b],ids[b:])) for v in group}
    return mapping


def save_dataset(output, rows, config, qualification, *, aggregation=None):
    """Write the demonstration arrays and a manifest with coverage, splits and hashes."""
    output = Path(output)
    # New output and at least one demonstration
    if output.exists():
        raise FileExistsError(output)
    if not rows:
        raise ValueError('No valid demonstrations')
    observations, actions, ids, labels, boundaries = zip(*rows)
    coverage = {}
    # Count labels per scenario, shot type and possession mode
    for label in labels:
        option = json.loads(label)
        for key in ('scenario','shot_type','possession_mode'):
            if key in option:
                coverage[option[key]] = coverage.get(option[key],0)+1
    coverage['boundary'] = int(sum(boundaries))
    mapping = split_episodes(ids)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output/'demonstrations.npz', observations=np.asarray(observations,dtype=np.float32),
        actions=np.asarray(actions,dtype=np.float32), episode_ids=np.array(ids),
        scenarios=np.array(labels), boundary=np.array(boundaries),
        splits=np.array([mapping[i] for i in ids],dtype=np.int8))
    write(output/'dataset.json', dict(format_version=1, config=teacher_config(config),
        config_hash=digest(teacher_config(config)), contract_hash=digest(contract(config)), qualification=str(Path(qualification).resolve()),
        qualification_sha256=checksum(qualification), dataset_sha256=checksum(output/'demonstrations.npz'),
        code_fingerprint=code_fingerprint(), teacher_version=TEACHER_VERSION,
        episodes=len(mapping), states=len(rows), coverage=coverage, split_names=['train','validation','diagnostic_holdout'],
        aggregation=aggregation))


def collect(config, qualification, output, *, seed_start=2100000, episodes=1000):
    """Record 1000 episodes of qualified-teacher demonstrations and check scenario coverage."""
    report = require_qualification(qualification, config)
    # Fixed budget, on seeds the qualification did not use
    if episodes != 1000:
        raise ValueError('Production demonstrations require 1000 episodes per task')
    if set(range(seed_start,seed_start+episodes)) & set(range(report['seed_start'], report['seed_start']+report['episodes'])):
        raise ValueError('Demonstrations overlap teacher development seeds')
    outcomes, rows = rollout(config, range(seed_start,seed_start+episodes), collect=True)
    save_dataset(output, rows, config, qualification)
    write(Path(output)/'collection.json',outcomes)
    coverage=read(Path(output)/'dataset.json')['coverage']
    required={'direct','left_bank','right_bank','stationary','drifting','boundary'}
    # Return datasets must also cover recovery
    if config['environment']=='return_2d':required.add('recovery')
    # Every required scenario must appear at least once
    if any(not coverage.get(k,0) for k in required):
        raise ValueError('Dataset lacks required scenario or boundary coverage; supervision blocked')


def main(argv=None):
    """Parse the qualify/collect CLI and run it."""
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    # Shared options for both subcommands
    for command in ('qualify', 'collect'):
        q=sub.add_parser(command)
        q.add_argument('--config',type=Path,required=True)
        q.add_argument('--output',type=Path,required=True)
        q.add_argument('--seed-start',type=int,default=2000000 if command=='qualify' else 2100000)
        # Subcommand-specific options
        if command=='qualify':
            q.add_argument('--episodes',type=int,default=300)
            q.add_argument('--smoke',action='store_true')
        else:
            q.add_argument('--qualification',type=Path,required=True)
    args=p.parse_args(argv)
    # Qualify (exit 2 on a failed production run) or collect
    if args.command=='qualify':
        report=qualify(load_config(args.config),args.output,seed_start=args.seed_start,episodes=args.episodes,smoke=args.smoke)
        print(report['teacher']['metrics']);print('Qualified:',report['passed'])
        if not report['passed'] and not args.smoke:
            raise SystemExit(2)
    else:
        collect(load_config(args.config),args.qualification,args.output,seed_start=args.seed_start)


# Run as a script
if __name__ == '__main__':
    main()

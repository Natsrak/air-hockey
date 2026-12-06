"""Run the Campaign 5 cycle or the separate defense drill. Never submits jobs."""
import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import fcntl
from itertools import count
from pathlib import Path
import shutil

import torch

from decision_making.cluster.experiments import REPO, checksum, read, write
from .campaign5_env import Campaign5FeedEnv
from .evaluate import load_agent
from .parallel import RolloutWorkers
from .ppo_agent import PPOAgent
from .rollout_buffer import RolloutBuffer
from .self_play_env import Campaign5SelfPlayEnv
from .train_ppo import collect_rollout, save_checkpoint, validate_device

STARTER = (REPO / 'decision_making/hardware/models/good/good_pt/CAMPAIGN_4/self_play'
           / 'xy_campaign4_selfplay_task533_step000196608.pt')
STARTER_SHA256 = 'd06eb5a4df8e295eed11ae1d733c60099f2be23f4c895072a5f706526c323d35'


@dataclass(frozen=True)
class Settings:
    self_play_steps: int = 262_144
    check_every: int = 65_536
    bank_steps: int = 32_768
    retry_steps: int = 16_384
    defense_steps: int = 32_768
    gate_rallies: int = 30
    retention_rallies: int = 480
    feeds_per_suite: int = 200
    bank_workers: int = 1
    bank_batch_steps: int | None = None

    @classmethod
    def smoke(cls):
        return cls(self_play_steps=16, check_every=8, bank_steps=16,
                   retry_steps=8, defense_steps=16, gate_rallies=4,
                   retention_rallies=4, feeds_per_suite=4)


def checkpoint(path):
    return dict(path=str(path), sha256=checksum(path))


def restore(record, device):
    path = Path(record['path'])
    if checksum(path) != record['sha256']:
        raise ValueError(f'Checkpoint changed: {path}')
    agent, config = load_agent(path, device=device)
    agent.network.requires_grad_(False)
    return agent, config


def rally_schedule(start, count):
    """Mirror both ends for each seed, alternating who serves in each pair."""
    if count <= 0 or count % 2:
        raise ValueError('Rally suites require a positive even count')
    for index in range(count // 2):
        for far in (False, True):
            yield start + index, dict(learner_far=far, serve_far=far ^ bool(index % 2))


def match(candidate, frozen, seed, count):
    agent, config = candidate
    env = Campaign5SelfPlayEnv(agent, config, *frozen)
    results = Counter()
    try:
        for rally_seed, options in rally_schedule(seed, count):
            obs, _ = env.reset(seed=rally_seed, options=options)
            while True:
                obs, _, terminated, truncated, info = env.step(agent.predict(obs))
                if terminated or truncated:
                    results[info['outcome']] += 1
                    break
    finally:
        env.close()
    return dict(seed=seed, rallies=count, scored=results['scored'],
                conceded=results['conceded'], scoreless=results['timeout'],
                net_goals=results['scored'] - results['conceded'])


def feed_metrics(candidate, seed, count, *, banks, specialist=False):
    agent, config = candidate
    env = Campaign5FeedEnv(config, specialist=specialist, play_out=True, training_feeds=False)
    by_type = {kind: Counter() for kind in (('left_bank', 'right_bank') if banks else ('direct',))}
    by_angle = {kind: {} for kind in by_type}
    try:
        for index in range(count):
            kind = ('left_bank' if index % 2 == 0 else 'right_bank') if banks else 'direct'
            obs, info = env.reset(seed=seed + index, options={'shot_type': kind})
            band = ('slow' if info['shot']['launch_speed'] < 1.4 else
                    'medium' if info['shot']['launch_speed'] < 3. else 'fast')
            angle = abs(info['shot']['launch_angle_deg'])
            angle_band = 'below_35_deg' if angle < 35 else '35_to_60_deg' if angle < 60 else '60_deg_and_up'
            while True:
                obs, _, terminated, truncated, info = env.step(agent.predict(obs))
                if terminated or truncated:
                    break
            row = by_type[kind]
            row['feeds'] += 1
            row['saves'] += info['outcome'] != 'conceded'
            row['conceded'] += info['outcome'] == 'conceded'
            row['contacts'] += info['contacted']
            row['timeouts'] += truncated
            row[f'{band}_feeds'] += 1
            row[f'{band}_saves'] += info['outcome'] != 'conceded'
            angle_row = by_angle[kind].setdefault(angle_band, Counter())
            angle_row['feeds'] += 1
            angle_row['saves'] += info['outcome'] != 'conceded'
    finally:
        env.close()
    return dict(seed=seed, feeds=count, saves=sum(row['saves'] for row in by_type.values()),
                conceded=sum(row['conceded'] for row in by_type.values()),
                by_type=by_type, by_angle=by_angle)


def self_play_pass(reports):
    return len(reports) == 2 and all(row['net_goals'] >= 5 for row in reports)


def promotion_checks(post_gate, pre, post, settings):
    margins = [row['net_goals'] for row in post_gate]
    return dict(
        match_gate=min(margins) >= 3 and max(margins) >= 4,
        bank_saves=(post['banks']['saves'] - pre['banks']['saves']) * 200 >= 10 * settings.feeds_per_suite,
        direct_saves=(pre['direct']['saves'] - post['direct']['saves']) * 200 <= 6 * settings.feeds_per_suite,
        scoring=(pre['match']['scored'] - post['match']['scored']) * 480 <= 14 * settings.retention_rallies,
    )


def train_phase(root, initial, opponent, *, phase, seed, settings, device, smoke, probe=None):
    """Complete and record a single phase. Interrupted phases restart from their source."""
    root.mkdir(parents=True, exist_ok=True)
    output = root / 'result.json'
    if output.exists():
        result = read(output)
        if (result['initial'], result['opponent'], result['phase'], result['seed']) != (
                initial, opponent, phase, seed):
            raise ValueError(f'Phase inputs changed: {output}')
        restore(result['checkpoint'], device)
        return result

    base, source_config = restore(initial, device)
    config = deepcopy(source_config)
    config['seed'] = seed
    if smoke:
        config['ppo'].update(rollout_steps=8, batch_size=4, update_epochs=1)
    budgets = {
        'self_play': (0, settings.self_play_steps),
        'banks': (settings.bank_steps, 0),
        'retry': (settings.retry_steps, 0),
        'mixed': (settings.retry_steps, settings.retry_steps),
        'defense': (settings.defense_steps, 0),
    }
    limits = budgets[phase]
    serial_batch = config['ppo']['rollout_steps']
    bank_batch = settings.bank_batch_steps or serial_batch
    bank_workers = settings.bank_workers if phase in ('banks', 'retry', 'mixed') else 1
    if phase == 'defense':
        bank_batch = serial_batch
    torch.manual_seed(seed)
    agent = PPOAgent(8, 2, config, device=device)
    agent.network.actor.load_state_dict(base.network.actor.state_dict())
    if limits[0] and bank_batch > agent.buffer.capacity:
        # Keep the checkpoint's regular rollout size for subsequent self-play.
        agent.buffer = RolloutBuffer(bank_batch)
    counts = [0, 0]
    evaluations = []
    outcomes = Counter()
    path = root / 'checkpoint.pt'
    updates = 0
    with ExitStack() as stack:
        envs = {}
        rollouts = {}
        workers = None
        if limits[0] and bank_workers > 1:
            workers = RolloutWorkers(config, bank_workers, env_factory=Campaign5FeedEnv)
            stack.callback(workers.close)
        elif limits[0]:
            envs[0] = Campaign5FeedEnv(config, specialist=phase == 'defense')
        if limits[1]:
            envs[1] = Campaign5SelfPlayEnv(agent, config, *restore(opponent, device),
                                           varied_starts=True)
        for key, env in envs.items():
            stack.callback(env.close)
            obs, _ = env.reset(seed=seed + key)
            rollouts[key] = obs, 0., 0

        while tuple(counts) != limits:
            # Balance accumulated feed and match actions in the mixed retry,
            # even when the two phases use different rollout sizes.
            key = 1 if limits[1] and (not limits[0] or counts[1] < counts[0]) else 0
            stride = min(bank_batch if key == 0 else serial_batch, limits[key] - counts[key])
            if phase == 'self_play':
                stride = min(stride, settings.check_every - counts[key] % settings.check_every)
            if key == 0 and workers is not None:
                finished = workers.collect(agent, stride)
            else:
                obs, reward, length, finished = collect_rollout(agent, envs[key], *rollouts[key], stride)
                rollouts[key] = obs, reward, length
            outcomes.update(row['outcome'] for row in finished)
            agent.update()
            counts[key] += stride
            updates += 1
            steps = sum(counts)
            if probe and (steps % settings.check_every == 0 or tuple(counts) == limits):
                report = probe((agent, config), steps)
                evaluations.append(report)
                print(f'{root.name} at {steps} steps: {report}', flush=True)
                if self_play_pass(report['tests']):
                    break

    save_checkpoint(path, agent, config, environment_steps=sum(counts), update_count=updates,
                    best_success_rate=0., self_play_state=dict(phase=phase, initial=initial, opponent=opponent))
    result = dict(phase=phase, seed=seed, initial=initial, opponent=opponent,
                  steps=dict(feed=counts[0], match=counts[1]), outcomes=outcomes,
                  checkpoint=checkpoint(path), evaluations=evaluations)
    if phase in ('banks', 'retry', 'mixed'):
        result['bank_rollout'] = dict(workers=bank_workers, batch_steps=bank_batch)
    write(output, result)
    print(f'{phase}: saved {path} after {sum(counts)} learner steps', flush=True)
    return result


def evaluate_promotion(root, pre, post, frozen, seed, settings, device):
    path = root / 'promotion.json'
    if path.exists():
        report = read(path)
        if (report['pre'], report['post'], report['opponent']) != (pre, post, frozen):
            raise ValueError(f'Promotion inputs changed: {path}')
        return report
    opponent = restore(frozen, device)
    reports = {}
    for label, record in (('pre', pre), ('post', post)):
        candidate = restore(record, device)
        reports[label] = dict(
            gate=[match(candidate, opponent, seed + offset, settings.gate_rallies)
                  for offset in (0, 1000)],
            match=match(candidate, opponent, seed + 2000, settings.retention_rallies),
            banks=feed_metrics(candidate, seed + 3000, settings.feeds_per_suite, banks=True),
            direct=feed_metrics(candidate, seed + 4000, settings.feeds_per_suite, banks=False))
    checks = promotion_checks(reports['post']['gate'], reports['pre'], reports['post'], settings)
    result = dict(pre=pre, post=post, opponent=frozen, held_out=reports,
                  checks=checks, promoted=all(checks.values()))
    write(path, result)
    print(f'{root.name}: promotion checks {checks}', flush=True)
    return result


def write_benchmark(path, candidate, starter, settings, device, seed):
    if path.exists():
        report = read(path)
        if (report['candidate'], report['opponent']) != (candidate, starter):
            raise ValueError(f'Benchmark inputs changed: {path}')
        return report
    report = dict(candidate=candidate, opponent=starter,
                  result=match(restore(candidate, device), restore(starter, device),
                               seed, settings.retention_rallies))
    write(path, report)
    return report


def run_cycle(root, starter, settings, device, smoke, seed):
    current = starter
    cycles = []
    progress = root / 'progress.json'
    published_cycle = read(progress)['cycle'] if progress.exists() else 0
    benchmark_seed = seed + 50_000
    write_benchmark(root / 'starter-benchmark.json', starter, starter, settings, device,
                    benchmark_seed)
    for number in count(1):
        folder = root / f'cycle-{number:02d}'
        offset = seed + number * 100_000
        frozen = restore(current, device)

        def probe(candidate, steps):
            screen = match(candidate, frozen, offset + 1000, settings.gate_rallies)
            tests = [screen]
            if screen['net_goals'] >= 5:
                tests.append(match(candidate, frozen, offset + 2000 + steps // settings.check_every * 100,
                                   settings.gate_rallies))
            return dict(steps=steps, tests=tests)

        self_play = train_phase(folder / 'self-play', current, current, phase='self_play',
                                seed=offset, settings=settings, device=device, smoke=smoke, probe=probe)
        cycle = dict(cycle=number, frozen=current, self_play=self_play, attempts=[])
        cycles.append(cycle)
        if not self_play_pass(self_play['evaluations'][-1]['tests']):
            stop_reason = 'self_play_gate'
            write(folder / 'result.json', cycle)
            break

        pre = self_play['checkpoint']
        cycle['rollback'] = pre
        for index, phase in enumerate(('banks', 'retry', 'mixed')):
            attempt_root = folder / phase
            attempt_seed = offset + (index + 1) * 10_000
            bank = train_phase(attempt_root, pre, current, phase=phase, seed=attempt_seed,
                               settings=settings, device=device, smoke=smoke)
            result = evaluate_promotion(attempt_root, pre, bank['checkpoint'], current,
                                        attempt_seed + 1000, settings, device)
            cycle['attempts'].append(result)
            if result['promoted']:
                current = result['post']
                cycle['promoted'] = current
                if number >= published_cycle:
                    write(progress, dict(cycle=number, accepted=current))
                cycle['benchmark'] = write_benchmark(folder / 'benchmark.json', current, starter,
                                                     settings, device, benchmark_seed)
                break
        write(folder / 'result.json', cycle)
        if 'promoted' not in cycle:
            stop_reason = 'bank_promotion'
            # The last validated match winner remains available for rollback.
            break
    return dict(starter=starter, accepted=current, stop_reason=stop_reason, cycles=cycles)


def run_defense(root, starter, settings, device, smoke, seed):
    phase = train_phase(root / 'defense', starter, None, phase='defense', seed=seed,
                        settings=settings, device=device, smoke=smoke)
    comparison = {}
    for label, record in (('baseline', starter), ('specialist', phase['checkpoint'])):
        candidate = restore(record, device)
        comparison[label] = dict(checkpoint=record,
                                 banks=feed_metrics(candidate, seed + 1000, settings.feeds_per_suite,
                                                    banks=True, specialist=True),
                                 direct=feed_metrics(candidate, seed + 2000, settings.feeds_per_suite,
                                                     banks=False, specialist=True))
    return dict(training=phase, held_out=comparison)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('cycle', 'defense'))
    parser.add_argument('--starter', type=Path, default=STARTER, help='trusted local XY checkpoint')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=96_000_000)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--smoke', action='store_true', help='run a wiring check with small budgets')
    parser.add_argument('--bank-workers', type=int, default=1, help='parallel bank simulators per learner')
    parser.add_argument('--bank-batch-steps', type=int, help='total bank actions per PPO rollout')
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error('--seed must be nonnegative')
    if args.bank_workers < 1 or (args.bank_batch_steps is not None and args.bank_batch_steps < 1):
        parser.error('bank worker count and batch steps must be positive')
    if args.stage == 'defense' and (args.bank_workers != 1 or args.bank_batch_steps is not None):
        parser.error('bank rollout options apply only to the main cycle')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = str(validate_device(args.device))
    defaults = Settings.smoke() if args.smoke else Settings()
    settings = replace(defaults, bank_workers=args.bank_workers, bank_batch_steps=args.bank_batch_steps)
    source = checkpoint(args.starter.expanduser().resolve())
    if Path(source['path']) == STARTER and source['sha256'] != STARTER_SHA256:
        parser.error('Campaign 4 task 533 checksum changed')
    root = args.output.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'Another process is using {root}')
        manifest = root / 'manifest.json'
        recorded_settings = asdict(settings)
        if args.bank_workers == 1 and args.bank_batch_steps is None:
            # Preserve compatibility with serial version-8 run directories.
            del recorded_settings['bank_workers'], recorded_settings['bank_batch_steps']
        identity = dict(version=8, stage=args.stage, source=source, seed=args.seed, smoke=args.smoke,
                        device=device, settings=recorded_settings)
        if manifest.exists() and read(manifest) != identity:
            parser.error('Output directory belongs to a different run')
        frozen_path = root / 'starter.pt'
        if not manifest.exists():
            temporary = root / 'starter.pt.tmp'
            shutil.copyfile(source['path'], temporary)
            if checksum(temporary) != source['sha256']:
                raise ValueError('Source checkpoint changed while freezing it')
            temporary.replace(frozen_path)
            write(manifest, identity)
        starter = dict(path=str(frozen_path), sha256=source['sha256'])
        if checksum(frozen_path) != starter['sha256']:
            raise ValueError('Frozen starter checkpoint changed')
        summary = root / 'summary.json'
        if not summary.exists():
            run = run_cycle if args.stage == 'cycle' else run_defense
            write(summary, run(root, starter, settings, device, args.smoke, args.seed))
        print(f'{args.stage}: {summary}', flush=True)


if __name__ == '__main__':
    main()

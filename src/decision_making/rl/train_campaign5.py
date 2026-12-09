# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Run the Campaign 5 cycle or the separate defense drill. Never submits jobs."""
import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from decision_making import portable_lock as fcntl
from functools import partial
from itertools import count
from pathlib import Path
import shutil
from time import perf_counter

import torch

from decision_making.cluster.experiments import REPO, MODELS, checksum, read, write
from .campaign5_env import Campaign5FeedEnv
from .evaluate import load_agent
from .parallel import RolloutWorkers
from .ppo_agent import PPOAgent
from .rollout_buffer import RolloutBuffer
from .self_play_env import Campaign5SelfPlayEnv
from .table_rollouts import TableRollouts
from .train_ppo import collect_rollout, save_checkpoint, validate_device

STARTER = MODELS / 'campaign_4/xy_campaign4_selfplay_task533_step000196608.pt'
STARTER_SHA256 = 'd06eb5a4df8e295eed11ae1d733c60099f2be23f4c895072a5f706526c323d35'
SCREEN_MARGIN = 10
CONFIRM_MARGIN = 6
BANK_MARGIN = 5


@dataclass(frozen=True)
class Settings:
    self_play_steps: int = 1_048_576
    check_every: int = 65_536
    bank_steps: int = 32_768
    retry_steps: int = 16_384
    defense_steps: int = 32_768
    gate_rallies: int = 80
    screen_margin: int = SCREEN_MARGIN
    confirm_margin: int = CONFIRM_MARGIN
    bank_margin: int = BANK_MARGIN
    retention_rallies: int = 480
    feeds_per_suite: int = 200
    bank_workers: int = 1
    bank_batch_steps: int | None = None
    simulators: int = 1
    physics_backend: str = 'cpu'
    physics_device: str = 'gpu'
    restart_on_failure: bool = False

    @classmethod
    def smoke(cls):
        """Return tiny budgets for a wiring check."""
        return cls(self_play_steps=16, check_every=8, bank_steps=16,
                   retry_steps=8, defense_steps=16, gate_rallies=4,
                   retention_rallies=4, feeds_per_suite=4)


def checkpoint(path):
    """Record a checkpoint's path and hash."""
    return dict(path=str(path), sha256=checksum(path))


def restore(record, device):
    """Load a recorded checkpoint as a frozen agent after checking its hash."""
    path = Path(record['path'])
    if checksum(path) != record['sha256']:  # file changed since it was recorded
        raise ValueError(f'Checkpoint changed: {path}')
    agent, config = load_agent(path, device=device)
    agent.network.requires_grad_(False)
    return agent, config


def rally_schedule(start, count):
    """Mirror both ends for each seed, alternating who serves in each pair."""
    if count <= 0 or count % 2:  # each seed is played from both ends
        raise ValueError('Rally suites require a positive even count')
    # One seed per mirrored pair of rallies.
    for index in range(count // 2):
        for far in (False, True):  # learner at the near end, then the far end
            yield start + index, dict(learner_far=far, serve_far=far ^ bool(index % 2))


def match(candidate, frozen, seed, count):
    """Play a mirrored rally suite of the candidate against a frozen opponent and count goals."""
    agent, config = candidate
    env = Campaign5SelfPlayEnv(agent, config, *frozen)
    results = Counter()
    try:
        # Play each scheduled rally to its end.
        for rally_seed, options in rally_schedule(seed, count):
            obs, _ = env.reset(seed=rally_seed, options=options)
            while True:  # step until the rally ends
                obs, _, terminated, truncated, info = env.step(agent.predict(obs))
                if terminated or truncated:  # record the outcome
                    results[info['outcome']] += 1
                    break
    finally:
        env.close()
    return dict(seed=seed, rallies=count, scored=results['scored'],
                conceded=results['conceded'], scoreless=results['timeout'],
                net_goals=results['scored'] - results['conceded'])


def feed_metrics(candidate, seed, count, *, banks, specialist=False):
    """Count saves on held-out bank or direct feeds, broken down by speed and angle."""
    agent, config = candidate
    env = Campaign5FeedEnv(config, specialist=specialist, play_out=True, training_feeds=False)
    by_type = {kind: Counter() for kind in (('left_bank', 'right_bank') if banks else ('direct',))}
    by_angle = {kind: {} for kind in by_type}
    try:
        # One seeded feed each, alternating rails for bank suites.
        for index in range(count):
            kind = ('left_bank' if index % 2 == 0 else 'right_bank') if banks else 'direct'
            obs, info = env.reset(seed=seed + index, options={'shot_type': kind})
            band = ('slow' if info['shot']['launch_speed'] < 1.4 else
                    'medium' if info['shot']['launch_speed'] < 3. else 'fast')
            angle = abs(info['shot']['launch_angle_deg'])
            angle_band = 'below_35_deg' if angle < 35 else '35_to_60_deg' if angle < 60 else '60_deg_and_up'
            while True:  # play the feed out
                obs, _, terminated, truncated, info = env.step(agent.predict(obs))
                if terminated or truncated:  # feed finished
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


def self_play_pass(reports, settings):
    """Return whether both the screening and confirmation matches cleared their margins."""
    return (len(reports) == 2 and reports[0]['net_goals'] >= settings.screen_margin
            and reports[1]['net_goals'] >= settings.confirm_margin)


def train_phase(root, initial, opponent, *, phase, seed, settings, device, smoke, probe=None,
                batch_observer=None):
    """Complete and record a single phase. Interrupted phases restart from their source."""
    root.mkdir(parents=True, exist_ok=True)
    output = root / 'result.json'
    # A finished phase is reused if its inputs match and its checkpoint is intact.
    if output.exists():
        result = read(output)
        if (result['initial'], result['opponent'], result['phase'], result['seed']) != (  # inputs changed
                initial, opponent, phase, seed):
            raise ValueError(f'Phase inputs changed: {output}')
        restore(result['checkpoint'], device)
        return result

    base, source_config = restore(initial, device)
    config = deepcopy(source_config)
    config['seed'] = seed
    if smoke:  # tiny PPO batches for smoke runs
        config['ppo'].update(rollout_steps=8, batch_size=4, update_epochs=1)
    budgets = {
        'self_play': (0, settings.self_play_steps),
        'banks': (settings.bank_steps, 0),
        'retry': (settings.retry_steps, 0),
        'short_retry': (settings.retry_steps // 2, 0),
        'defense': (settings.defense_steps, 0),
    }
    limits = budgets[phase]
    serial_batch = config['ppo']['rollout_steps']
    bank_batch = settings.bank_batch_steps or serial_batch
    if phase == 'defense':  # defense drill keeps the checkpoint's rollout size
        bank_batch = serial_batch
    bank_workers = settings.simulators if phase == 'defense' else settings.bank_workers
    torch.manual_seed(seed)
    agent = PPOAgent(8, 2, config, device=device)
    agent.network.actor.load_state_dict(base.network.actor.state_dict())
    # Grow the buffer when a feed phase uses larger batches.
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
        batches = {}
        make_kernel = None
        if settings.physics_backend == 'mjx':  # GPU/CPU batched MuJoCo kernels
            from decision_making.physics.mjx_physics import MjxKernels
            make_kernel = MjxKernels(settings.physics_device)
        # Feed phases: batched MJX tables, worker processes, or one serial table.
        if limits[0]:
            factory = partial(Campaign5FeedEnv, config, specialist=phase == 'defense')
            if make_kernel is not None:  # pick the rollout backend
                batches[0] = TableRollouts(factory, bank_workers, seed, make_kernel=make_kernel)
            elif bank_workers > 1:
                batches[0] = RolloutWorkers(config, bank_workers,
                                            env_factory=partial(Campaign5FeedEnv, specialist=phase == 'defense'))
            else:
                envs[0] = factory()
            if 0 in batches:  # close batched rollouts on exit
                stack.callback(batches[0].close)
        # Self-play against the frozen opponent: batched tables or one serial table.
        if limits[1]:
            factory = partial(Campaign5SelfPlayEnv, agent, config, *restore(opponent, device),
                              varied_starts=True)
            if make_kernel is not None or settings.simulators > 1:  # batched tables
                batches[1] = TableRollouts(factory, settings.simulators, seed + 1, make_kernel=make_kernel)
                stack.callback(batches[1].close)
            else:
                envs[1] = factory()
        # Reset each serial environment and start its rollout state.
        for key, env in envs.items():
            stack.callback(env.close)
            obs, _ = env.reset(seed=seed + key)
            rollouts[key] = obs, 0., 0

        # Collect and update until the phase budget is spent or the self-play gate passes.
        while tuple(counts) != limits:
            key = int(phase == 'self_play')
            stride = min(bank_batch if key == 0 else serial_batch, limits[key] - counts[key])
            if phase == 'self_play':  # stop each rollout at the next gate check
                stride = min(stride, settings.check_every - counts[key] % settings.check_every)
            collection_start = perf_counter() if batch_observer else None
            # Batched rollouts collect themselves; serial ones carry state between calls.
            if key in batches:
                finished = batches[key].collect(agent, stride)
            else:
                obs, reward, length, finished = collect_rollout(agent, envs[key], *rollouts[key], stride)
                rollouts[key] = obs, reward, length
            outcomes.update(row['outcome'] for row in finished)
            optimization_start = perf_counter() if batch_observer else None
            agent.update()
            if batch_observer:  # report collection and optimization time
                batch_observer(stride, optimization_start - collection_start,
                               perf_counter() - optimization_start)
            counts[key] += stride
            updates += 1
            steps = sum(counts)
            # Run the promotion gate every check interval and at the end.
            if probe and (steps % settings.check_every == 0 or tuple(counts) == limits):
                report = probe((agent, config), steps)
                evaluations.append(report)
                print(f'{root.name} at {steps} steps: {report}', flush=True)
                if self_play_pass(report['tests'], settings):  # stop early once the gate passes
                    break

    training_physics = dict(backend=settings.physics_backend,
                            device=settings.physics_device if settings.physics_backend == 'mjx' else 'cpu')
    save_checkpoint(path, agent, config, environment_steps=sum(counts), update_count=updates,
                    best_success_rate=0., self_play_state=dict(phase=phase, initial=initial,
                                                              opponent=opponent, physics=training_physics))
    result = dict(phase=phase, seed=seed, initial=initial, opponent=opponent,
                  steps=dict(feed=counts[0], match=counts[1]), outcomes=outcomes,
                  checkpoint=checkpoint(path), evaluations=evaluations, physics=training_physics)
    if phase in ('banks', 'retry', 'short_retry'):  # record bank rollout layout
        result['bank_rollout'] = dict(workers=bank_workers, batch_steps=bank_batch)
    write(output, result)
    print(f'{phase}: saved {path} after {sum(counts)} learner steps', flush=True)
    return result


def evaluate_promotion(root, pre, post, frozen, seed, settings, device):
    """Promote the post-bank checkpoint only if it beats the frozen opponent by the bank margin."""
    path = root / 'promotion.json'
    # Reuse a recorded decision if its inputs match.
    if path.exists():
        report = read(path)
        if (report['pre'], report['post'], report['opponent']) != (pre, post, frozen):  # inputs changed
            raise ValueError(f'Promotion inputs changed: {path}')
        return report
    opponent = restore(frozen, device)
    gate = match(restore(post, device), opponent, seed, settings.gate_rallies)
    passed = gate['net_goals'] >= settings.bank_margin
    result = dict(pre=pre, post=post, opponent=frozen, held_out=dict(post=dict(gate=[gate])),
                  checks=dict(match_gate=passed), promoted=passed)
    write(path, result)
    print(f'{root.name}: post-bank match {gate}, promoted={passed}', flush=True)
    return result


def write_benchmark(path, candidate, starter, settings, device, seed):
    """Record a retention match of the candidate against the original starter."""
    # Reuse a recorded benchmark if its inputs match.
    if path.exists():
        report = read(path)
        if (report['candidate'], report['opponent']) != (candidate, starter):  # inputs changed
            raise ValueError(f'Benchmark inputs changed: {path}')
        return report
    report = dict(candidate=candidate, opponent=starter,
                  result=match(restore(candidate, device), restore(starter, device),
                               seed, settings.retention_rallies))
    write(path, report)
    return report


def run_cycle(root, starter, settings, device, smoke, seed):
    """Alternate self-play and bank training, promoting the frozen opponent after each passing cycle."""
    current = starter
    cycles = []
    progress = root / 'progress.json'
    published_cycle = read(progress)['cycle'] if progress.exists() else 0
    benchmark_seed = seed + 50_000
    write_benchmark(root / 'starter-benchmark.json', starter, starter, settings, device,
                    benchmark_seed)
    number = 1
    restart = 0
    # Run cycles until a gate fails (or forever, restarting, if restart_on_failure).
    for attempt in count(1):
        folder = root / f'cycle-{number:02d}'
        if restart:  # restarts get their own subfolder
            folder /= f'restart-{restart:02d}'
        offset = seed + attempt * 100_000
        frozen = restore(current, device)

        def probe(candidate, steps):
            """Screen against the frozen opponent, then confirm on fresh seeds if screening passes."""
            screen = match(candidate, frozen, offset + 1000, settings.gate_rallies)
            tests = [screen]
            if screen['net_goals'] >= settings.screen_margin:  # confirm only after a passing screen
                tests.append(match(candidate, frozen, offset + 2000 + steps // settings.check_every * 100,
                                   settings.gate_rallies))
            return dict(steps=steps, tests=tests)

        self_play = train_phase(folder / 'self-play', current, current, phase='self_play',
                                seed=offset, settings=settings, device=device, smoke=smoke, probe=probe)
        cycle = dict(cycle=number, frozen=current, self_play=self_play, attempts=[])
        cycles.append(cycle)
        # Self-play never cleared the gate: stop, or restart from the current opponent.
        if not self_play_pass(self_play['evaluations'][-1]['tests'], settings):
            stop_reason = 'self_play_gate'
            cycle['stop_reason'] = stop_reason
            write(folder / 'result.json', cycle)
            if settings.restart_on_failure:  # retry with a fresh seed
                restart += 1
                print(f'Cycle {number}: self-play gate failed; restarting from {current["path"]}', flush=True)
                continue
            break

        pre = self_play['checkpoint']
        cycle['rollback'] = pre
        # Try bank training, then shorter retries, each from the self-play checkpoint.
        for index, phase in enumerate(('banks', 'retry', 'short_retry')):
            attempt_root = folder / phase
            attempt_seed = offset + (index + 1) * 10_000
            bank = train_phase(attempt_root, pre, current, phase=phase, seed=attempt_seed,
                               settings=settings, device=device, smoke=smoke)
            result = evaluate_promotion(attempt_root, pre, bank['checkpoint'], current,
                                        offset + 11_000, settings, device)
            cycle['attempts'].append(result)
            # Promote: the new checkpoint becomes the next frozen opponent.
            if result['promoted']:
                current = result['post']
                cycle['promoted'] = current
                if number >= published_cycle:  # never roll back published progress
                    write(progress, dict(cycle=number, accepted=current))
                cycle['benchmark'] = write_benchmark(folder / 'benchmark.json', current, starter,
                                                     settings, device, benchmark_seed)
                break
        # No bank attempt was promoted: stop, or restart the cycle.
        if 'promoted' not in cycle:
            stop_reason = 'bank_promotion'
            cycle['stop_reason'] = stop_reason
            write(folder / 'result.json', cycle)
            if settings.restart_on_failure:  # retry with a fresh seed
                restart += 1
                print(f'Cycle {number}: bank promotion failed; restarting from {current["path"]}', flush=True)
                continue
            break
        write(folder / 'result.json', cycle)
        number += 1
        restart = 0
    return dict(starter=starter, accepted=current, stop_reason=stop_reason, cycles=cycles)


def run_defense(root, starter, settings, device, smoke, seed):
    """Train the defense specialist and compare it with the starter on held-out feeds."""
    phase = train_phase(root / 'defense', starter, None, phase='defense', seed=seed,
                        settings=settings, device=device, smoke=smoke)
    comparison = {}
    # Score the starter and the specialist on the same bank and direct feeds.
    for label, record in (('baseline', starter), ('specialist', phase['checkpoint'])):
        candidate = restore(record, device)
        comparison[label] = dict(checkpoint=record,
                                 banks=feed_metrics(candidate, seed + 1000, settings.feeds_per_suite,
                                                    banks=True, specialist=True),
                                 direct=feed_metrics(candidate, seed + 2000, settings.feeds_per_suite,
                                                     banks=False, specialist=True))
    return dict(training=phase, held_out=comparison)


def main(argv=None):
    """Validate options, freeze the starter checkpoint and run the cycle or defense drill once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('cycle', 'defense'))
    parser.add_argument('--starter', type=Path, default=STARTER, help='trusted local XY checkpoint')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=96_000_000)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--smoke', action='store_true', help='run a wiring check with small budgets')
    parser.add_argument('--self-play-steps', type=int, help='maximum learner actions per self-play phase')
    parser.add_argument('--restart-on-failure', action='store_true',
                        help='restart a failed cycle from its last promoted checkpoint with a fresh seed')
    parser.add_argument('--screen-margin', type=int, default=SCREEN_MARGIN,
                        help='minimum net goals in self-play screening (default: %(default)s)')
    parser.add_argument('--confirm-margin', type=int, default=CONFIRM_MARGIN,
                        help='minimum net goals in self-play confirmation (default: %(default)s)')
    parser.add_argument('--bank-margin', type=int, default=BANK_MARGIN,
                        help='minimum net goals in post-bank evaluation (default: %(default)s)')
    parser.add_argument('--physics-backend', choices=('cpu', 'mjx'), default='cpu')
    parser.add_argument('--physics-device', choices=('gpu', 'cpu'),
                        help='MJX device, defaults to gpu')
    parser.add_argument('--simulators', type=int, default=1, help='parallel training tables per learner')
    parser.add_argument('--bank-workers', type=int, help='override the main cycle bank table count')
    parser.add_argument('--bank-batch-steps', type=int, help='total bank actions per PPO rollout')
    args = parser.parse_args(argv)
    # Reject inconsistent command-line options.
    if args.seed < 0:
        parser.error('--seed must be nonnegative')
    if args.self_play_steps is not None and (args.self_play_steps < 1 or args.stage != 'cycle'):
        parser.error('--self-play-steps must be positive and applies only to the main cycle')
    if args.restart_on_failure and (args.stage != 'cycle' or args.smoke):
        parser.error('--restart-on-failure requires a full cycle run')
    margins = args.screen_margin, args.confirm_margin, args.bank_margin
    # Margins must be reachable within one gate suite and only override the main cycle.
    if not all(1 <= margin <= Settings().gate_rallies for margin in margins):
        parser.error('screening, confirmation, and bank margins must be between 1 and 80')
    if args.stage != 'cycle' and margins != (SCREEN_MARGIN, CONFIRM_MARGIN, BANK_MARGIN):
        parser.error('margin overrides apply only to the main cycle')
    # Simulator, bank rollout and physics options must be consistent.
    if (args.simulators < 1 or (args.bank_workers is not None and args.bank_workers < 1)
            or (args.bank_batch_steps is not None and args.bank_batch_steps < 1)):
        parser.error('simulator counts and bank batch steps must be positive')
    if args.stage == 'defense' and (args.bank_workers not in (None, 1) or args.bank_batch_steps is not None):
        parser.error('bank rollout options apply only to the main cycle')
    if args.physics_backend == 'cpu' and args.physics_device is not None:
        parser.error('--physics-device requires --physics-backend mjx')
    physics_device = args.physics_device or 'gpu'
    # Fail fast if the MJX device is unavailable.
    if args.physics_backend == 'mjx':
        from decision_making.physics.mjx_physics import MjxKernels
        try:
            MjxKernels(physics_device)
        except RuntimeError as exc:
            parser.error(str(exc))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = str(validate_device(args.device))
    defaults = Settings.smoke() if args.smoke else Settings()
    if args.stage == 'defense' and not args.smoke:  # match recorded defense manifests
        # These cycle-only fields were recorded in existing defense manifests.
        defaults = replace(defaults, self_play_steps=2_097_152, gate_rallies=30)
    settings = replace(defaults, self_play_steps=args.self_play_steps or defaults.self_play_steps,
                       restart_on_failure=args.restart_on_failure,
                       screen_margin=args.screen_margin, confirm_margin=args.confirm_margin,
                       bank_margin=args.bank_margin,
                       bank_workers=args.bank_workers or args.simulators,
                       bank_batch_steps=args.bank_batch_steps, simulators=args.simulators,
                       physics_backend=args.physics_backend, physics_device=physics_device)
    source = checkpoint(args.starter.expanduser().resolve())
    if Path(source['path']) == STARTER and source['sha256'] != STARTER_SHA256:  # bundled starter must be unchanged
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
        # Drop default-valued newer options so older run manifests still match.
        if not args.restart_on_failure:
            del recorded_settings['restart_on_failure']
        if margins[:2] == (SCREEN_MARGIN, CONFIRM_MARGIN):
            # Default-margin run manifests predate these two options.
            del recorded_settings['screen_margin'], recorded_settings['confirm_margin']
        if args.bank_margin == BANK_MARGIN:  # default bank margin
            del recorded_settings['bank_margin']
        if settings.bank_workers == 1 and args.bank_batch_steps is None:  # default bank rollout
            del recorded_settings['bank_workers'], recorded_settings['bank_batch_steps']
        if args.simulators == 1:  # default simulator count
            del recorded_settings['simulators']
        if args.physics_backend == 'cpu':  # default physics backend
            del recorded_settings['physics_backend'], recorded_settings['physics_device']
        identity = dict(version=9 if args.stage == 'cycle' else 8,
                        stage=args.stage, source=source, seed=args.seed, smoke=args.smoke,
                        device=device, settings=recorded_settings)
        if manifest.exists() and read(manifest) != identity:  # refuse to mix runs
            parser.error('Output directory belongs to a different run')
        frozen_path = root / 'starter.pt'
        # First run: copy the starter into the run folder atomically, then write the manifest.
        if not manifest.exists():
            temporary = root / 'starter.pt.tmp'
            shutil.copyfile(source['path'], temporary)
            if checksum(temporary) != source['sha256']:  # source changed mid-copy
                raise ValueError('Source checkpoint changed while freezing it')
            temporary.replace(frozen_path)
            write(manifest, identity)
        starter = dict(path=str(frozen_path), sha256=source['sha256'])
        if checksum(frozen_path) != starter['sha256']:  # frozen copy must be intact
            raise ValueError('Frozen starter checkpoint changed')
        summary = root / 'summary.json'
        if not summary.exists():  # skip if the run already finished
            run = run_cycle if args.stage == 'cycle' else run_defense
            write(summary, run(root, starter, settings, device, args.smoke, args.seed))
        print(f'{args.stage}: {summary}', flush=True)


# Run as a script.
if __name__ == '__main__':
    main()

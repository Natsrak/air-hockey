# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Compare physics backends on bounded Task 533 training phases."""
import argparse
from pathlib import Path
import socket
from time import perf_counter

import mujoco
import torch

from decision_making.cluster.experiments import write
from .train_campaign5 import STARTER, STARTER_SHA256, Settings, checkpoint, train_phase


def benchmark(output, starter, backend, physics_device, *, seed, actions, simulators, bank_batch):
    """Time both Campaign 5 training phases on one backend and save the report."""
    record = checkpoint(starter)
    # Only the frozen starter checkpoint gives comparable timings.
    if record['sha256'] != STARTER_SHA256:
        raise ValueError('Benchmark requires the frozen Campaign 4 task 533 checkpoint')
    output.mkdir(parents=True, exist_ok=True)
    # Refuse to mix results into an existing run.
    if any(output.iterdir()):
        raise ValueError('Use a fresh benchmark output directory')
    settings = Settings(
        self_play_steps=actions, bank_steps=actions, simulators=simulators,
        bank_workers=simulators, bank_batch_steps=bank_batch,
        physics_backend=backend, physics_device=physics_device,
    )
    report = dict(
        host=socket.gethostname(), backend=backend,
        physics_device=physics_device if backend == 'mjx' else 'cpu', ppo_device='cpu',
        mujoco=mujoco.__version__, ppo_version=torch.__version__,
        starter=record, simulators=simulators, seed=seed, actions_per_phase=actions,
        bank_batch_steps=bank_batch, phases={},
    )
    # Record the JAX device and version for MJX runs.
    if backend == 'mjx':
        from decision_making.physics.mjx_physics import MjxKernels
        engines = MjxKernels(physics_device)
        report['jax_device'] = engines.device.device_kind
        report['jax'] = engines.jax.__version__
    # Time the self-play phase, then the bank phase.
    for index, phase in enumerate(('self_play', 'banks')):
        batches = []

        def save_batch(count, collect_s, update_s):
            """Record one PPO batch's collection and update timings."""
            batch = dict(actions=count, collect_seconds=collect_s, update_seconds=update_s)
            batches.append(batch)
            print(phase, f'batch {len(batches)}', batch, flush=True)

        began = perf_counter()
        result = train_phase(output / phase, record, record if phase == 'self_play' else None,
                             phase=phase, seed=seed + index, settings=settings, device='cpu',
                             smoke=False, batch_observer=save_batch)
        elapsed = perf_counter() - began
        assert sum(batch['actions'] for batch in batches) == actions
        later = batches[1:]
        report['phases'][phase] = dict(
            actions=actions, elapsed_seconds=elapsed, actions_per_second=actions / elapsed,
            later_collection_actions_per_second=(
                sum(batch['actions'] for batch in later) / sum(batch['collect_seconds'] for batch in later)
                if later else None),
            batches=batches, outcomes=result['outcomes'], checkpoint=result['checkpoint'],
        )
        write(output / 'benchmark.json', report)
        print(phase, f'{actions / elapsed:.2f} actions/s end to end', flush=True)
    return report


def main(argv=None):
    """Parse benchmark options and run it deterministically."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backend', choices=('cpu', 'mjx'))
    parser.add_argument('--physics-device', choices=('gpu', 'cpu'), default='gpu')
    parser.add_argument('--starter', type=Path, default=STARTER)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=884_000_000)
    parser.add_argument('--actions', type=int, default=8192)
    parser.add_argument('--simulators', type=int, default=8)
    parser.add_argument('--bank-batch-steps', type=int, default=4096)
    args = parser.parse_args(argv)
    # Counts must be positive and the seed nonnegative.
    if args.seed < 0 or min(args.actions, args.simulators, args.bank_batch_steps) < 1:
        parser.error('steps and simulators must be positive and the seed must be nonnegative')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    benchmark(args.output.resolve(), args.starter.resolve(), args.backend, args.physics_device,
              seed=args.seed, actions=args.actions, simulators=args.simulators,
              bank_batch=args.bank_batch_steps)


# Run as a script.
if __name__ == '__main__':
    main()

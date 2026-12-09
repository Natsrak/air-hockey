# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Motion-free NumPy actor benchmark. Compatible with Python 3.6 on Jetson."""
import os

# Set before importing NumPy; one BLAS thread avoids oversubscribing perception.
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'

import argparse
import hashlib
import json
import platform
try:
    import resource
except ImportError:  # Windows: peak RSS is not reported there
    resource = None
import time
from pathlib import Path
import numpy as np
from decision_making.hardware.policy import Policy


def benchmark(policy_path, observations_path, iterations=10000, warmup=1000, label='standalone'):
    """Time actor inference over recorded observations and report latency percentiles."""
    # Enforce a statistically meaningful sample size
    if iterations < 10000 or warmup < 1:
        raise ValueError('Require at least 10000 decisions and positive warmup')
    policy = Policy(policy_path)
    with np.load(str(observations_path), allow_pickle=False) as data:
        observations = data['observations'].copy()
    # Recorded observations must fit the policy's input size
    if (observations.ndim != 2 or len(observations) == 0
            or observations.shape[1] != policy.observation_size
            or not np.isfinite(observations).all()):
        raise ValueError('Recorded observations do not match policy')
    # Untimed warmup so caches and allocations settle
    for i in range(warmup):
        policy.predict(observations[i % len(observations)])
    timings = np.empty(iterations)
    # Timed decisions, cycling through the recording
    for i in range(iterations):
        observation = observations[i % len(observations)]
        start = time.perf_counter()
        policy.predict(observation)
        timings[i] = (time.perf_counter() - start) * 1000
    p50, p95, p99 = np.percentile(timings, [50, 95, 99]).tolist()
    # Peak RSS: unavailable on Windows; bytes on macOS, KiB on Linux
    if resource is None:
        rss_bytes = None
    else:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_bytes = rss if platform.system() == 'Darwin' else rss * 1024
    budget = policy.meta['control_period'] * 1000 * .25
    return dict(label=label, platform=platform.platform(), machine=platform.machine(),
                python=platform.python_version(), numpy=np.__version__,
                policy_sha256=hashlib.sha256(Path(policy_path).read_bytes()).hexdigest(),
                observations_sha256=hashlib.sha256(Path(observations_path).read_bytes()).hexdigest(),
                iterations=iterations, warmup=warmup, recorded_observations=len(observations),
                latency_ms=dict(median=p50, p95=p95, p99=p99, maximum=float(timings.max())),
                process_peak_rss_bytes=rss_bytes, control_period_ms=policy.meta['control_period']*1000,
                p99_budget_ms=budget, p99_pass=p99 < budget,
                measured_scope='Actor inference only; excludes perception, transport, and motion',
                hardware_commands_sent=0)


def main():
    """Run the benchmark from the command line and save the JSON result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy', type=Path)
    parser.add_argument('observations', type=Path)
    parser.add_argument('--iterations', type=int, default=10000)
    parser.add_argument('--warmup', type=int, default=1000)
    parser.add_argument('--label', default='standalone')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = benchmark(args.policy, args.observations, args.iterations, args.warmup, args.label)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':  # run as a script
    main()

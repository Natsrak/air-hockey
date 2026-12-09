# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Shared experiment contracts and subprocess execution (trusted checkpoints only)."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]
# Trained checkpoints live in the repository's top-level models/ folder (beside src/).
# cluster/upload.sh copies that folder next to decision_making/ on the cluster.
MODELS = next((path for path in (REPO.parent / 'models', REPO / 'models') if path.is_dir()),
              REPO.parent / 'models')


def read(path):
    """Load a JSON file."""
    return json.loads(Path(path).read_text())


def write(path, value):
    """Write JSON atomically via a temporary file (NaN not allowed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(value):
    """SHA-256 of a JSON value with sorted keys."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def checksum(path):
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_fingerprint():
    """Hash the simulator, RL and cluster sources so a campaign can detect code changes."""
    files = {}
    folders = ('decision_making/cluster', 'decision_making/rl', 'decision_making/physics',
               'decision_making/hardware', 'refactor/air_hockey_control')
    # Hash every source file under the frozen folders
    for folder in folders:
        source = REPO / folder
        for path in sorted(source.rglob('*')):
            # Downloaded policy staging is generated data, never frozen source.
            if folder == 'decision_making/hardware' and 'testable_models' in path.relative_to(source).parts:
                continue
            # Only code, models and configs count
            if path.is_file() and path.suffix in ('.py', '.xml', '.json', '.stl'):
                files[str(path.relative_to(REPO))] = checksum(path)
    return digest(files)


def initialization(source=None, reset_exploration=False):
    """Describe how a run starts: from scratch, or transferred from a hashed checkpoint."""
    # No source checkpoint means training from scratch
    if source is None:
        if reset_exploration:
            raise ValueError('reset-exploration requires a source checkpoint')
        return dict(mode='scratch', source=None, source_sha256=None, reset_exploration=False)
    source = str(Path(source).expanduser().resolve())
    return dict(mode='transfer', source=source, source_sha256=checksum(source),
                reset_exploration=reset_exploration)


def source_config(init):
    """Load the training config stored in a verified source checkpoint."""
    import torch
    # The source must be the checkpoint hashed at preparation
    if checksum(init['source']) != init['source_sha256']:
        raise ValueError('Source checkpoint changed since preparation')
    return torch.load(init['source'], map_location='cpu', weights_only=False)['config']


def final_metrics(run, total_steps):
    """Return a finished run's last evaluation row, checking it covers the full budget."""
    summary = read(Path(run) / 'summary.json')
    # The run must have trained its whole budget
    if summary['environment_steps'] != total_steps:
        raise ValueError('Trial did not finish its training budget')
    with (Path(run) / 'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    # The last metrics row must be the final evaluation
    if not rows or int(rows[-1]['environment_steps']) != total_steps:
        raise ValueError('Missing final evaluation')
    import math
    result = {key: float(value) for key, value in rows[-1].items() if value != ''}
    # Reject NaN or infinite metrics
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError('Nonfinite final metrics')
    return result


def checkpoint_state(path, expected_hash=None):
    """Load a trusted checkpoint, optionally checking its hash and format."""
    import io
    import torch
    data = Path(path).read_bytes()
    # Hash the bytes actually loaded
    if expected_hash is not None and hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError('Checkpoint checksum mismatch')
    state = torch.load(io.BytesIO(data), map_location='cpu', weights_only=False)
    # Only format version 1 is understood
    if state.get('format_version') != 1:
        raise ValueError('Unsupported checkpoint format')
    return state


def resume_configuration(state, total_steps):
    """Return a checkpoint's config extended to a larger total step budget."""
    from decision_making.rl.train_ppo import _resolve_config
    config = _resolve_config(state['config'], checkpoint=True)
    # The new budget must extend, not shorten, training
    if (type(total_steps) is not int or total_steps <= state['environment_steps']
            or total_steps < config['training']['total_steps']):
        raise ValueError('New total_steps must exceed completed steps and not decrease the original budget')
    config['training']['total_steps'] = total_steps
    return config


def result_from_run(run, config, init, elapsed=None):
    """Verify a finished run against its config and lineage and build its candidate record."""
    from decision_making.rl.train_ppo import _resolve_config
    run = Path(run).resolve()
    checkpoint = run / 'checkpoints/latest.pt'
    state = checkpoint_state(checkpoint)
    summary = read(run / 'summary.json')
    # Checkpoint, run config and summary must all agree
    if _resolve_config(state['config'], checkpoint=True) != _resolve_config(config) or _resolve_config(read(run / 'config.json')) != _resolve_config(config):
        raise ValueError('Run/checkpoint configuration mismatch')
    if any(state[k] != summary[k] for k in ('environment_steps', 'update_count')):
        raise ValueError('Run/checkpoint counters mismatch')
    starting = 0
    # A resume must continue the exact source checkpoint
    if init['mode'] == 'resume':
        source = checkpoint_state(init['source'], init['source_sha256'])
        if resume_configuration(source, config['training']['total_steps']) != _resolve_config(config):
            raise ValueError('Resume changed configuration')
        metadata = read(run / 'metadata.json')
        if Path(metadata.get('resumed_from') or '').resolve() != Path(init['source']).resolve():
            raise ValueError('Resume provenance does not match source checkpoint')
        if state.get('transfer_provenance') != source.get('transfer_provenance'):
            raise ValueError('Resume transfer lineage differs from source checkpoint')
        starting = source['environment_steps']
        if state['update_count'] < source['update_count']:
            raise ValueError('Resume update count decreased')
    finished = state['environment_steps']
    # Early stopping is preserved for extensions; a normally saved early stop is complete.
    if finished != config['training']['total_steps']:
        if init['mode'] != 'resume' or summary['stop_reason'] != 'target_success_rate_reached':
            raise ValueError('Run did not finish its training budget')
    # This session's step count must match the resume gap
    if summary.get('session_environment_steps', finished-starting) != finished-starting:
        raise ValueError('Resume session step count mismatch')
    # A resume that trained nothing keeps the source's metrics
    if finished == starting and init['mode'] == 'resume':
        metrics = copy.deepcopy(init['source_candidate']['metrics'])
    else:
        metrics = final_metrics(run, finished)
    inherited = 0
    item = state.get('transfer_provenance')
    # Sum steps inherited through the whole transfer chain
    while item:
        inherited += item['source_environment_steps']
        item = item.get('parent_transfer')
    return dict(format_version=2, config=config, initialization=init, run_directory=str(run),
        checkpoint=str(checkpoint), checkpoint_sha256=checksum(checkpoint), metrics=metrics,
        seed=config['seed'], elapsed_seconds=elapsed if elapsed is not None else summary['elapsed_seconds'],
        target_steps=finished, starting_steps=starting, final_steps=finished,
        newly_trained_steps=finished-starting, inherited_steps=inherited,
        slurm_job_id=os.environ.get('SLURM_JOB_ID'))


def run_experiment(config, init, root, device='cpu', *, evaluation_config=None):
    """Execute scratch, transfer, or explicit checkpoint-preserving resume."""
    from decision_making.rl.train_ppo import _resolve_config
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    config = _resolve_config(copy.deepcopy(config))
    # Matched-random starts from an untrained checkpoint with this exact config
    if init['mode'] == 'matched-random':
        state = checkpoint_state(init['source'], init['source_sha256'])
        if (state['environment_steps'] != 0 or state['update_count'] != 0
                or state['agent']['optimizer']['state'] or _resolve_config(state['config']) != config):
            raise ValueError('Matched random initialization must be an unchanged zero-step checkpoint')
    # Fresh runs train the full budget; resumes may only extend it
    if init['mode'] != 'resume':
        config['early_stopping']['enabled'] = False
    else:
        state = checkpoint_state(init['source'], init['source_sha256'])
        if resume_configuration(state, config['training']['total_steps']) != config:
            raise ValueError('Resume may change only total_steps')
    # Transfer keeps the source network (comparisons must already match it)
    if init['mode'] == 'transfer':
        if evaluation_config is None:
            config['network'] = source_config(init)['network']
        elif config['network']['hidden_sizes'] != source_config(init)['network']['hidden_sizes']:
            raise ValueError('Comparison initialization architecture changed')
    write(root / 'config.json', config)
    # Save a separate evaluation config when one is given
    if evaluation_config is not None:
        evaluation_config = _resolve_config(evaluation_config)
        write(root / 'evaluation_config.json', evaluation_config)
    started = time.monotonic()
    resume = Path(init['source']) if init['mode'] in ('resume', 'matched-random') else None
    with (root / 'training.log').open('w') as log:
        # Transfer: build the initialized checkpoint first, then train from it
        if init['mode'] == 'transfer':
            command = [sys.executable, '-u', '-m', 'decision_making.rl.transfer',
                       '--source', init['source'], '--target-config', str(root / 'config.json'),
                       '--output-dir', str(root / 'initialization')]
            # Pass optional transfer seeds through
            for key, flag in [('critic_seed', '--critic-seed'), ('diagnostic_seed_start', '--diagnostic-seed-start')]:
                if key in init:
                    command += [flag, str(init[key])]
            # Optionally reset the policy's exploration noise
            if init['reset_exploration']:
                command.append('--reset-exploration')
            subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
            resume = root / 'initialization/initialized.pt'
            config = read(root / 'initialization/config.json')
            provenance = read(root / 'initialization/transfer.json')
            # The source must not have changed underneath the transfer
            if provenance['source_sha256'] != init['source_sha256']:
                raise ValueError('Source checkpoint changed during initialization')
            write(root / 'config.json', config)
        command = [sys.executable, '-u', '-m', 'decision_making.rl.train_ppo',
                   '--config', str(root / 'config.json'), '--output-root', str(root / 'runs'),
                   '--device', device]
        # Optional evaluation config and starting checkpoint
        if evaluation_config is not None:
            command += ['--evaluation-config', str(root/'evaluation_config.json')]
        if resume:
            command += ['--resume', str(resume)]
        subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
    runs = list((root / 'runs').iterdir())
    # Each experiment produces exactly one run directory
    if len(runs) != 1:
        raise ValueError('Expected one training run')
    run = runs[0]
    result = result_from_run(run, config, init, time.monotonic()-started)
    # Tag the result with the evaluation suite it was scored on
    if evaluation_config is not None:
        from decision_making.rl.evaluate import evaluation_context
        result['evaluation_context'] = evaluation_context(evaluation_config)
        result['evaluation_suite_id'] = digest(result['evaluation_context'])
    write(root / 'result.json', result)
    return result


def ranked_candidates(candidates, count):
    """Deduplicate sampled configurations within their initialization lineage."""
    selected, seen = [], set()
    # Best score first (match ties broken by score difference), then by ID
    for item in sorted(candidates, key=lambda x: (-x['score'],
            -x['metrics'].get('mean_score_difference', 0.) if x['config']['environment'] == 'match_2d' else 0., x['id'])):
        config = copy.deepcopy(item['config'])
        config.pop('seed', None)
        key = digest(dict(config=config, initialization=item['initialization']))
        # Keep only the best seed of each config
        if key not in seen:
            seen.add(key)
            selected.append(item)
        # Stop once enough are chosen
        if len(selected) == count:
            break
    return selected

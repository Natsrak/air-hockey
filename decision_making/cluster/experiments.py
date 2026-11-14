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


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_fingerprint():
    files = {}
    for folder in ('cluster', 'rl', 'physics', 'hardware'):
        for path in sorted((REPO / 'decision_making' / folder).rglob('*')):
            if path.is_file() and path.suffix in ('.py', '.xml', '.json', '.stl'):
                files[str(path.relative_to(REPO))] = checksum(path)
    return digest(files)


def initialization(source=None, reset_exploration=False):
    if source is None:
        if reset_exploration:
            raise ValueError('reset-exploration requires a source checkpoint')
        return dict(mode='scratch', source=None, source_sha256=None, reset_exploration=False)
    source = str(Path(source).expanduser().resolve())
    return dict(mode='transfer', source=source, source_sha256=checksum(source),
                reset_exploration=reset_exploration)


def source_config(init):
    import torch
    if checksum(init['source']) != init['source_sha256']:
        raise ValueError('Source checkpoint changed since preparation')
    return torch.load(init['source'], map_location='cpu', weights_only=False)['config']


def final_metrics(run, total_steps):
    summary = read(Path(run) / 'summary.json')
    if summary['environment_steps'] != total_steps:
        raise ValueError('Trial did not finish its training budget')
    with (Path(run) / 'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows or int(rows[-1]['environment_steps']) != total_steps:
        raise ValueError('Missing final evaluation')
    import math
    result = {key: float(value) for key, value in rows[-1].items() if value != ''}
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError('Nonfinite final metrics')
    return result


def run_experiment(config, init, root, device='cpu'):
    """Fresh run or fresh transfer initialization; never resume a sweep trial."""
    from decision_making.rl.train_ppo import _resolve_config
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    config = _resolve_config(copy.deepcopy(config))
    config['early_stopping']['enabled'] = False
    if init['mode'] == 'transfer':
        config['network'] = source_config(init)['network']
    write(root / 'config.json', config)
    started = time.monotonic()
    resume = None
    with (root / 'training.log').open('w') as log:
        if init['mode'] == 'transfer':
            command = [sys.executable, '-u', '-m', 'decision_making.rl.transfer',
                       '--source', init['source'], '--target-config', str(root / 'config.json'),
                       '--output-dir', str(root / 'initialization')]
            if init['reset_exploration']:
                command.append('--reset-exploration')
            subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
            resume = root / 'initialization/initialized.pt'
            config = read(root / 'initialization/config.json')
            provenance = read(root / 'initialization/transfer.json')
            if provenance['source_sha256'] != init['source_sha256']:
                raise ValueError('Source checkpoint changed during initialization')
            write(root / 'config.json', config)
        command = [sys.executable, '-u', '-m', 'decision_making.rl.train_ppo',
                   '--config', str(root / 'config.json'), '--output-root', str(root / 'runs'),
                   '--device', device]
        if resume:
            command += ['--resume', str(resume)]
        subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
    runs = list((root / 'runs').iterdir())
    if len(runs) != 1:
        raise ValueError('Expected one training run')
    run = runs[0]
    metrics = final_metrics(run, config['training']['total_steps'])
    checkpoint = run / 'checkpoints/latest.pt'
    # Ancestor steps follow the actual checkpoint lineage, not all search expenditure.
    inherited_steps = 0
    if init['mode'] == 'transfer':
        item = read(root / 'initialization/transfer.json')
        while item:
            inherited_steps += item['source_environment_steps']
            item = item.get('parent_transfer')
    result = dict(config=config, initialization=init, run_directory=str(run),
                  checkpoint=str(checkpoint), checkpoint_sha256=checksum(checkpoint),
                  metrics=metrics, seed=config['seed'], elapsed_seconds=time.monotonic()-started,
                  target_steps=config['training']['total_steps'], inherited_steps=inherited_steps,
                  slurm_job_id=os.environ.get('SLURM_JOB_ID'))
    write(root / 'result.json', result)
    return result


def ranked_candidates(candidates, count):
    """Deduplicate sampled configurations within their initialization lineage."""
    selected, seen = [], set()
    for item in sorted(candidates, key=lambda x: (-x['score'], x['id'])):
        config = copy.deepcopy(item['config'])
        config.pop('seed', None)
        key = digest(dict(config=config, initialization=item['initialization']))
        if key not in seen:
            seen.add(key)
            selected.append(item)
        if len(selected) == count:
            break
    return selected

"""Persistent Optuna workers around the existing PPO command; run from repo root."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def sample_config(trial, base, space):
    config = copy.deepcopy(base)
    for path, spec in space.items():
        section, key = path.split('.')
        if section not in ('ppo', 'network') or key not in config[section]:
            raise ValueError(f'Unsupported search parameter: {path}')
        spec = dict(spec)
        kind = spec.pop('type')
        if kind == 'categorical':
            # JSON strings allow architectures to be portable categorical values.
            choices = spec.pop('choices')
            encoded = [json.dumps(value, sort_keys=True) for value in choices]
            value = json.loads(trial.suggest_categorical(path, encoded))
        elif kind == 'float':
            value = trial.suggest_float(path, **spec)
        elif kind == 'int':
            value = trial.suggest_int(path, **spec)
        else:
            raise ValueError(f'Unknown distribution: {kind}')
        config[section][key] = value
    return config


def final_score(run, metric, total_steps):
    summary = json.loads((run / 'summary.json').read_text())
    if summary['environment_steps'] != total_steps:
        raise ValueError('Trial did not finish its training budget')
    with (run / 'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows or int(rows[-1]['environment_steps']) != total_steps:
        raise ValueError('Missing final evaluation')
    value = float(rows[-1][metric])
    if not math.isfinite(value):
        raise ValueError(f'Nonfinite final {metric}')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('decision_making/rl/configs/return_2d.json'))
    parser.add_argument('--space', type=Path, default=Path('decision_making/cluster/search_space.json'))
    parser.add_argument('--output-root', type=Path, default=Path('decision_making/runs/sweeps'))
    parser.add_argument('--study-name', default='ppo')
    parser.add_argument('--storage-url', default=os.environ.get('OPTUNA_STORAGE_URL'),
                        help='PostgreSQL/MySQL URL for concurrent multi-node workers')
    parser.add_argument('--journal', type=Path, help='Single-host journal; default under output root')
    parser.add_argument('--trials', type=int, default=5, help='Additional trials per worker invocation')
    parser.add_argument('--total-steps', type=int, default=200000)
    parser.add_argument('--metric', choices=['mean_return', 'success_rate'], default='mean_return')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--export-best', type=Path, help='Export a completed winner and exit')
    args = parser.parse_args()
    if args.trials < 1 or args.total_steps < 1:
        parser.error('trials and total-steps must be positive')
    if args.storage_url and args.journal:
        parser.error('choose storage-url or journal, not both')
    import optuna
    from decision_making.rl.train_ppo import load_config, _resolve_config, validate_device

    base = load_config(args.config)
    base['training']['total_steps'] = args.total_steps
    base['early_stopping']['enabled'] = False
    space = json.loads(args.space.read_text())
    # Prevent accidental mixing of tasks, budgets, objectives or search spaces.
    contract = dict(base=base, space=space, metric=args.metric, version=1)
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:16]
    study_name = f'{args.study_name}-{digest}'
    root = args.output_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.storage_url:
        if args.storage_url.startswith('sqlite:'):
            parser.error('Use PostgreSQL/MySQL for multi-node storage, or a single-host journal')
        storage = optuna.storages.RDBStorage(args.storage_url, heartbeat_interval=60,
                                            grace_period=180)
    else:
        from optuna.storages.journal import JournalFileBackend
        journal = (args.journal or root / 'journal.log').expanduser().resolve()
        journal.parent.mkdir(parents=True, exist_ok=True)
        storage = optuna.storages.JournalStorage(JournalFileBackend(str(journal)))
    study = optuna.create_study(study_name=study_name, storage=storage,
        direction='maximize', load_if_exists=True,
        sampler=optuna.samplers.TPESampler(constant_liar=True),
        pruner=optuna.pruners.NopPruner())
    print(f'Study: {study_name}', flush=True)
    if args.export_best:
        winner = study.best_trial
        args.export_best.parent.mkdir(parents=True, exist_ok=True)
        args.export_best.write_text(json.dumps(winner.user_attrs['resolved_config'], indent=2) + '\n')
        print(f'Exported trial {winner.number}, {args.metric}={winner.value} to {args.export_best}')
        return
    validate_device(args.device)

    def objective(trial):
        config = _resolve_config(sample_config(trial, base, space))
        trial_root = root / study_name / f'trial_{trial.number:06d}'
        trial_root.mkdir(parents=True, exist_ok=False)
        config_path = trial_root / 'config.json'
        config_path.write_text(json.dumps(config, indent=2) + '\n')
        (trial_root / 'contract.json').write_text(json.dumps(contract, indent=2) + '\n')
        trial.set_user_attr('resolved_config', config)
        trial.set_user_attr('artifact_directory', str(trial_root))
        trial.set_user_attr('slurm_job_id', os.environ.get('SLURM_JOB_ID'))
        command = [sys.executable, '-u', '-m', 'decision_making.rl.train_ppo',
                   '--config', str(config_path), '--output-root', str(trial_root / 'runs'),
                   '--device', args.device]
        with (trial_root / 'training.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        runs = list((trial_root / 'runs').iterdir())
        if len(runs) != 1:
            raise ValueError('Expected exactly one training run per trial')
        trial.set_user_attr('run_directory', str(runs[0]))
        return final_score(runs[0], args.metric, args.total_steps)

    # A failing child marks FAIL and stops this worker so configuration errors are visible.
    study.optimize(objective, n_trials=args.trials, n_jobs=1, gc_after_trial=True)


if __name__ == '__main__':
    main()

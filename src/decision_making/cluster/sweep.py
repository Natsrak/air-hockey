# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Persistent Optuna workers around the existing PPO command; run from repo root."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path


def sample_config(trial, base, space):
    """Copy the base config and fill each searched ppo/network value from the trial."""
    config = copy.deepcopy(base)
    # Draw one value per search-space entry
    for path, spec in space.items():
        section, key = path.split('.')
        if section not in ('ppo', 'network') or key not in config[section]:  # only existing ppo/network keys may be searched
            raise ValueError(f'Unsupported search parameter: {path}')
        spec = dict(spec)
        kind = spec.pop('type')
        # Sample by distribution type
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
    """Final evaluation metric of a finished training run."""
    from .experiments import final_metrics
    return final_metrics(run, total_steps)[metric]


def run_sweep(base, space, root, *, study_name='ppo', trials=5, total_steps=None,
              metric=None, device='cpu', init=None, storage_url=None, journal=None,
              export_only=False):
    """Run Optuna trials of the PPO trainer on shared storage and export completed trials as candidates."""
    import optuna
    from .experiments import (initialization, source_config, code_fingerprint, digest,
                              run_experiment, write)
    from decision_making.rl.train_ppo import _resolve_config, validate_device
    base = _resolve_config(copy.deepcopy(base))
    if total_steps is None:  # default to the config's step budget
        total_steps = base['training']['total_steps']
    init = init or initialization()
    # Transfer runs keep the parent's network, so it cannot be searched
    if init['mode'] == 'transfer':
        if any(key.startswith('network.') for key in space):  # network entries in the search space
            raise ValueError('Transfer sweeps inherit architecture; remove network search parameters')
        base['network'] = source_config(init)['network']
    base['training']['total_steps'] = total_steps
    base['early_stopping']['enabled'] = False
    metric = metric or ('success_rate' if (base['environment'].startswith('interception') or base['environment'] == 'match_2d') else 'mean_return')
    if total_steps < 1 or trials < 1:  # reject empty sweeps
        raise ValueError('trials and total_steps must be positive')
    contract = dict(base=base, space=space, metric=metric, initialization=init,
                    code_fingerprint=code_fingerprint(), version=2)
    name = f'{study_name}-{digest(contract)[:16]}'
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Shared database storage, or a journal file by default
    if storage_url:
        if journal or storage_url.startswith('sqlite:'):  # SQLite and journal settings conflict
            raise ValueError('Use PostgreSQL/MySQL or a journal, not both; SQLite is unsupported')
        storage = optuna.storages.RDBStorage(storage_url, heartbeat_interval=60, grace_period=180)
    else:
        from optuna.storages.journal import JournalFileBackend
        journal = Path(journal or root / 'journal.log').expanduser().resolve()
        journal.parent.mkdir(parents=True, exist_ok=True)
        storage = optuna.storages.JournalStorage(JournalFileBackend(str(journal)))
    study = optuna.create_study(study_name=name, storage=storage, direction='maximize',
        load_if_exists=True, sampler=optuna.samplers.TPESampler(constant_liar=True),
        pruner=optuna.pruners.NopPruner())
    print(f'Study: {name}', flush=True)

    def objective(trial):
        """Train one sampled config and return its score."""
        config = _resolve_config(sample_config(trial, base, space))
        trial_root = root / name / f'trial_{trial.number:06d}'
        trial.set_user_attr('resolved_config', config)
        trial.set_user_attr('artifact_directory', str(trial_root))
        trial.set_user_attr('initialization', init)
        trial.set_user_attr('slurm_job_id', os.environ.get('SLURM_JOB_ID'))
        result = run_experiment(config, init, trial_root, device)
        write(trial_root / 'contract.json', contract)
        # Copy run provenance onto the trial
        for key in ('run_directory', 'checkpoint', 'checkpoint_sha256', 'metrics', 'seed',
                    'elapsed_seconds', 'target_steps', 'inherited_steps'):
            trial.set_user_attr(key, result[key])
        value = result['metrics'][metric]
        # Match wins tie-break on score difference
        if base['environment'] == 'match_2d' and metric == 'success_rate':
            # Bounded secondary score cannot outweigh one win in the fixed suite.
            import math
            value += math.atan(result['metrics']['mean_score_difference']) / math.pi / base['training']['evaluation_episodes']
        return value

    # Export-only mode skips training and just reads the study
    if not export_only:
        validate_device(device)
        study.optimize(objective, n_trials=trials, n_jobs=1, gc_after_trial=True)
    candidates = []
    # Collect every completed trial as a candidate
    for trial in study.trials:
        if trial.state != optuna.trial.TrialState.COMPLETE:  # skip failed or running trials
            continue
        a = trial.user_attrs
        candidates.append(dict(id=f'{name}:{trial.number}', score=a['metrics'][metric] if base['environment'] == 'match_2d' else trial.value,
            config=a['resolved_config'], initialization=a['initialization'],
            **{k: a[k] for k in ('checkpoint', 'checkpoint_sha256', 'metrics', 'seed',
                'run_directory', 'elapsed_seconds', 'target_steps', 'inherited_steps')}))
    write(root / 'candidates.json', dict(format_version=1, study_name=name,
                                       contract=contract, candidates=candidates))
    return candidates


def main():
    """Parse arguments, run or reopen the sweep, and optionally export the best config or a shortlist."""
    from .experiments import initialization, read, write, ranked_candidates
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('decision_making/rl/configs/return_2d.json'))
    parser.add_argument('--space', type=Path, default=Path('decision_making/cluster/search_space.json'))
    parser.add_argument('--output-root', type=Path, default=Path('decision_making/runs/sweeps'))
    parser.add_argument('--study-name', default='ppo')
    parser.add_argument('--storage-url', default=os.environ.get('OPTUNA_STORAGE_URL'))
    parser.add_argument('--journal', type=Path)
    parser.add_argument('--source-checkpoint', type=Path)
    parser.add_argument('--reset-exploration', action='store_true')
    parser.add_argument('--trials', type=int, default=5)
    parser.add_argument('--total-steps', type=int, help='Override training.total_steps from the config')
    parser.add_argument('--metric', choices=['mean_return', 'success_rate'])
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--export-best', type=Path)
    parser.add_argument('--export-shortlist', type=Path)
    parser.add_argument('--top-k', type=int, default=3)
    args = parser.parse_args()
    if args.top_k < 1:  # need at least one candidate
        parser.error('top-k must be positive')
    candidates = run_sweep(read(args.config), read(args.space), args.output_root,
        study_name=args.study_name, trials=args.trials, total_steps=args.total_steps,
        metric=args.metric, device=args.device,
        init=initialization(args.source_checkpoint, args.reset_exploration),
        storage_url=args.storage_url, journal=args.journal,
        export_only=bool(args.export_best or args.export_shortlist))
    # Export the ranked winners when requested
    if args.export_best or args.export_shortlist:
        if not candidates:  # nothing finished yet
            parser.error('No completed trials to export')
        ranked = ranked_candidates(candidates, args.top_k)
        if args.export_best:  # best config plus its initialization
            write(args.export_best, ranked[0]['config'])
            # Preserve the trainer-compatible JSON and add required transfer provenance beside it.
            write(args.export_best.with_suffix('.initialization.json'), ranked[0]['initialization'])
        if args.export_shortlist:  # top-k shortlist
            write(args.export_shortlist, dict(format_version=1, candidates=ranked))


# Run as a script
if __name__ == '__main__':
    main()

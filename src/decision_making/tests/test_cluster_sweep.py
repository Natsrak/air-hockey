# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Tiny real PPO sweeps: persistence, isolation, export, and invalid results."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

from decision_making.cluster.sweep import final_score


def test_final_score_rejects_incomplete_and_nonfinite(tmp_path):
    (tmp_path / 'summary.json').write_text(json.dumps({'environment_steps': 3}))
    with pytest.raises(ValueError, match='budget'):
        final_score(tmp_path, 'mean_return', 4)
    (tmp_path / 'summary.json').write_text(json.dumps({'environment_steps': 4}))
    (tmp_path / 'metrics.csv').write_text('environment_steps,mean_return\n4,nan\n')
    with pytest.raises(ValueError, match='Nonfinite'):
        final_score(tmp_path, 'mean_return', 4)


def test_real_sweep_resume_and_export(tmp_path):
    optuna = pytest.importorskip('optuna')
    from decision_making.rl.train_ppo import DEFAULT_CONFIG, load_config
    config = load_config(DEFAULT_CONFIG)
    config['environment_kwargs']['episode_seconds'] = .04
    config['ppo'].update(rollout_steps=4, batch_size=2, update_epochs=1)
    config['training'].update(evaluation_episodes=2, evaluate_every_updates=1)
    base = tmp_path / 'base.json'
    base.write_text(json.dumps(config))
    space = tmp_path / 'space.json'
    space.write_text(json.dumps({'ppo.learning_rate': {
        'type': 'float', 'low': .0001, 'high': .001, 'log': True}}))
    root = tmp_path / 'results'
    command = [sys.executable, '-m', 'decision_making.cluster.sweep',
               '--config', str(base), '--space', str(space), '--output-root', str(root),
               '--trials', '1', '--total-steps', '8']
    repo = Path(__file__).resolve().parents[2]
    for _ in range(2):
        subprocess.run(command, cwd=repo, check=True, capture_output=True, text=True)
    from optuna.storages.journal import JournalFileBackend
    storage = optuna.storages.JournalStorage(JournalFileBackend(str(root / 'journal.log')))
    summaries = optuna.get_all_study_summaries(storage)
    assert len(summaries) == 1
    study = optuna.load_study(study_name=summaries[0].study_name, storage=storage)
    assert len(study.trials) == 2
    assert all(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    assert len({t.user_attrs['run_directory'] for t in study.trials}) == 2
    for trial in study.trials:
        run = Path(trial.user_attrs['run_directory'])
        assert (run / 'checkpoints/latest.pt').exists()
        with (run / 'metrics.csv').open() as stream:
            assert trial.value == float(list(csv.DictReader(stream))[-1]['mean_return'])
    exported = tmp_path / 'best.json'
    subprocess.run(command + ['--export-best', str(exported)], cwd=repo,
                   check=True, capture_output=True, text=True)
    winner = load_config(exported)
    assert winner == study.best_trial.user_attrs['resolved_config']
    assert winner['training']['total_steps'] == 8
    assert winner['early_stopping']['enabled'] is False


def test_shell_upload_and_training_argument_forwarding(tmp_path):
    import os
    repo = Path(__file__).resolve().parents[2]
    # Record commands without connecting to a host or starting training.
    for tool in ('rsync', 'srun'):
        executable = tmp_path / tool
        executable.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
        executable.chmod(0o755)
    env = dict(os.environ, PATH=f'{tmp_path}:{os.environ["PATH"]}',
               REPO_ROOT=str(repo), PYTHON=sys.executable)
    upload = ['bash', 'decision_making/cluster/upload.sh', 'user@cluster', '/shared/user/ECE459']
    for extra in ([], ['--dry-run']):
        result = subprocess.run(upload + extra, cwd=repo, env=env,
                                check=True, capture_output=True, text=True)
        assert 'user@cluster:/shared/user/ECE459/' in result.stdout
        assert ('--dry-run' in result.stdout) == bool(extra)
    result = subprocess.run(['bash', 'decision_making/cluster/train.sbatch',
                             '--config', 'a path with spaces.json'], cwd=repo, env=env,
                            check=True, capture_output=True, text=True)
    assert result.stdout.splitlines()[-2:] == ['--config', 'a path with spaces.json']
    env['SLURM_ARRAY_TASK_COUNT'] = '2'
    env.pop('OPTUNA_STORAGE_URL', None)
    result = subprocess.run(['bash', 'decision_making/cluster/sweep.sbatch'],
                            cwd=repo, env=env, capture_output=True, text=True)
    assert result.returncode == 2
    assert 'OPTUNA_STORAGE_URL' in result.stderr

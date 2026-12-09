# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Campaign contracts and an actual small CPU transfer campaign."""
import copy
from pathlib import Path

import numpy as np
import pytest

from decision_making.cluster import campaign, pool
from decision_making.cluster.experiments import (REPO, checksum, code_fingerprint, digest,
                                                initialization, read, write)


def tiny_config(tmp_path):
    c = read(REPO / 'decision_making/cluster/campaign.json')
    c.update(pilot_steps=4, confirmation_seeds=[101, 102])
    for kind in ('interception', 'return'):
        item = c[kind]
        config = read(REPO / item['config'])
        config['environment_kwargs']['episode_seconds'] = 3.0
        config['network']['hidden_sizes'] = [8, 8]
        config['ppo'].update(rollout_steps=4, batch_size=2, update_epochs=1)
        item.update(config=config, space={'ppo.learning_rate': {'type': 'categorical', 'choices': [.0003]}},
                    search_trials=1, search_steps=4, confirm_steps=4, top_k=1)
        item['selection'].update(max_size=1, min_size=1, tolerance=10.)
    c['interception']['selection']['min_success_rate'] = 0.
    c['return'].update(scratch_trials=1, scratch_top_k=1)
    # Smoke policies are deliberately untrained. Production defaults stay strict.
    c['return']['selection'].update(min_return=-10., max_conceded_rate=10.)
    for kind in ('development', 'validation', 'test'):
        c['evaluation'][kind]['episodes'] = 3
    c['evaluation'].update(probe_limit=16, bootstrap_samples=20)
    path = tmp_path / 'campaign.json'
    write(path, c)
    return path


def test_seed_ranges_and_schedule(tmp_path):
    path = tiny_config(tmp_path)
    c = campaign.resolve_campaign(path)
    schedule = pool.schedule(dict(seed_start=100, episodes=300))
    assert [sum(x['shot_type'] == k for x in schedule) for k in ('direct', 'left_bank', 'right_bank')] == [120, 90, 90]
    assert schedule == pool.schedule(dict(seed_start=100, episodes=300))
    c['evaluation']['test'] = c['evaluation']['validation']
    write(path, c)
    with pytest.raises(ValueError, match='overlap'):
        campaign.resolve_campaign(path)


def selection_fixture():
    candidates = [dict(id=str(i), policy_sha256=str(i), validation={
        'mean_return': 1-i*.02, 'success_rate': 1-i*.02, 'goal_conceded_rate': .1}) for i in range(4)]
    return dict(config={'environment': 'return_2d'}, candidates=candidates,
                distances=[[0, .1, .8, .9], [.1, 0, .2, .3], [.8, .2, 0, .1], [.9, .3, .1, 0]])


def test_selection_diversity_duplicates_and_empty():
    e = selection_fixture()
    rules = dict(min_return=0., max_conceded_rate=.25, tolerance=.1, max_size=3, min_size=3)
    e['candidates'][3]['policy_sha256'] = '0'
    selected = pool.select_candidates(e, rules)
    assert [x['id'] for x in selected['selected']] == ['0', '2', '1']
    assert selected['excluded']['3'] == 'duplicate policy weights'
    assert selected['target_met']
    rules['min_return'] = 10.
    assert pool.select_candidates(e, rules)['selected'] == []
    assert not pool.select_candidates(e, rules)['target_met']


def test_failure_retry_and_immutable_preparation(tmp_path, monkeypatch):
    path = tiny_config(tmp_path)
    root = tmp_path / 'run'
    first = campaign.prepare(path, root, 'pilot')
    before = (root / 'pilot/tasks.json').read_bytes()
    assert first == campaign.prepare(path, root, 'pilot')
    assert before == (root / 'pilot/tasks.json').read_bytes()
    def fail(*args, **kwargs):
        raise RuntimeError('deliberate child failure')
    monkeypatch.setattr(campaign, 'run_experiment', fail)
    with pytest.raises(RuntimeError):
        campaign.run_task(root, 'pilot', 0)
    with pytest.raises(ValueError, match='retry'):
        campaign.run_task(root, 'pilot', 0)
    with pytest.raises(RuntimeError):
        campaign.run_task(root, 'pilot', 0, retry=True)
    assert len(campaign.attempts(root, 'pilot', 0)) == 2
    assert campaign.status(root)['pilot']['tasks'][0]['state'] == 'failed'
    with pytest.raises(ValueError, match='all tasks'):
        campaign.collect(root, 'pilot')
    with pytest.raises(ValueError, match='prerequisite'):
        campaign.prepare(path, root, 'interception-search')
    c = read(path)
    c['pilot_steps'] += 1
    write(path, c)
    with pytest.raises(ValueError, match='changed'):
        campaign.prepare(path, root, 'pilot')


def test_interface_validation(tmp_path):
    c = campaign.resolve_campaign(tiny_config(tmp_path))
    a = c['interception']['config']
    b = copy.deepcopy(a)
    b['environment_kwargs']['frame_skip'] += 1
    with pytest.raises(ValueError, match='period'):
        pool.validate_interface(a, b)
    with pytest.raises(ValueError, match='interface'):
        pool.validate_interface(a, c['return']['config'])


def test_real_campaign(tmp_path):
    pytest.importorskip('optuna')
    from decision_making.rl.evaluate import load_agent
    path = tiny_config(tmp_path)
    root = tmp_path / 'run'
    frozen_pool = None
    for stage in campaign.STAGES:
        manifest = campaign.prepare(path, root, stage)
        for i in range(len(manifest['tasks'])):
            campaign.run_task(root, stage, i)
        result = campaign.collect(root, stage)
        assert result == campaign.collect(root, stage)
        if stage == 'interception-confirm':
            assert {x['seed'] for x in result['candidates']} == {101, 102}
        if stage == 'return-confirm':
            candidates = result['candidates']
            assert {x['initialization']['mode'] for x in candidates} == {'scratch', 'transfer'}
            for x in candidates:
                assert x['target_steps'] == 4
                assert x['inherited_steps'] == (4 if x['initialization']['mode'] == 'transfer' else 0)
        if stage == 'pool':
            frozen_pool = (root / 'pool/export/pool.json').read_bytes()
            assert result['target_met']
            for candidate in result['candidates']:
                agent, config = load_agent(Path(candidate['checkpoint']))
                assert config['environment'] == 'return_2d'
                assert checksum(candidate['checkpoint']) == candidate['checkpoint_sha256']
    assert frozen_pool == (root / 'pool/export/pool.json').read_bytes()
    with pytest.raises(ValueError, match='Completed'):
        campaign.run_task(root, 'pilot', 0)
    # All candidates were evaluated under precisely the same episode schedule.
    evaluation = read(root / 'pool/task_0000/attempt_0000/evaluation/evaluation.json')
    schedules = [[(r['seed'], r['shot_type']) for r in read(x['episode_records'])] for x in evaluation['candidates']]
    assert all(s == schedules[0] for s in schedules)
    assert evaluation['probe_count'] <= 16
    assert np.allclose(evaluation['distances'], np.array(evaluation['distances']).T)


def test_summary_and_fingerprint_identity(tmp_path, monkeypatch):
    pytest.importorskip('optuna')
    from decision_making.cluster import experiments
    from decision_making.cluster.sweep import run_sweep
    records = [dict(episode_return=v, success=v > 0, goals_scored=int(v > 0),
                    goals_conceded=int(v < 0), timeout=False, contacted=True,
                    successful_return=v > 0, length=2, shot_type='direct') for v in [1., -1.]]
    result = pool.summarize(records, 20)
    assert result['mean_return'] == 0.
    assert result['goal_conceded_rate'] == .5
    assert result['by_shot']['direct']['success_rate'] == .5
    assert result['bootstrap_95_percent_intervals']['mean_return'][0] <= 0
    source = tmp_path / 'parent.pt'
    source.write_bytes(b'first')
    first = initialization(source)
    source.write_bytes(b'second')
    assert initialization(source)['source_sha256'] != first['source_sha256']
    c = campaign.resolve_campaign(tiny_config(tmp_path))
    names = []
    for fingerprint, steps in [('code-a', 4), ('code-b', 4), ('code-b', 5)]:
        monkeypatch.setattr(experiments, 'code_fingerprint', lambda: fingerprint)
        root = tmp_path / f'study_{len(names)}'
        run_sweep(c['interception']['config'], {}, root, total_steps=steps, export_only=True)
        names.append(read(root / 'candidates.json')['study_name'])
    assert len(set(names)) == 3


def test_missing_checkpoint_and_empty_export(tmp_path):
    from decision_making.cluster.pool import evaluate_candidates, export_pool
    c = campaign.resolve_campaign(tiny_config(tmp_path))
    with pytest.raises(FileNotFoundError):
        evaluate_candidates([dict(id='missing', checkpoint=str(tmp_path / 'absent.pt'),
                                  checkpoint_sha256='absent')], c['interception']['config'],
                            c['evaluation']['validation'], tmp_path / 'missing_eval')
    empty = dict(config=c['interception']['config'], candidates=[], distances=[])
    exported = export_pool(empty, c['interception']['selection'], tmp_path / 'empty_pool')
    assert not exported['target_met']
    assert exported['selected'] == []
    assert read(tmp_path / 'empty_pool/pool.json') == exported


def test_campaign_shell_dispatch(tmp_path):
    import os
    import subprocess
    import sys
    executable = tmp_path / 'srun'
    executable.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    executable.chmod(0o755)
    env = dict(os.environ, PATH=f'{tmp_path}:{os.environ["PATH"]}',
               REPO_ROOT=str(REPO), PYTHON=sys.executable, SLURM_ARRAY_TASK_ID='2')
    result = subprocess.run(['bash', 'decision_making/cluster/campaign.sbatch',
                             '--root', '/a path/campaign', '--stage', 'pilot'],
                            cwd=REPO, env=env, capture_output=True, text=True, check=True)
    assert result.stdout.splitlines()[-5:] == ['run-task', '--root', '/a path/campaign', '--stage', 'pilot']
    c = campaign.resolve_campaign(tiny_config(tmp_path))
    command = campaign.submission_command(Path('/a path/campaign'), 'pilot', 2, c)
    assert '--array=0-1%1' in command
    assert "'/a path/campaign'" in command


def test_transfer_study_identity_and_architecture_guard(tmp_path):
    pytest.importorskip('optuna')
    from decision_making.rl.train_ppo import make_env, save_checkpoint
    from decision_making.rl.ppo_agent import PPOAgent
    from decision_making.cluster.sweep import run_sweep
    from decision_making.cluster.experiments import source_config
    c = campaign.resolve_campaign(tiny_config(tmp_path))
    config = c['interception']['config']
    env = make_env(config)
    try:
        agent = PPOAgent(env.observation_space.shape[0], env.action_space.shape[0], config)
    finally:
        env.close()
    source = tmp_path / 'source.pt'
    names = []
    previous = None
    for step in (4, 8):
        save_checkpoint(source, agent, config, environment_steps=step, update_count=1,
                        best_success_rate=0.)
        init = initialization(source)
        root = tmp_path / f'study_{step}'
        run_sweep(c['return']['config'], {}, root, init=init, total_steps=4, export_only=True)
        names.append(read(root / 'candidates.json')['study_name'])
        if previous:
            with pytest.raises(ValueError, match='changed'):
                source_config(previous)
        previous = init
    assert names[0] != names[1]
    with pytest.raises(ValueError, match='architecture'):
        run_sweep(c['return']['config'], {'network.hidden_sizes': {'type': 'categorical', 'choices': [[16, 16]]}},
                  tmp_path / 'bad', init=init, export_only=True)

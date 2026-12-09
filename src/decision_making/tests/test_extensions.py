# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Real resume, standalone import, and frozen pool handoff workflows."""
import copy
from pathlib import Path
import shutil

import pytest
import torch

from decision_making.cluster import campaign, extensions
from decision_making.cluster.experiments import (read, write, checksum, initialization,
    run_experiment, checkpoint_state, resume_configuration, result_from_run)
from decision_making.tests.test_campaign import tiny_config


@pytest.fixture
def source(tmp_path):
    config_path = tiny_config(tmp_path)
    c = campaign.resolve_campaign(config_path)
    root = tmp_path / 'original'
    root.mkdir()
    write(root / 'campaign.json', c)
    config = campaign.task_config(c, 'interception', 4, 101)
    result = run_experiment(config, initialization(), tmp_path / 'source_run')
    result.update(id='interception-confirm:0', score=result['metrics']['success_rate'])
    attempt = root / 'interception-confirm/task_0000/attempt_0000'
    write(attempt / 'status.json', dict(state='complete', attempt=str(attempt)))
    write(attempt / 'result.json', dict(candidates=[result]))
    write(root / 'interception-confirm/collected.json', campaign.training_collection('interception-confirm', [result]))
    return root, result, config_path


def test_extension_resume_and_workflow(source, tmp_path):
    old, candidate, config_path = source
    before = Path(candidate['checkpoint']).read_bytes()
    root = tmp_path / 'extended'
    extensions.extend(old, 'interception-confirm', [0], 8, root, {'concurrency': 2})
    frozen = (root / 'campaign.json').read_bytes()
    extensions.extend(old, 'interception-confirm', [0], 8, root, {'concurrency': 2})
    assert (root / 'campaign.json').read_bytes() == frozen
    with pytest.raises(ValueError, match='different'):
        extensions.extend(old, 'interception-confirm', [0], 12, root, {'concurrency': 2})
    task = read(root / 'extension/tasks.json')['tasks'][0]
    assert task['initialization']['mode'] == 'resume'
    saved = checkpoint_state(candidate['checkpoint'])
    assert task['config'] == resume_configuration(saved, 8)
    # Exercise the trainer loader directly to verify restored optimizer/counters.
    from decision_making.rl.train_ppo import make_env, load_checkpoint
    from decision_making.rl.ppo_agent import PPOAgent
    env = make_env(task['config'])
    try:
        agent = PPOAgent(env.observation_space.shape[0], env.action_space.shape[0], task['config'])
        counters = load_checkpoint(Path(candidate['checkpoint']), agent, task['config'])
        assert counters['environment_steps'] == 4
        assert agent.optimizer.state_dict()['state']
        for key, value in agent.network.state_dict().items():
            torch.testing.assert_close(value, saved['agent']['network'][key])
    finally:
        env.close()
    output = campaign.run_task(root, 'extension', 0)
    resumed = output['candidates'][0]
    assert resumed['starting_steps'] == resumed['newly_trained_steps'] == 4
    assert resumed['final_steps'] == resumed['target_steps'] == 8
    assert checkpoint_state(resumed['checkpoint'])['update_count'] > saved['update_count']
    assert Path(candidate['checkpoint']).read_bytes() == before
    assert not (root / 'extension/task_0000/attempt_0000/training/initialization').exists()
    summary = campaign.collect(root, 'extension')
    assert summary['newly_trained_steps'] == 4
    for stage in ('validation', 'selection'):
        campaign.prepare(None, root, stage)
        campaign.run_task(root, stage, 0)
        campaign.collect(root, stage)
    selection = read(root / 'selection/collected.json')
    assert selection['candidates']
    campaign.report(root)
    with pytest.raises(ValueError, match='Completed'):
        campaign.run_task(root, 'extension', 0)
    # Real from-pool -> return transfer trial, with upstream artifacts removed.
    pytest.importorskip('optuna')
    target = tmp_path / 'return_campaign'
    extensions.from_pool(selection['pool'], config_path, target)
    manifest = read(target / 'return-search/tasks.json')
    assert len(manifest['tasks']) == 2
    assert manifest['tasks'][0]['initialization']['mode'] == 'transfer'
    assert manifest['tasks'][1]['initialization']['mode'] == 'scratch'
    pool_path = Path(selection['pool'])
    parent = Path(read(pool_path)['selected'][0]['checkpoint'])
    parent.rename(parent.with_suffix('.moved'))
    output = campaign.run_task(target, 'return-search', 0)
    assert output['candidates'][0]['config']['environment'] == 'return_2d'
    assert output['candidates'][0]['inherited_steps'] == 8


def test_extension_preserves_evaluation_context(source, tmp_path, capsys):
    old, candidate, _ = source
    stage = 'interception-confirm'
    evaluation_config = copy.deepcopy(candidate['config'])
    evaluation_config['training']['evaluation_seed_start'] += 10
    evaluation_config['training']['evaluation_episodes'] = 3
    result = run_experiment(candidate['config'], initialization(), tmp_path / 'explicit_eval',
                            evaluation_config=evaluation_config)
    result.update(id=candidate['id'], score=result['metrics']['success_rate'])
    write(old / stage / 'collected.json', campaign.training_collection(stage, [result]))
    manifest = old / stage / 'tasks.json'
    write(manifest, {'tasks': [{'evaluation_config': evaluation_config}]})

    root = tmp_path / 'preserved_eval'
    extensions.extend(old, stage, [0], 8, root, {'cpus': 8, 'concurrency': 0})
    submission = capsys.readouterr().out.split()
    assert '--cpus-per-task=8' in submission
    assert '--array=0-0' in submission
    task = read(root / 'extension/tasks.json')['tasks'][0]
    assert task['evaluation_config'] == evaluation_config
    resumed = campaign.run_task(root, 'extension', 0)['candidates'][0]
    assert resumed['evaluation_context'] == result['evaluation_context']
    assert resumed['newly_trained_steps'] == 4

    evaluation_config['training']['evaluation_seed_start'] += 1
    write(manifest, {'tasks': [{'evaluation_config': evaluation_config}]})
    with pytest.raises(ValueError, match='does not match the checkpoint context'):
        extensions.extend(old, stage, [0], 8, tmp_path / 'wrong_eval')


def test_import_standalone(source, tmp_path):
    old, candidate, _ = source
    directory = tmp_path / 'standalone'
    task = directory / 'task_0'
    config = resume_configuration(checkpoint_state(candidate['checkpoint']), 8)
    init = dict(mode='resume', source=candidate['checkpoint'],
                source_sha256=candidate['checkpoint_sha256'], source_candidate=candidate)
    result = run_experiment(config, init, task)
    write(task / 'source.json', candidate)
    output = tmp_path / 'imported'
    before = checksum(result['checkpoint'])
    extensions.import_runs(directory, old, output)
    extensions.import_runs(directory, old, output)
    imported = campaign.stage_result(output, 'extension')['candidates'][0]
    assert imported['newly_trained_steps'] == 4
    assert imported['checkpoint'] == result['checkpoint']
    assert checksum(imported['checkpoint']) == before
    assert campaign.status(output)['extension']['imported']
    campaign.prepare(None, output, 'validation')
    metadata_path = Path(result['run_directory']) / 'metadata.json'
    metadata = read(metadata_path)
    metadata['resumed_from'] = '/wrong/checkpoint.pt'
    write(metadata_path, metadata)
    with pytest.raises(ValueError, match='provenance'):
        extensions.import_runs(directory, old, tmp_path / 'bad_import')
    metadata['resumed_from'] = candidate['checkpoint']
    write(metadata_path, metadata)
    (task / 'runs/ambiguous').mkdir()
    with pytest.raises(ValueError, match='exactly one'):
        extensions.import_runs(directory, old, tmp_path / 'ambiguous_import')
    assert not (tmp_path / 'ambiguous_import').exists()


def test_invalid_requests_and_preserved_early_stopping(source, tmp_path):
    old, candidate, _ = source
    for indices, budget in [([0, 0], 8), ([99], 8), ([0], 4), ([-1], 8)]:
        with pytest.raises(ValueError):
            extensions.extend(old, 'interception-confirm', indices, budget, tmp_path / 'bad')
        assert not (tmp_path / 'bad').exists()
    state = checkpoint_state(candidate['checkpoint'])
    state['config']['early_stopping']['enabled'] = True
    assert resume_configuration(state, 8)['early_stopping']['enabled']
    Path(candidate['checkpoint']).write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='changed|checksum'):
        extensions.extend(old, 'interception-confirm', [0], 8, tmp_path / 'bad')


def test_old_result_cost_defaults():
    result = campaign.training_collection('old', [dict(target_steps=10, inherited_steps=20, elapsed_seconds=1.)])
    assert result['newly_trained_steps'] == 10
    assert result['starting_steps'] == 0


def test_resource_defaults_and_submission(tmp_path):
    from decision_making.cluster.extensions import resources
    c = {'device': 'cuda:0', 'slurm': dict(partition='compsci-gpu', cpus=8, mem_gb=16,
         time='02:00:00', concurrency=3, gres='gpu:1')}
    handoff = resources(copy.deepcopy(c), {'cpus': 2}, reset=False)
    assert handoff['device'] == 'cuda:0'
    assert handoff['slurm']['gres'] == 'gpu:1'
    extension = resources(copy.deepcopy(c), {'concurrency': 2})
    assert extension['device'] == 'cpu'
    command = campaign.submission_command(tmp_path / 'a space', 'extension', 6, extension)
    assert '--array=0-5%2' in command
    assert '--cpus-per-task=2' in command
    assert '--stage extension' in command
    with pytest.raises(ValueError):
        resources(copy.deepcopy(c), {'cpus': 0})


def test_resume_preserves_satisfied_early_stop(source, tmp_path):
    _, candidate, _ = source
    state = checkpoint_state(candidate['checkpoint'])
    state['config']['early_stopping'].update(enabled=True, minimum_steps=0,
        target_success_rate=0., consecutive_evaluations=1)
    state['early_stopping_streak'] = 1
    checkpoint = tmp_path / 'already_satisfied.pt'
    torch.save(state, checkpoint)
    init = dict(mode='resume', source=str(checkpoint), source_sha256=checksum(checkpoint),
                source_candidate=candidate)
    config = resume_configuration(state, 8)
    result = run_experiment(config, init, tmp_path / 'early_stop_run')
    assert result['config']['early_stopping']['enabled']
    assert result['newly_trained_steps'] == 0
    assert result['final_steps'] == result['starting_steps'] == 4
    assert result['metrics'] == candidate['metrics']

# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
import copy
from pathlib import Path

import numpy as np
import pytest

from decision_making.cluster.deep_velocity_curriculum import generate
from decision_making.cluster.experiments import checksum, read, write

VARIANTS = [(3, 64), (4, 64), (3, 128), (4, 128)]
KINDS = ('interception', 'return', 'match')


@pytest.fixture(scope='module')
def packages(tmp_path_factory):
    from decision_making.cluster.velocity_curriculum import generate as baseline
    root = tmp_path_factory.mktemp('deep_packages')
    result = {'baseline': baseline(root / 'baseline', curriculum=True)}
    for depth, width in VARIANTS:
        result[depth, width] = generate(root / f'd{depth}_w{width}', depth, width)
    return result


@pytest.mark.parametrize('depth,width', VARIANTS)
def test_architecture_is_only_campaign_change(packages, tmp_path, depth, width):
    from decision_making.cluster.campaign import resolve_campaign, task_config, build_tasks, prepare
    base = read(packages['baseline'] / 'campaign.json')
    generated = read(packages[depth, width] / 'campaign.json')
    resolved = resolve_campaign(packages[depth, width] / 'campaign.json')
    for kind in KINDS:
        stage = generated[kind]
        assert stage['config']['network']['hidden_sizes'] == [width] * depth
        assert stage['space']['network.hidden_sizes']['choices'] == [[width] * depth]
        assert resolved[kind]['config'] == stage['config']
        assert task_config(resolved, kind, 20480, 0)['network']['hidden_sizes'] == [width] * depth
        assert read(packages[depth, width] / f'{kind}.json') == stage['config']
        smoke = read(packages[depth, width] / f'{kind}_smoke.json')
        assert smoke['network']['hidden_sizes'] == [width] * depth
        assert smoke['training']['total_steps'] == 20480
        assert 'curriculum' in smoke
        assert smoke['curriculum']['reference_steps'] == 20480
        stage['config']['network'] = base[kind]['config']['network']
        stage['space']['network.hidden_sizes'] = base[kind]['space']['network.hidden_sizes']
    assert generated == base
    tasks = build_tasks(resolved, Path('unused'), 'pilot')
    assert all(t['config']['network']['hidden_sizes'] == [width] * depth for t in tasks)
    root = tmp_path / 'frozen_campaign'
    prepare(packages[depth, width] / 'campaign.json', root, 'pilot')
    frozen = read(root / 'campaign.json')
    for kind in KINDS:
        assert frozen[kind]['config']['network']['hidden_sizes'] == [width] * depth
        assert frozen[kind]['space']['network.hidden_sizes']['choices'] == [[width] * depth]


def test_generator_rejects_invalid_or_existing_destinations(packages, tmp_path):
    for depth, width in ((2, 64), (3, 32), (True, 128)):
        with pytest.raises(ValueError):
            generate(tmp_path / 'invalid', depth, width)
    assert not (tmp_path / 'invalid').exists()
    before = checksum(packages[3, 64] / 'campaign.json')
    with pytest.raises(FileExistsError):
        generate(packages[3, 64], 3, 64)
    assert checksum(packages[3, 64] / 'campaign.json') == before


def tiny_config(config):
    config = copy.deepcopy(config)
    config['execution'] = dict(rollout_workers=1, evaluation_workers=1)
    config['training'].update(total_steps=8, evaluation_episodes=1)
    config['environment_kwargs']['episode_seconds'] = .02
    config['ppo'].update(rollout_steps=4, update_epochs=1, batch_size=4)
    if 'curriculum' in config:
        config['curriculum']['reference_steps'] = 8
    return config


@pytest.mark.parametrize('depth,width', VARIANTS)
def test_deep_training_transfer_reload_and_export(packages, tmp_path, depth, width):
    import torch
    from decision_making.rl.train_ppo import train, make_env
    from decision_making.rl.evaluate import load_agent
    from decision_making.rl.transfer import transfer_checkpoint
    from decision_making.hardware.export_policy import export
    from decision_making.hardware.policy import Policy
    campaign = read(packages[depth, width] / 'campaign.json')
    parent = None
    for kind in KINDS:
        config = tiny_config(campaign[kind]['config'])
        initial = transfer_checkpoint(parent, config, tmp_path / (kind + '_init'), evaluation_episodes=1) if parent else None
        run = train(config, resume=initial, output_root=tmp_path / kind)
        parent = run / 'checkpoints/latest.pt'
        agent, saved = load_agent(parent)
        assert saved['network']['hidden_sizes'] == [width] * depth
        env = make_env(saved)
        try:
            obs, _ = env.reset(seed=12)
            np.testing.assert_array_equal(agent.predict(obs), agent.predict(obs))
            artifact = tmp_path / (kind + '.npz')
            result = export(parent, artifact)
            assert result['maximum_action_error'] <= 2e-6
            np.testing.assert_allclose(agent.predict(obs), Policy(artifact).predict(obs), atol=2e-6)
        finally:
            env.close()
        state = torch.load(parent, weights_only=False)
        if kind != 'interception':
            assert state['transfer_provenance']['source_config']['network']['hidden_sizes'] == [width] * depth


@pytest.fixture(scope='module')
def campaigns(packages, tmp_path_factory):
    from decision_making.rl.train_ppo import train
    root = tmp_path_factory.mktemp('comparison_campaigns')
    result = {}
    for name, package in (('v2', packages['baseline']), ('deep', packages[4, 128])):
        destination = root / name
        campaign = read(package / 'campaign.json')
        for kind, stage in zip(KINDS, ('parents', 'pool', 'match-pool')):
            cfg = tiny_config(campaign[kind]['config'])
            campaign[kind]['config'] = cfg
            run = train(cfg, output_root=destination / 'runs' / kind)
            checkpoint = run / 'checkpoints/latest.pt'
            candidate = dict(id='same-local-id', checkpoint=str(checkpoint),
                             checkpoint_sha256=checksum(checkpoint), run_directory=str(run),
                             newly_trained_steps=8, elapsed_seconds=1.)
            pool = destination / stage / 'export/pool.json'
            write(pool, dict(selected=[candidate]))
            write(destination / stage / 'collected.json', dict(stage=stage, pool=str(pool), candidates=[candidate]))
        for test, stage in (('test', 'pool'), ('match-test', 'match-pool')):
            write(destination / test / 'collected.json', dict(stage=test, selected_pool_sha256=checksum(destination / stage / 'export/pool.json')))
        write(destination / 'campaign.json', campaign)
        result[name] = destination
    return result


def test_comparison_mixed_architectures_and_immutable_inputs(campaigns, tmp_path):
    from decision_making.cluster.compare_velocity_campaigns import run
    files = [p for root in campaigns.values() for p in root.rglob('*') if p.is_file()]
    before = {str(p): checksum(p) for p in files}
    result = run(campaigns, 'v2', tmp_path / 'report', episodes=2)
    for kind in KINDS:
        candidates = result['evaluations'][kind]['candidates']
        assert len(candidates) == 2
        assert {c['id'] for c in candidates} == {'v2:same-local-id', 'deep:same-local-id'}
        assert {len(c['architecture']) for c in candidates} == {2, 4}
        assert all(c['total_parameters'] > c['actor_parameters'] for c in candidates)
        assert len(result['evaluations'][kind]['suite']) == 2
    for campaign in result['campaigns'].values():
        assert campaign['training_cost']['unique_runs'] == 3
        assert campaign['training_cost']['newly_trained_steps'] == 24
    assert 'mean_score_difference' in (tmp_path / 'report/comparison.md').read_text()
    assert {str(p): checksum(p) for p in files} == before


@pytest.mark.parametrize('mutation', ['incomplete', 'checksum', 'checkpoint', 'interface', 'duplicate', 'overlap', 'selection'])
def test_comparison_rejects_bad_inputs_before_evaluation(campaigns, tmp_path, monkeypatch, mutation):
    from decision_making.cluster import compare_velocity_campaigns as compare
    original_read = compare.read

    def changed_read(path):
        data = original_read(path)
        if Path(path).is_relative_to(campaigns['deep']):
            if mutation == 'incomplete' and str(path).endswith('match-test/collected.json'):
                raise FileNotFoundError(path)
            if mutation == 'checksum' and str(path).endswith('match-test/collected.json'):
                data['selected_pool_sha256'] = 'changed'
            if mutation == 'checkpoint' and 'parents' in Path(path).parts:
                for candidate in data.get('selected', data.get('candidates', [])):
                    candidate['checkpoint_sha256'] = 'changed'
            if mutation in ('duplicate', 'selection') and 'parents' in Path(path).parts:
                if 'selected' in data:
                    data['selected'].append(copy.deepcopy(data['selected'][0]))
                if mutation == 'duplicate' and 'candidates' in data:
                    data['candidates'].append(copy.deepcopy(data['candidates'][0]))
            if mutation == 'overlap' and Path(path).name == 'campaign.json':
                data['evaluation']['test']['seed_start'] = 60000
        return data

    monkeypatch.setattr(compare, 'read', changed_read)
    if mutation == 'interface':
        original_state = compare.checkpoint_state

        def changed_state(*args):
            state = original_state(*args)
            state['config']['interface_version'] = 6
            return state

        monkeypatch.setattr(compare, 'checkpoint_state', changed_state)
    monkeypatch.setattr(compare, 'evaluate_candidates', lambda *a, **k: pytest.fail('Evaluated invalid inputs'))
    output = tmp_path / 'bad_report'
    with pytest.raises((ValueError, FileNotFoundError)):
        compare.run(campaigns, 'v2', output, episodes=2)
    assert not output.exists()


def test_comparison_rejects_overlap_output_and_existing_output(campaigns, tmp_path):
    from decision_making.cluster.compare_velocity_campaigns import run
    with pytest.raises(ValueError, match='overlap'):
        run(campaigns, 'v2', tmp_path / 'overlap', seed_start=10000, episodes=2)
    with pytest.raises(ValueError, match='outside'):
        run(campaigns, 'v2', campaigns['v2'] / 'comparison', episodes=2)
    with pytest.raises(FileExistsError):
        run(campaigns, 'v2', tmp_path)


def test_cost_deduplicates_runs_and_ancestors(campaigns, tmp_path):
    from decision_making.cluster.compare_velocity_campaigns import training_cost
    pool = read(campaigns['deep'] / 'parents/collected.json')
    write(tmp_path / 'parents/collected.json', pool)
    write(tmp_path / 'confirmation/collected.json', pool)
    ancestor = dict(source_checkpoint=pool['candidates'][0]['checkpoint'])
    result = training_cost(tmp_path, [ancestor, ancestor])
    assert result['unique_runs'] == 1
    assert result['newly_trained_steps'] == 8


def test_common_evaluation_workers_load_each_architecture(campaigns, tmp_path):
    from decision_making.cluster.pool import evaluate_candidates
    common = read(campaigns['v2'] / 'campaign.json')['return']['config']
    common['execution']['evaluation_workers'] = 2
    candidates = []
    for name, root in campaigns.items():
        candidate = read(root / 'pool/collected.json')['candidates'][0]
        candidate['id'] = name
        candidates.append(candidate)
    result = evaluate_candidates(candidates, common, dict(seed_start=61000, episodes=2),
                                 tmp_path / 'parallel', probes=False, bootstrap_samples=10)
    assert len(result['candidates']) == 2

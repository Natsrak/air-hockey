# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Match transfer, evaluation contracts, and a real tiny imported-pool campaign."""
import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from decision_making.cluster import campaign, pool
from decision_making.cluster.experiments import REPO, checksum, read, write, ranked_candidates
from decision_making.cluster.extensions import from_pool
from decision_making.rl.train_ppo import load_config, make_env, train, load_checkpoint
from decision_making.rl.evaluate import load_agent, evaluate
from decision_making.rl.transfer import planned_xy_adapter, transfer_checkpoint


def tiny(name):
    c = load_config(REPO / f'decision_making/rl/configs/{name}.json')
    c['environment_kwargs']['episode_seconds'] = .06
    if name == 'return_2d':
        c['environment_kwargs']['scenario_mixture'] = {'possession': 1.}
    c['network']['hidden_sizes'] = [8, 8]
    c['ppo'].update(rollout_steps=4, batch_size=2, update_epochs=1)
    c['training'].update(total_steps=4, evaluation_episodes=2, evaluate_every_updates=1)
    return c


def test_workspace_transfer_and_serves(tmp_path):
    source = tiny('return_2d')
    target = tiny('match_2d')
    workspace = dict(bounds_m=[[.08, .6], [.18, .4]], margin_m=.01)
    source['environment_kwargs'].update(workspace=workspace, defense_y=.207645)
    target['environment_kwargs'].update(workspace=workspace, vary_serves=True)
    a, b = make_env(source), make_env(target)
    try:
        assert planned_xy_adapter(source, target, a, b)[0] == planned_xy_adapter(source, target, a, b)[1]
        obs, info = b.reset(seed=12, options={'server': 'robot'})
        again, repeated = b.reset(seed=12, options={'server': 'robot'})
        np.testing.assert_array_equal(obs, again)
        assert info['initial_serve_position'] == repeated['initial_serve_position']
        starts = []
        for seed in range(8):
            _, info = b.reset(seed=seed)
            starts.append(info['initial_serve_position'][0])
            assert np.all(np.asarray(b.park) >= b.bounds[:, 0])
            assert np.all(np.asarray(b.park) <= b.bounds[:, 1])
            assert np.all(np.asarray(b.opponent_park) >= b.opponent_bounds[:, 0])
            assert np.all(np.asarray(b.opponent_park) <= b.opponent_bounds[:, 1])
        assert len(set(starts)) == 8
        before = b.serve_positions['robot']
        b._serve('robot')
        assert before != b.serve_positions['robot']
    finally:
        a.close(); b.close()
    run = train(source, output_root=tmp_path / 'source')
    checkpoint = transfer_checkpoint(run / 'checkpoints/latest.pt', target, tmp_path / 'transfer')
    original, _ = load_agent(run / 'checkpoints/latest.pt')
    transferred, resolved = load_agent(checkpoint)
    for obs in np.random.default_rng(4).normal(size=(10, 12)).astype(np.float32):
        np.testing.assert_allclose(original.predict(obs), transferred.predict(obs), atol=1e-7)
    state = torch.load(checkpoint, weights_only=False)
    assert state['environment_steps'] == state['update_count'] == 0
    assert state['agent']['optimizer']['state'] == {}
    restored = load_checkpoint(checkpoint, transferred, resolved)
    assert restored['best_score_difference'] == state['transfer_provenance']['evaluation']['transferred_policy']['mean_score_difference']
    for change in ('limits', 'workspace', 'frame_skip'):
        bad = copy.deepcopy(target)
        if change == 'frame_skip':
            bad['environment_kwargs'][change] += 1
        elif change == 'limits':
            bad['environment_kwargs']['limits']['max_speed'] += .1
        else:
            bad['environment_kwargs']['workspace']['bounds_m'][0][0] += .01
        with pytest.raises(ValueError, match='matching'):
            transfer_checkpoint(run / 'checkpoints/latest.pt', bad, tmp_path / change)


def test_match_evaluation_and_selection():
    config = tiny('match_2d')
    from decision_making.rl.ppo_agent import PPOAgent
    env = make_env(config)
    try:
        agent = PPOAgent(12, 2, config)
        records = []
        evaluate(agent, env, range(4), episode_records=records)
        assert [r['initial_server'] for r in records] == ['robot', 'opponent'] * 2
        assert not any(r['timeout'] for r in records)
        summary = pool.summarize(records, 10)
        assert summary['draw_rate'] == 1
        assert set(summary['by_initial_server']) == {'robot', 'opponent'}
        assert sum(summary[k+'_rate'] for k in ('win', 'loss', 'draw')) == 1
    finally:
        env.close()
    candidates = [dict(id=str(i), policy_sha256=str(i), validation=dict(success_rate=w,
                        mean_score_difference=d)) for i, (w, d) in enumerate([(.6, 1), (.6, 2), (.5, 10)])]
    e = dict(config=config, candidates=candidates, distances=np.zeros((3, 3)).tolist())
    rules = dict(min_win_rate=.5, tolerance=.05, min_size=2, max_size=2)
    selected = pool.select_candidates(e, rules)
    assert [p['id'] for p in selected['selected']] == ['1', '0']
    rules['min_win_rate'] = .9
    assert not pool.select_candidates(e, rules)['target_met']


def test_imported_match_campaign(tmp_path):
    pytest.importorskip('optuna')
    source = tiny('return_2d')
    run = train(source, output_root=tmp_path / 'source')
    checkpoint = run / 'checkpoints/latest.pt'
    parent = dict(id='return:0', checkpoint=str(checkpoint), checkpoint_sha256=checksum(checkpoint))
    source_pool = tmp_path / 'return_pool.json'
    write(source_pool, dict(selected=[parent], target_met=True))
    c = read(REPO / 'decision_making/cluster/campaign.json')
    c.update(pilot_steps=4, confirmation_seeds=[101])
    c['return']['config'] = source
    c['match'] = dict(config=tiny('match_2d'), space={}, search_trials=1, scratch_trials=1,
        search_steps=4, confirm_steps=4, top_k=1, scratch_top_k=1,
        selection=dict(min_win_rate=0., tolerance=.05, min_size=1, max_size=2))
    c['match']['config']['environment_kwargs']['vary_serves'] = True
    for suite in c['evaluation'].values():
        if isinstance(suite, dict):
            suite['episodes'] = 2
    c['evaluation'].update(probe_limit=8, bootstrap_samples=10)
    path = tmp_path / 'config.json'
    write(path, c)
    root = tmp_path / 'campaign'
    from_pool(source_pool, path, root)
    frozen_source = checkpoint.read_bytes()
    for stage in campaign.MATCH_STAGES:
        manifest = campaign.prepare(None, root, stage)
        for i in range(len(manifest['tasks'])):
            campaign.run_task(root, stage, i)
        result = campaign.collect(root, stage)
        assert result == campaign.collect(root, stage)
        if stage == 'match-confirm':
            assert {p['initialization']['mode'] for p in result['candidates']} == {'scratch', 'transfer'}
        if stage == 'match-pool':
            frozen = Path(result['pool']).read_bytes()
            comparison = read(root / stage / 'comparison.json')
            assert comparison['scratch'] and comparison['transfer']
            assert all(row['initialization_evaluation'] is not None for rows in comparison.values() for row in rows)
    assert checkpoint.read_bytes() == frozen_source
    assert (root / 'match-pool/export/pool.json').read_bytes() == frozen
    report = read(root / 'match-test/test_report.json')
    assert report['selected_pool_sha256'] == checksum(root / 'match-pool/export/pool.json')
    assert campaign.status(root)['match-test']['collected']
    # A full campaign must finish return testing, and uses the pool, not test rankings.
    full = copy.deepcopy(read(root / 'campaign.json'))
    full.pop('workflow')
    with pytest.raises(ValueError, match='test'):
        campaign.build_tasks(full, root, 'match-pilot')
    write(root / 'test/collected.json', dict(candidates=[]))
    write(root / 'pool/collected.json', dict(candidates=[parent]))
    tasks = campaign.build_tasks(full, root, 'match-pilot')
    assert tasks[1]['initialization']['source'] == str(checkpoint)


def test_checkpoint_tiebreak_survives_resume(tmp_path, monkeypatch):
    import decision_making.rl.evaluate as evaluator
    config = tiny('match_2d')
    values = iter([(.5, 1.), (.5, 2.), (.5, 0.)])
    def fake_evaluate(*args, **kwargs):
        wins, difference = next(values)
        return dict(success_rate=wins, win_rate=wins, mean_score_difference=difference,
                    mean_return=difference, mean_length=1., timeout_rate=0.)
    monkeypatch.setattr(evaluator, 'evaluate', fake_evaluate)
    run = train(config, output_root=tmp_path / 'first')
    best = torch.load(run / 'checkpoints/best.pt', weights_only=False)
    assert best['best_score_difference'] == 2.
    assert best['environment_steps'] == 4
    config['training']['total_steps'] = 8
    resumed = train(config, resume=run / 'checkpoints/latest.pt', output_root=tmp_path / 'second')
    state = torch.load(resumed / 'checkpoints/latest.pt', weights_only=False)
    assert state['best_score_difference'] == 2.
    assert state['best_success_rate'] == .5


def test_match_defaults_and_candidate_ranking(tmp_path):
    c = read(REPO / 'decision_making/cluster/campaign.json')
    c['match'] = True
    path = tmp_path / 'campaign.json'
    write(path, c)
    resolved = campaign.resolve_campaign(path)
    assert resolved['match']['search_trials'] == resolved['return']['search_trials']
    assert resolved['match']['config']['environment_kwargs']['vary_serves'] is True
    assert resolved['match']['selection']['min_win_rate'] == .5
    candidates = []
    for i, (wins, margin) in enumerate([(.5, 2.), (.6, -1.), (.5, 3.)]):
        cfg = tiny('match_2d')
        cfg['ppo']['learning_rate'] *= (i+1)
        candidates.append(dict(id=str(i), score=wins, config=cfg, initialization={'mode': 'scratch'},
                               metrics=dict(mean_score_difference=margin)))
    assert [p['id'] for p in ranked_candidates(candidates, 3)] == ['1', '2', '0']


def test_frozen_campaign_keeps_legacy_limits(tmp_path):
    c = read(REPO / 'decision_making/cluster/campaign.json')
    for kind in ('interception', 'return'):
        c[kind]['config'] = read(REPO / c[kind]['config'])
        c[kind]['config']['environment_kwargs']['limits'] = dict(max_speed=1.5, max_acceleration=7.)
    c['code_fingerprint'] = 'old-code'
    c['match'] = True
    path = tmp_path / 'frozen.json'
    write(path, c)
    resolved = campaign.resolve_campaign(path)
    limits = resolved['match']['config']['environment_kwargs']['limits']
    assert limits['max_acceleration_x'] == limits['max_acceleration_y'] == 7.
    assert resolved['return']['config']['environment_kwargs']['limits'] == limits
    resolved['match']['config']['environment_kwargs']['limits']['max_speed'] = .5
    write(path, resolved)
    with pytest.raises(ValueError, match='matching'):
        campaign.resolve_campaign(path)


def test_scratch_recipe_ranking_requires_all_seeds():
    from decision_making.cluster.match_campaign import rank_recipes
    rows = [dict(id=f'{r}:{s}', recipe_id=r, seed=s,
                 metrics=dict(success_rate=w, mean_score_difference=0.))
            for r, values in [('lucky', [1., 0.]), ('steady', [.6, .6])]
            for s, w in zip([201, 202], values)]
    assert rank_recipes(rows, [201, 202])[0]['recipe_id'] == 'steady'
    with pytest.raises(ValueError, match='seed group'):
        rank_recipes(rows[:-1], [201, 202])
    with pytest.raises(ValueError, match='seed group'):
        rank_recipes(rows + rows[:1], [201, 202])


@pytest.mark.parametrize('mode', ['xy', 'xy_velocity', 'xy_velocity_time'])
@pytest.mark.parametrize('camera', [False, True], ids=['baseline', 'camera'])
def test_scratch_match_campaign_all_stages(tmp_path, mode, camera):
    from decision_making.cluster.match_campaign import generate_scratch
    generated = generate_scratch(tmp_path / 'generated')
    path = generated / mode / 'campaign.json'
    c = read(path)
    assert 'return' not in c and 'interception' not in c
    assert c['match']['recipes'] == read(generated / 'xy' / 'campaign.json')['match']['recipes']
    c['pilot_steps'] = 4
    c['match'].update(search_steps=4, confirm_steps=4)
    c['match']['recipes'] = c['match']['recipes'][:2]
    cfg = c['match']['config']
    if camera:
        from decision_making.rl.opponent_observations import DEFAULTS, SCHEMA
        legacy = make_env(cfg)
        cfg['observation_schema'] = SCHEMA
        cfg['environment_kwargs']['opponent_sensor'] = copy.deepcopy(DEFAULTS)
        sensed = make_env(cfg)
        try:
            def trajectory():
                expected, _ = legacy.reset(seed=11)
                obs, _ = sensed.reset(seed=11)
                samples = []
                for i in range(300):
                    np.testing.assert_array_equal(expected, obs[:12])
                    samples.append(obs[12:].copy())
                    if i == 150:
                        for env in (legacy, sensed):
                            env._serve('robot')
                        assert sensed.opponent_sensor.last_seen is None
                        assert legacy.serve_positions == sensed.serve_positions
                    action = np.zeros(legacy.action_space.shape, dtype=np.float32)
                    expected = legacy.step(action)[0]
                    obs = sensed.step(action)[0]
                return np.stack(samples)

            samples = trajectory()
            np.testing.assert_array_equal(samples, trajectory())
            assert set(samples[:, 2]) == {0., 1.}
        finally:
            sensed.close()
            legacy.close()
    cfg['environment_kwargs']['episode_seconds'] = .04
    cfg['training'].update(evaluate_every_updates=1, evaluation_episodes=2)
    cfg['network']['hidden_sizes'] = [8,8]
    cfg['ppo'].update(rollout_steps=4, batch_size=2, update_epochs=1)
    for recipe in c['match']['recipes']:
        recipe['ppo'] = copy.deepcopy(cfg['ppo'])
        recipe['network'] = copy.deepcopy(cfg['network'])
    for suite in c['evaluation'].values():
        if isinstance(suite, dict):
            suite['episodes'] = 2
    c['evaluation'].update(probe_limit=4, bootstrap_samples=10)
    write(path, c)
    resolved = campaign.resolve_campaign(path)
    with pytest.raises(ValueError, match='match stages only'):
        campaign.build_tasks(resolved, tmp_path, 'interception-search')
    root = tmp_path / 'run'
    for stage in campaign.MATCH_STAGES:
        manifest = campaign.prepare(path if stage == 'match-pilot' else None, root, stage)
        if camera:
            for task in manifest['tasks']:
                env = make_env(task['config'])
                try:
                    assert env.observation_space.shape == (16,)
                    assert env.sensor_settings == DEFAULTS
                    assert env.active_opponent_speed == env.full_opponent_speed
                    assert env.active_opponent_acceleration == env.full_opponent_acceleration
                finally:
                    env.close()
        if stage in ('match-search', 'match-confirm'):
            assert all(t['initialization']['mode'] == 'scratch' for t in manifest['tasks'])
        for i in range(len(manifest['tasks'])):
            campaign.run_task(root, stage, i)
        result = campaign.collect(root, stage)
        assert result == campaign.collect(root, stage)
        if stage == 'match-pool':
            assert len(result['candidates']) == 3
            assert len({p['recipe_id'] for p in result['candidates']}) == 1
            assert result['qualification_status'] == 'not assessed'
            assert 'target_met' not in result
            assert result['ranking'][0]['mean_metrics']['success_rate'] == 0.
            frozen = Path(result['pool']).read_bytes()
    assert (root / 'match-pool/export/pool.json').read_bytes() == frozen
    assert result['selected_pool_sha256'] == checksum(root / 'match-pool/export/pool.json')
    assert len(result['test_evaluation']['candidates']) == 3
    assert all(p['inherited_steps'] == 0 for p in result['candidates'])
    if mode == 'xy_velocity_time':
        assert 'requested_duration_count' in result['ranking'][0]['mean_metrics']


def test_scratch_config_rejects_seed_overlap(tmp_path):
    from decision_making.cluster.match_campaign import generate_scratch
    path = generate_scratch(tmp_path / 'generated') / 'xy' / 'campaign.json'
    c = read(path)
    c['confirmation_seeds'][0] = c['match']['search_seeds'][1]
    write(path, c)
    with pytest.raises(ValueError, match='disjoint'):
        campaign.resolve_campaign(path)


def test_full_match_comparison_shared_recipes_and_cadence(tmp_path):
    import math
    from collections import Counter
    from decision_making.cluster.match_campaign import generate_scratch
    from decision_making.cluster.experiments import digest
    generated = generate_scratch(tmp_path / 'full', seed_start=110000000, full_comparison=True)
    repeat = generate_scratch(tmp_path / 'repeat', seed_start=110000000, full_comparison=True)
    recipes = read(generated / 'recipes.json')
    assert recipes == read(repeat / 'recipes.json')
    assert len(recipes) == len({digest(dict(ppo=r['ppo'], network=r['network'])) for r in recipes}) == 48
    assert Counter(tuple(r['network']['hidden_sizes']) for r in recipes) == {
        (32,32):12, (64,64):12, (128,128):12, (128,128,128,128):12}
    for mode in ('xy', 'xy_velocity', 'xy_velocity_time'):
        c = campaign.resolve_campaign(generated / mode / 'campaign.json')
        assert c['match']['recipes'] == recipes
        assert c['match']['search_seeds'] == [201,202,203]
        assert c['slurm']['concurrency'] * c['slurm']['cpus'] == 128
        root = tmp_path / mode
        write(root / 'match-pilot/collected.json', dict(candidates=[]))
        tasks = campaign.build_tasks(c, root, 'match-search')
        assert len(tasks) == 144
        for task in tasks:
            cfg = task['config']
            assert task['initialization']['mode'] == 'scratch'
            assert cfg['training']['evaluate_every_updates'] == math.ceil(100000/cfg['ppo']['rollout_steps'])
            assert cfg['training']['evaluation_seed_start'] == 110000000

# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
import copy
import numpy as np
import pytest

from decision_making.cluster.hardware_curriculum import build_campaign
from decision_making.cluster import pool
from decision_making.rl.train_ppo import make_env
from decision_making.rl.hardware_scenarios import scenario_schedule, operating_bounds
from decision_making.rl.transfer import planned_xy_adapter


@pytest.fixture
def campaign():
    # Synthetic TEST fixture, not verified physical hardware dimensions.
    return build_campaign([[.055, .60], [.055, .60]], .01)


def test_workspace_and_schedule(campaign):
    config = campaign['return']['config']
    scheduled = pool.schedule({'seed_start': 20000, 'episodes': 300}, config)
    assert scheduled == pool.schedule({'seed_start': 20000, 'episodes': 300}, config)
    assert [sum(e['scenario'] == s for e in scheduled) for s in ('ordinary', 'fast', 'possession', 'recovery')] == [120, 90, 60, 30]
    assert [sum(e.get('fast_band') == b for e in scheduled) for b in range(3)] == [30]*3
    with pytest.raises(ValueError):
        operating_bounds({'bounds_m': [[0, 1], [0, 1]], 'margin_m': .6})


@pytest.mark.parametrize('scenario', ['ordinary', 'fast', 'possession', 'recovery'])
def test_scenarios_repeatable(campaign, scenario):
    env = make_env(campaign['return']['config'])
    try:
        for seed in range(12):
            obs, info = env.reset(seed=seed, options={'scenario': scenario})
            assert obs.shape == (12,)
            assert env.physics.data.time == 0
            assert not env.contacted and not env.returned
            assert info['contact_count'] == 0
            assert not env._contact()
            assert np.all(env.xy_motion.state()[0] >= env.bounds[:, 0])
            assert np.all(env.xy_motion.state()[0] <= env.bounds[:, 1])
            state = env.physics.data.qpos.copy()
            env.reset(seed=seed, options={'scenario': scenario})
            np.testing.assert_array_equal(env.physics.data.qpos, state)
            for _ in range(3):
                result = env.step(np.zeros(2))
            assert result[-1]['command_count'] == 3
    finally:
        env.close()


def test_speed_distribution_and_possession(campaign):
    env = make_env(campaign['return']['config'])
    try:
        speeds = []
        stopped = 0
        for seed in range(100):
            _, info = env.reset(seed=seed, options={'scenario': 'fast', 'fast_band': 2})
            speeds.append(info['shot']['launch_speed'])
            env.reset(seed=seed, options={'scenario': 'possession'})
            s = env.physics.get_state()
            speed = np.hypot(s['puck_vx'], s['puck_vy'])
            stopped += speed == 0
            assert speed == 0 or .02 <= speed <= .35
        assert min(speeds) > 4.466 and 5.95 < max(speeds) <= 6.
        assert 30 < stopped < 70
        env.reset(seed=1, options={'scenario': 'fast', 'fast_band': 2, 'launch_speed': 6.})
        s = env.physics.get_state()
        assert np.hypot(s['puck_vx'], s['puck_vy']) == pytest.approx(6.)
    finally:
        env.close()


def test_transfer_bounds_and_reversal(campaign):
    a = make_env(campaign['interception']['config'])
    b = make_env(campaign['return']['config'])
    try:
        planned_xy_adapter(campaign['interception']['config'], campaign['return']['config'], a, b)
        for axis_end in (0, 1):
            b.reset(seed=1, options={'scenario': 'possession'})
            b.xy_motion.command(b.bounds[:, axis_end])
            for _ in range(30):
                b.xy_motion.advance(.01)
            b.xy_motion.command(b.bounds[:, 1-axis_end])
            for _ in range(200):
                p, _ = b.xy_motion.advance(.01)
                assert np.all(p >= b.bounds[:, 0]-1e-9) and np.all(p <= b.bounds[:, 1]+1e-9)
            previous = b.xy_motion.target.copy()
            assert not b._command(b.bounds[:, 1]+1)
            np.testing.assert_array_equal(previous, b.xy_motion.target)
        b.bounds[1, 1] -= .01
        with pytest.raises(ValueError, match='workspace'):
            planned_xy_adapter(campaign['interception']['config'], campaign['return']['config'], a, b)
    finally:
        a.close()
        b.close()


def test_recovery_contact_credit_and_single_clearance(campaign):
    env = make_env(campaign['return']['config'])
    try:
        env.reset(seed=4, options={'scenario': 'recovery'})
        assert env.xy_motion.elapsed > 0  # Prepared motion was not reset.
        assert not env.contacted and env.scenario_stats['contact_count'] == 0
        env._spawn_puck((.2, env.return_y-.001), (0., 1.))
        assert env.step([0, 0])[1] == 0
        assert not env.returned
        # Create a fresh, actual policy-phase contact.
        x, y = env.xy_motion.state()[0]
        env._spawn_puck((x, y+env.contact_radius+.001), (0., -.3))
        target = 2*(np.array([x, y])-env.bounds[:, 0])/np.diff(env.bounds)[:, 0]-1
        for _ in range(100):
            _, reward, done, truncated, info = env.step(target)
            assert not done and not truncated
            if info['contacted']:
                break
        assert info['contacted'] and info['contact_count'] >= 1
        env._spawn_puck((.2, env.return_y-.001), (0., 1.))
        assert env.step(target)[1] == .25
        assert env.scenario_stats['clearance_time'] is not None
        env._spawn_puck((.2, env.return_y-.001), (0., 1.))
        assert env.step(target)[1] == 0
    finally:
        env.close()


def test_tiny_new_campaign(tmp_path, campaign):
    pytest.importorskip('optuna')
    from decision_making.cluster import campaign as runner
    from decision_making.cluster.experiments import write, read
    c = copy.deepcopy(campaign)
    c.update(pilot_steps=4, confirmation_seeds=[101])
    for kind in ('interception', 'return'):
        item = c[kind]
        item.update(search_trials=1, search_steps=4, confirm_steps=4, top_k=1)
        cfg = item['config']
        cfg['environment_kwargs']['episode_seconds'] = .06
        cfg['network']['hidden_sizes'] = [8, 8]
        cfg['ppo'].update(rollout_steps=4, batch_size=2, update_epochs=1)
        item['space'] = {'ppo.learning_rate': {'type': 'categorical', 'choices': [.0003]}}
        item['selection'].update(min_size=1, max_size=1, tolerance=10.)
    c['interception']['selection']['min_success_rate'] = 0.
    c['return'].update(scratch_trials=1, scratch_top_k=1)
    c['return']['selection'].update(min_return=-10., max_conceded_rate=10.)
    for suite in ('development', 'validation', 'test'):
        c['evaluation'][suite]['episodes'] = 10
    c['evaluation'].update(probe_limit=16, bootstrap_samples=20)
    path, root = tmp_path/'config.json', tmp_path/'campaign'
    write(path, c)
    for stage in runner.STAGES:
        manifest = runner.prepare(path, root, stage)
        for index in range(len(manifest['tasks'])):
            runner.run_task(root, stage, index)
        runner.collect(root, stage)
    report = read(root/'pool/task_0000/attempt_0000/evaluation/evaluation.json')
    result = report['candidates'][0]['validation']
    assert set(result['by_scenario']) == {'ordinary', 'fast', 'possession', 'recovery'}
    assert set(result['by_fast_band']) == {'0', '1', '2'}
    assert 'command_rejection_rate' in result

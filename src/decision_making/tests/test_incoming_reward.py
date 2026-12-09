# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
import collections

import numpy as np
import pytest

from decision_making.cluster.match_campaign import generate_incoming_reward, rank_recipes
from decision_making.cluster.pool import schedule
from decision_making.rl.match_2d_env import Match2DEnv, incoming_reward
from decision_making.rl.shot_sampler import ShotSampler


SHOTS = dict(mixture=dict(direct=.5, left_bank=.25, right_bank=.25),
             speed_range=[.1, 6.], launch_y_range=[.70, .85], trace_seconds=25.)


def test_reward_components_use_step_progress_and_measured_speed():
    before = dict(mallet_x=.3, mallet_y=.2, puck_x=.3, puck_y=.4)
    after = dict(before, mallet_y=.25, mallet_vx=0., mallet_vy=.75, puck_vx=0., puck_vy=0.)
    reward = incoming_reward(before, after, 2, .679, 1.5, 1.5)
    assert reward == pytest.approx(dict(approach_reward=.045, slow_approach_penalty=-.05,
        behind_penalty=0., collision_reward=.2, puck_still_penalty=-.025))
    after.update(puck_y=.1, puck_vy=.005, mallet_vy=1.5)
    reward = incoming_reward(before, after, 0, .679, 1.5, 1.5)
    assert reward['behind_penalty'] == -.1
    assert reward['slow_approach_penalty'] == -.1
    assert reward['puck_still_penalty'] == 0.
    after['puck_y'] = .7
    assert incoming_reward(before, after, 0, .679, 1.5, 1.5)['approach_reward'] == 0.


@pytest.mark.parametrize(('goal', 'scorer', 'points'), [('robot', 'opponent', -10), ('opponent', 'robot', 10)])
def test_goal_uses_old_state_and_shortened_rejection_then_reserves(monkeypatch, goal, scorer, points):
    env = Match2DEnv(defense_y=.066, incoming_shots=SHOTS, opponent_mode='none',
                     reward_profile='incoming_v1', rejection_penalty_per_second=.5)
    try:
        first_observation, first = env.reset(seed=101, options={'shot_type': 'right_bank'})
        second_observation, second = env.reset(seed=101, options={'shot_type': 'right_bank'})
        np.testing.assert_equal(first_observation, second_observation)
        assert first['shot'] == second['shot']
        assert env.park[1] == .066
        assert not second['opponent_present']
        assert env.physics.model.geom('opponent_geom').rgba[3] == 0.
        env.physics.reset(puck_position=(.5, .05), mallet_position=env.park)
        monkeypatch.setattr(env.physics, 'check_goal', lambda: goal)
        monkeypatch.setattr(env.motion, 'command', lambda target: False)
        _, reward, terminated, truncated, info = env.step([0, 0])
        assert not terminated and not truncated
        assert info['score'][scorer] == 1
        assert info['goal_reward'] == points
        assert info['behind_penalty'] == -.1 and info['puck_still_penalty'] == -.025
        assert info['rejection_penalty'] == pytest.approx(-.5 * env.dt)
        assert reward == pytest.approx(points - .1 - .025 - .5 * env.dt)
        assert info['state']['mallet_y'] == pytest.approx(.066)
        assert info['state']['puck_y'] >= .70
        assert env.shot_results[0]['shot_type'] == 'right_bank'
    finally:
        env.close()


def test_contact_is_rewarded_once_across_control_steps():
    env = Match2DEnv(frame_skip=1, opponent_mode='none', reward_profile='incoming_v1')
    try:
        env.reset(seed=0)
        for expected in (.1, 0.):
            x, y = env.park
            env.physics.reset(puck_position=(x, y + .062), mallet_position=env.park)
            action = 2 * (np.array(env.park) - env.bounds[:, 0]) / np.ptp(env.bounds, axis=1) - 1
            assert env.step(action)[4]['collision_reward'] == expected
    finally:
        env.close()


def test_stationary_opponent_is_fixed_through_contact_and_reserve(monkeypatch):
    xy = (.4, .84)
    env = Match2DEnv(opponent_mode='stationary', opponent_position=xy, incoming_shots=SHOTS,
                     vary_serves=True)
    try:
        env.reset(seed=1)
        env.physics.reset(puck_position=(xy[0], xy[1] - .066), puck_velocity=(0., 2.),
                          opponent_position=xy, mallet_position=env.park)
        _, _, _, _, info = env.step([0, 0])
        assert (info['state']['opponent_x'], info['state']['opponent_y']) == xy
        assert info['state']['puck_vy'] < 0.
        monkeypatch.setattr(env.physics, 'check_goal', lambda: 'opponent')
        _, _, _, _, info = env.step([0, 0])
        assert (info['state']['opponent_x'], info['state']['opponent_y']) == xy
        with pytest.raises(ValueError, match='opponent workspace'):
            env.reset(seed=1, options={'opponent_position': (.4, .2)})
    finally:
        env.close()


def test_puck_passes_through_hidden_opponent():
    env = Match2DEnv(opponent_mode='none')
    try:
        env.reset(seed=1)
        x, y = env.opponent_park
        env.physics.reset(puck_position=(x, y - .07), puck_velocity=(0., 2.),
                          opponent_position=env.opponent_park)
        state = env.physics.step(n_steps=20)
        assert state['puck_y'] > y
        assert state['puck_vy'] > 1.9
    finally:
        env.close()


@pytest.mark.parametrize('speed', [.1, .25, 2., 6.])
def test_all_shot_types_classify_at_fixed_speed(speed):
    sampler = ShotSampler(mixture=SHOTS['mixture'], launch_y_range=SHOTS['launch_y_range'],
                          speed_range=SHOTS['speed_range'])
    try:
        for kind in SHOTS['mixture']:
            for seed in range(4):
                _, velocity, result = sampler.sample(np.random.default_rng(seed), defense_y=.066,
                    x_limits=(.059864, .603076), seconds=25., shot_type=kind, speed=speed)
                assert result['shot_type'] == kind
                assert np.linalg.norm(velocity) == pytest.approx(speed)
    finally:
        sampler.close()


def test_experiment_preset_and_ranking(tmp_path):
    import json
    path = generate_incoming_reward(tmp_path / 'preset.json')
    campaign = json.loads(path.read_text())
    match = campaign['match']
    assert collections.Counter(tuple(r['network']['hidden_sizes']) for r in match['recipes']) == {
        (32, 32): 12, (64, 64): 12, (128, 128): 12, (32,) * 6: 12}
    assert campaign['slurm']['cpus'] == 8 and campaign['slurm']['concurrency'] == 0
    assert match['config']['execution'] == {'rollout_workers': 7, 'evaluation_workers': 8}
    for suite in ('development', 'validation', 'test'):
        rows = schedule(campaign['evaluation'][suite], match['config'])
        assert collections.Counter(r['shot_type'] for r in rows) == {
            kind: len(rows) * weight for kind, weight in SHOTS['mixture'].items()}
    seeds = match['search_seeds']
    rows = [dict(id=f'{recipe}-{seed}', seed=seed, recipe_id=recipe,
                 metrics=dict(success_rate=win, mean_score_difference=goal_diff))
            for seed in seeds for recipe, win, goal_diff in [('a', .9, 1), ('b', .7, 2)]]
    assert rank_recipes(rows, seeds, primary='mean_score_difference')[0]['recipe_id'] == 'b'
    with pytest.raises(ValueError, match='Incomplete'):
        rank_recipes(rows[:-1], seeds, primary='mean_score_difference')


def test_removing_approach_bonus_preserves_other_rewards_and_shots():
    from decision_making.cluster.incoming_ablation import ABLATION, ORIGINAL

    envs = [Match2DEnv(defense_y=.066, opponent_mode='none', incoming_shots=SHOTS,
                       reward_profile=profile, rejection_penalty_per_second=.5)
            for profile in (ORIGINAL, ABLATION)]
    try:
        for kind in SHOTS['mixture']:
            first, second = [env.reset(seed=27, options={'shot_type': kind}) for env in envs]
            np.testing.assert_array_equal(first[0], second[0])
            assert first[1]['shot'] == second[1]['shot']
            assert first[1]['state'] == second[1]['state']
        for env in envs:
            env.physics.reset(puck_position=(env.center_x, .5), puck_velocity=(0., -.2),
                              mallet_position=env.park)
        original, ablated = [env.step([0, 0]) for env in envs]
        np.testing.assert_array_equal(original[0], ablated[0])
        full, reduced = original[4], ablated[4]
        assert full['approach_reward'] > 0
        assert reduced['approach_reward'] == reduced['approach_reward_total'] == 0
        assert full['slow_approach_penalty'] < 0
        assert original[1] - ablated[1] == pytest.approx(full['approach_reward'])
        for component in ('goal_reward', 'slow_approach_penalty', 'behind_penalty',
                          'collision_reward', 'puck_still_penalty', 'rejection_penalty'):
            assert full[component] == reduced[component]
    finally:
        for env in envs:
            env.close()


def test_ablation_manifest_only_changes_reward_and_provenance(tmp_path):
    from copy import deepcopy
    from decision_making.cluster.experiments import read, write
    from decision_making.cluster.incoming_ablation import ABLATION, generate

    baseline = generate_incoming_reward(tmp_path / 'baseline' / 'campaign.json')
    original = read(baseline)
    original['code_fingerprint'] = 'baseline-fingerprint'
    write(baseline, original)
    for stage in ('match-search', 'match-test'):
        write(baseline.parent / stage / 'collected.json', {'stage': stage})

    ablated = read(generate(baseline, tmp_path / 'ablated.json'))
    reference = ablated.pop('reward_ablation')
    assert reference['baseline_manifest'] == str(baseline)
    assert reference['code_fingerprint'] == 'baseline-fingerprint'
    assert set(reference['stage_sha256']) == {'match-search', 'match-test'}
    expected = deepcopy(original)
    expected.pop('code_fingerprint')
    expected['workflow']['experiment'] = 'xy-incoming-no-approach-reward'
    expected['match']['config']['environment_kwargs']['reward_profile'] = ABLATION
    assert ablated == expected


@pytest.mark.parametrize('fraction', [0., .5, 1.])
def test_parking_penalty_uses_measured_distance(fraction):
    from decision_making.rl.match_2d_env import PARKING_REWARD_PROFILE

    env = Match2DEnv(frame_skip=1, defense_y=.066, opponent_mode='none',
                     reward_profile=PARKING_REWARD_PROFILE)
    try:
        env.reset(seed=2)
        park = np.array(env.park)
        assert park == pytest.approx([.3282, .066])
        corner = env.bounds[:, 1]
        assert env.parking_max_distance == pytest.approx(.6384970676)
        position = corner if fraction == 1. else park + fraction * (corner - park)
        env.motion.reset(position)
        env.physics.reset(puck_position=(.3, .55), puck_velocity=(0., -.2),
                          mallet_position=position)
        action = 2 * (position - env.bounds[:, 0]) / np.ptp(env.bounds, axis=1) - 1
        info = env.step(action)[4]
        if fraction < 1:
            assert info['slow_approach_penalty'] < 0
        assert info['approach_reward'] == 0.
        assert info['parking_penalty'] == pytest.approx(-.1 * fraction, abs=1e-9)
        assert info['parking_penalty_total'] == info['parking_penalty']
    finally:
        env.close()


def test_parking_penalty_uses_position_before_reserve(monkeypatch):
    from decision_making.rl.match_2d_env import PARKING_REWARD_PROFILE

    env = Match2DEnv(defense_y=.066, opponent_mode='none', incoming_shots=SHOTS,
                     reward_profile=PARKING_REWARD_PROFILE)
    try:
        env.reset(seed=17)
        position = env.bounds[:, 1]
        env.motion.reset(position)
        env.physics.reset(puck_position=(.3, .55), mallet_position=position)
        monkeypatch.setattr(env.physics, 'check_goal', lambda: 'opponent')
        info = env.step([1, 1])[4]
        assert info['goal_reward'] == 10.
        assert info['state']['mallet_y'] == pytest.approx(.066)
        assert info['parking_penalty'] == pytest.approx(-.1)
    finally:
        env.close()

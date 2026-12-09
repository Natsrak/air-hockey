# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
from types import SimpleNamespace

import numpy as np
import pytest

from decision_making.cluster import goal_speed_campaign
from decision_making.cluster.experiments import checksum, source_config
from decision_making.rl.interception_2d_env import Interception2DEnv
from decision_making.rl.train_ppo import _resolve_config, make_env


@pytest.mark.parametrize(
    'speed, projected_x, weighted, speed_bonus, reward',
    [
        (1.5, .3, True, .25, 1.25),
        (2.0, .3, True, .30, 1.30),
        (2.5, .3, True, .35, 1.35),
        (3.0, .3, True, .40, 1.40),
        (4.0, .3, True, .40, 1.40),
        (3.0, .4, True, .20, .80),
        (3.0, .6, True, .40 / 512, .20 + 1.20 / 512),
        (-3.0, .3, True, 0., 0.),
        (3.0, .6, False, .40, .60 + .80 / 512),
    ],
)
def test_first_contact_speed_bonus(speed, projected_x, weighted, speed_bonus, reward):
    shaping = dict(direction_bonus=.20, placement_bonus=.80,
                   forward_speed_curve=goal_speed_campaign.SPEED_CURVE)
    if weighted:
        shaping['weight_speed_by_goal_aim'] = True
    contact = SimpleNamespace(
        first_contact_shaping=shaping,
        physics=SimpleNamespace(data=SimpleNamespace(time=0., contact=[]), puck_contacts=[]),
        opponent_goal_y=1.5,
        opponent_goal_mouth=(.2, .4),
        _advance=lambda: dict(puck_x=.3, puck_y=.5, puck_vx=(projected_x - .3) * speed,
                              puck_vy=speed),
    )
    result = {}
    assert Interception2DEnv._contact_bonus(contact, result) == pytest.approx(reward)
    assert result['forward_speed_bonus'] == pytest.approx(speed_bonus)


def test_production_uses_both_parents_at_the_new_defensive_line():
    campaign = goal_speed_campaign.resolve(goal_speed_campaign.configuration())
    tasks = goal_speed_campaign.build_tasks(campaign, 'interception-search')
    assert [task['seed'] for task in tasks] == [401, 402]
    assert campaign['comparison_suite'] == {'seed_start': 92_050_000, 'episodes': 600}
    for task in tasks:
        target = task['config']
        evaluation = task['evaluation_config']
        original = _resolve_config(source_config(task['initialization']), checkpoint=True)
        assert evaluation['environment_kwargs'] == dict(original['environment_kwargs'], defense_y=.100)
        assert target['training'] == dict(evaluation['training'], total_steps=250_000)
        assert target['ppo'] == evaluation['ppo'] == original['ppo']
        settings = dict(target['environment_kwargs'])
        settings['first_contact_shaping'] = evaluation['environment_kwargs']['first_contact_shaping']
        assert settings == evaluation['environment_kwargs']
        assert settings['first_contact_shaping'] == dict(direction_bonus=.20, placement_bonus=.80)
        assert not task['initialization']['reset_exploration']

        env = make_env(target)
        try:
            env.reset(seed=task['seed'])
            assert env.physics.get_state()['mallet_y'] == pytest.approx(.100)
        finally:
            env.close()

        target['environment_kwargs']['first_contact_shaping']['weight_speed_by_goal_aim'] = 'true'
        with pytest.raises(ValueError, match='must be a boolean'):
            _resolve_config(target)


def test_aim_focused_retry_keeps_seed_401_parent_and_evaluation():
    baseline = goal_speed_campaign.resolve(goal_speed_campaign.configuration())
    retry = goal_speed_campaign.resolve(goal_speed_campaign.configuration(aim_focused=True))
    task, = goal_speed_campaign.build_tasks(retry, 'interception-search')
    original_task = baseline['tasks'][0]
    assert task['seed'] == 401
    assert task['initialization'] == original_task['initialization']
    assert task['evaluation_config'] == original_task['evaluation_config']
    assert retry['comparison_suite'] == baseline['comparison_suite']
    shaping = task['config']['environment_kwargs']['first_contact_shaping']
    assert shaping['placement_bonus'] == 1.20
    assert shaping['direction_bonus'] == .20
    assert shaping['weight_speed_by_goal_aim'] is True
    assert shaping['forward_speed_curve'] == [
        [speed, bonus / 2.] for speed, bonus in goal_speed_campaign.SPEED_CURVE]


@pytest.mark.parametrize('outcome, mallet_x, horizon', [
    ('contact', .33147, 3.), ('miss', .12, 3.), ('timeout', .33147, .04),
])
def test_low_contact_reward_preserves_shaping_and_other_outcomes(outcome, mallet_x, horizon):
    shaping = dict(direction_bonus=.20, placement_bonus=.80, weight_speed_by_goal_aim=True,
                   forward_speed_curve=goal_speed_campaign.SPEED_CURVE)
    observed = []
    for kwargs in ({}, {'contact_reward': .25}):
        env = Interception2DEnv(defense_y=.100, episode_seconds=horizon,
                                first_contact_shaping=shaping, **kwargs)
        try:
            env.reset(seed=401, options=dict(puck_position=(.33147, .4),
                                            puck_velocity=(0., -.5), mallet_x=mallet_x))
            lower, upper = env.bounds.T
            action = 2. * (np.array([mallet_x, .100]) - lower) / (upper - lower) - 1.
            while True:
                _, reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            assert info['outcome'] == outcome
            observed.append((reward, info['shot_results'][0]))
        finally:
            env.close()
    (original, original_shot), (low, low_shot) = observed
    assert low_shot == original_shot
    if outcome == 'contact':
        assert low_shot['forward_speed_bonus'] > 0.
        assert low_shot['projected_goal_mouth_hit']
        assert low == pytest.approx(.25 + low_shot['first_contact_bonus'])
        assert original - low == pytest.approx(.75)
    else:
        assert low == original == {'miss': -1., 'timeout': 0.}[outcome]


def test_low_contact_keeps_the_paired_speed_recipe_and_adds_a_comparison(tmp_path, monkeypatch):
    baseline = goal_speed_campaign.resolve(goal_speed_campaign.configuration())
    previous_paths = [tmp_path / f'seed{seed}.pt' for seed in (401, 402)]
    for path in previous_paths:
        path.write_text(path.name)
    monkeypatch.setattr(goal_speed_campaign, 'PREVIOUS_SPEED_HASHES',
                        {seed: checksum(path) for seed, path in zip((401, 402), previous_paths)})
    retry = goal_speed_campaign.resolve(goal_speed_campaign.configuration(
        low_contact=True, previous_checkpoints=previous_paths))
    assert retry['comparison_suite'] == baseline['comparison_suite']
    assert [task['seed'] for task in retry['tasks']] == [401, 402]
    for task, original, previous in zip(retry['tasks'], baseline['tasks'], previous_paths):
        expected = dict(original['config'])
        expected['environment_kwargs'] = dict(expected['environment_kwargs'], contact_reward=.25)
        assert task['config'] == expected
        assert task['evaluation_config'] == original['evaluation_config']
        assert task['initialization'] == original['initialization']
        assert task['previous_speed_candidate'] == dict(
            id='previous_speed', checkpoint=str(previous), checkpoint_sha256=checksum(previous))

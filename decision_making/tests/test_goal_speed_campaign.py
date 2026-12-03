from types import SimpleNamespace

import pytest

from decision_making.cluster import goal_speed_campaign
from decision_making.cluster.experiments import source_config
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
        physics=SimpleNamespace(data=SimpleNamespace(time=0., contact=[])),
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

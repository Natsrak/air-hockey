# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from decision_making.cluster.experiments import write
from decision_making.cluster.return_opening_goal import (
    DIAGNOSTIC_PARENT, DRILLS, SEEDS, gates, select, training_openings, verified_diagnostic,
    verify_near_miss, verify_opening_boundary, verify_reward,
)
from decision_making.rl.train_ppo import DEFAULT_CONFIG, collect_rollout, load_config, make_env


@pytest.mark.parametrize('bonus', [0., 5.])
def test_bonus_is_paid_only_for_opening_goal(bonus):
    config = load_config(DEFAULT_CONFIG.with_name('return_2d.json'))
    config['environment_kwargs'].update(refire=True, return_profile='back_wall_v1',
        opening_goal_bonus=bonus, episode_seconds=12., defense_y=.1, frame_skip=10,
        rejection_penalty_per_second=.7)
    actual = verify_reward(config)
    assert actual == pytest.approx(dict(opening_goal=10.+bonus, later_goal=10.,
                                       concession=-10., wall=0., forced_rejection=-.014))


def test_validation_ranking_and_held_out_rejection_checks():
    frozen = dict(opening_goals_per_100=7., rejection_pct=.5)
    control = dict(opening_goals_per_100=7., rejection_pct=.5, conversion_pct=8.)
    pairs = {}
    for n, seed in enumerate(SEEDS):
        target = dict(control, opening_goals_per_100=8.+n, conversion_pct=9.+n)
        pairs[str(seed)] = dict(control=control, targeted=target, change={'opening_goals_per_100':1.+n})
    cells = {f'{suite}/{drill}/overall': deepcopy(dict(frozen=frozen, pairs=pairs,
                mean_change=dict(opening_goals_per_100=2., net_per_100=-1.)))
             for suite, drill in product(('nominal', 'targeted'), DRILLS)}
    assert select(cells) == SEEDS[2]
    cells['targeted/standard/overall']['pairs'][str(SEEDS[2])]['targeted']['rejection_pct'] = .61
    assert select(cells) == SEEDS[1]
    verdict = gates(cells, SEEDS[2])
    assert verdict['treatment_rejection']
    assert not verdict['selected_rejection']
    assert all(value for key,value in verdict.items() if key != 'selected_rejection')
    assert not gates(cells, None)['selected_rejection']


@pytest.mark.parametrize('bonus', [0., 1.])
def test_near_miss_is_paid_only_before_first_relaunch_after_return(bonus):
    config = load_config(DEFAULT_CONFIG.with_name('return_2d.json'))
    config['environment_kwargs'].update(refire=True, return_profile='back_wall_v1',
        episode_seconds=12., defense_y=.1, frame_skip=10, opening_near_miss_bonus=bonus)
    actual = verify_near_miss(config)
    assert actual == pytest.approx(dict(opening_near_miss=bonus/2, opening_wide_miss=0.,
                                       later_near_miss=0., wall_without_return=0.))


def test_diagnostic_gate_recomputes_fraction(tmp_path):
    path = tmp_path/'report.json'
    parent = dict(episodes=300, unconverted=200, outcomes={'near_miss':39})
    report = dict(groups={f'{DIAGNOSTIC_PARENT}/refire':{'overall':parent}},
                  minimum_near_miss_fraction=.20, qualifies_for_training=True, opening_sha256='fixed')
    write(path, report)
    with pytest.raises(ValueError, match='did not meet'):
        verified_diagnostic(path)
    parent['outcomes']['near_miss'] = 40
    write(path, report)
    assert verified_diagnostic(path)['near_misses'] == 40


@pytest.mark.parametrize('stop', [False, True])
def test_opening_only_uses_terminal_ppo_transition(stop):
    config = load_config(DEFAULT_CONFIG.with_name('return_2d.json'))
    config['environment_kwargs'].update(refire=True, return_profile='back_wall_v1',
        episode_seconds=12., defense_y=.1, frame_skip=10, stop_at_first_refire=stop)
    verify_opening_boundary(config)
    env = make_env(config)
    try:
        obs, _ = env.reset(seed=config['seed'])
        env.contacted = env.rally_contacted = env.refire_armed = env.returned = True
        radius = env.physics.model.geom('puck_geom').size[0]
        env._spawn_puck((.16, 1.358-radius+.0005), (0., 1.))
        hold = 2*(env._center()-env.bounds[:, 0])/np.diff(env.bounds)[:, 0]-1
        sample = SimpleNamespace(action=hold, raw_action=hold, log_prob=0., value=1.)

        class Buffer(list):
            capacity = 1

        buffer = Buffer()
        agent = SimpleNamespace(buffer=buffer, action_select=lambda obs:sample,
                                value=lambda obs:3., store_transition=buffer.append)
        _, _, _, completed = collect_rollout(agent, env, obs, 0., 0, 1)
        transition, = buffer
        assert transition.terminated is stop and not transition.truncated
        assert transition.next_value == (0. if stop else 3.)
        assert len(completed) == int(stop)
    finally:
        env.close()


@pytest.mark.parametrize('budget,openings', [(5, 2), (6, 3)])
def test_training_openings_count_only_episodes_with_a_transition(tmp_path, budget, openings):
    (tmp_path/'training_episodes.jsonl').write_text('{"episodes":[{"length":2},{"length":3}]}\n')
    actor = dict(run_directory=tmp_path, newly_trained_steps=budget, seed=7, condition='targeted')
    result = training_openings(actor)
    assert result['completed_episodes'] == 2 and result['openings'] == openings
    assert result['openings_per_million'] == 1_000_000*openings/budget

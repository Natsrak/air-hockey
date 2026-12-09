# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
from collections import Counter
from contextlib import closing

import numpy as np

from decision_making.cluster.return_refire_focus import metrics
from decision_making.rl.interception_2d_env import Interception2DEnv
from decision_making.rl.return_2d_env import Return2DEnv
from decision_making.rl.shot_sampler import slow_opening


def test_focus_branch_distribution_and_determinism(monkeypatch):
    def sample(env, options):
        slow = env.np_random.random() < .3
        env.shot_metadata = dict(shot_type=options.get('shot_type', 'direct'),
                                 arrival_seconds=1.154 if slow else 1.153)
        return (0., 0.), (0., 0.)

    monkeypatch.setattr(Interception2DEnv, '_sample_shot', sample)

    def draws(seed):
        env = Return2DEnv.__new__(Return2DEnv)
        env.opening_focus = True
        env._np_random = np.random.default_rng(seed)
        results = []
        for _ in range(4000):
            env._sample_shot({})
            shot = env.shot_metadata.copy()
            branch = shot['opening_focus_branch']
            assert branch != 'slow' or slow_opening(shot)
            assert branch != 'right_bank' or shot['shot_type'] == 'right_bank'
            results.append(shot)
        return results

    observations = draws(11)
    assert observations == draws(11)
    counts = Counter(r['opening_focus_branch'] for r in observations)
    for branch, expected in [('original', .5), ('right_bank', .25), ('slow', .25)]:
        assert abs(counts[branch]/len(observations) - expected) < .03
    assert slow_opening({'arrival_seconds': 1.154})
    assert not slow_opening({'arrival_seconds': 1.153})


def test_explicit_resets_preserve_opening_state_and_rng():
    kwargs = dict(refire=True, return_profile='back_wall_v1', defense_y=.1,
                  shot_mixture={'direct': .4, 'left_bank': .3, 'right_bank': .3},
                  shot_speed_range=(.6, 1.4), launch_y_range=(.75, 1.15),
                  randomize_mallet=True)
    with closing(Return2DEnv(**kwargs)) as control, closing(Return2DEnv(**kwargs, opening_focus=True)) as focus:
        for options in ({'shot_type': 'right_bank'},
                        {'puck_position': [.3, .8], 'puck_velocity': [0., -1.], 'mallet_x': .4}):
            a, i = control.reset(seed=29, options=options)
            b, j = focus.reset(seed=29, options=options)
            np.testing.assert_array_equal(a, b)
            assert i['state'] == j['state'] and i['shot'] == j['shot']
            assert control.np_random.random() == focus.np_random.random()


def test_conversion_counts_only_goals_among_opening_returns():
    row = dict(opening_return_seconds=None, first_contact_seconds=None, opening_goal=False,
               goals_scored=1, goals_conceded=0, timeout=False, rejected_commands=0, command_count=1)
    assert metrics([row])['conversion_pct'] is None
    returned = dict(row, opening_return_seconds=3., first_contact_seconds=1.)
    converted = dict(returned, opening_goal=True)
    result = metrics([row, returned, converted])
    assert result['conversion_pct'] == 50.
    assert result['opening_goals_per_100'] == 100/3
    assert result['scored_per_100'] == 100.


def test_matched_report_uses_opening_conversion_and_standard_guardrail(tmp_path):
    from itertools import product
    from decision_making.cluster.experiments import checksum, write
    from decision_making.cluster.return_refire_focus import ARMS, DRILLS, SEEDS, compare

    tasks, outputs = [], []
    actors = list(product(SEEDS, ARMS)) + [(None, 'frozen')]
    for suite, drill, (seed, arm) in product(('nominal', 'targeted'), DRILLS, actors):
        actor = dict(id=f'{seed}-{arm}', seed=seed, condition=arm)
        opening = dict(seed=1, shot_type='right_bank', stratum='slow_right_bank')
        goal = arm == 'targeted' and suite == 'targeted' and drill == 'refire'
        row = dict(opening, opening_return_seconds=2., first_contact_seconds=1., opening_goal=goal,
                   goals_scored=int(goal), goals_conceded=0, timeout=False,
                   rejected_commands=0, command_count=1)
        path = tmp_path / f'{suite}-{drill}-{seed}-{arm}.json'
        write(path, [row])
        result = dict(actor=actor, drill=drill, suite=suite, suite_sha256='test',
                      episodes_path=str(path), episodes_sha256=checksum(path))
        outputs.append(result)
        tasks.append(dict(result, openings=[opening]))
    report = compare(tasks, outputs)
    assert report['practical_win'] and all(report['gates'].values())
    cell = report['comparisons']['targeted/refire/overall']
    assert cell['mean_change']['conversion_pct'] == 100.
    assert len(cell['pairs']) == 3
    assert cell['frozen']['conversion_pct'] == 0.

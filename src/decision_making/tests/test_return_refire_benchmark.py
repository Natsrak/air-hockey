# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
from itertools import product

import numpy as np
import pytest

from decision_making.cluster.return_refire_benchmark import (
    CONDITIONS, bootstrap_metrics, interval, paired_weights, rank_results,
)


def test_ranking_enforces_rejection_in_each_condition():
    actors = [{'id': name} for name in ('reference', 'eligible', 'high_score')]
    cells = {}
    for actor, (mix, drill) in product(actors, CONDITIONS):
        key = actor['id'], mix, drill
        goals = {'reference': 10, 'eligible': 12, 'high_score': 20}[actor['id']]
        rejection = .5 if actor['id']=='reference' else .6
        cells[key] = dict(rejection_pct=rejection, opening_goals=goals, converted_returns=goals,
                          opening_returns=100, opening_goals_per_100=goals/6)
    cells['high_score',*CONDITIONS[-1]]['rejection_pct'] = .601
    result = rank_results(cells, actors, 'reference')
    assert [(row['actor']['id'],row['qualifies']) for row in result] == [
        ('eligible',True),('reference',True),('high_score',False)]


def test_paired_bootstrap_preserves_strata_and_command_weighting():
    openings = [dict(shot_type='direct'),dict(shot_type='direct'),
                dict(shot_type='right_bank',stratum='slow_right_bank')]
    weights = paired_weights(openings,np.random.default_rng(8),200)
    np.testing.assert_array_equal(weights[:,:2].sum(axis=1),2)
    np.testing.assert_array_equal(weights[:,2],1)
    basic = dict(opening_goal=False,opening_return_seconds=None,goals_scored=0,goals_conceded=0,
                 rejected_commands=0,command_count=1)
    rows = [dict(basic,opening_goal=True,opening_return_seconds=1.,goals_scored=1),
            dict(basic,command_count=8,rejected_commands=2),
            dict(basic,opening_return_seconds=1.,goals_conceded=1)]
    sample = bootstrap_metrics(rows,np.ones((1,3)))
    assert sample['conversion_pct'][0] == 50
    assert sample['net_per_100'][0] == 0
    assert sample['rejection_pct'][0] == 20
    draws = bootstrap_metrics(rows,weights)
    assert interval(draws['rejection_pct']-draws['rejection_pct']) == [0.,0.]


def test_bootstrap_keeps_undefined_conversion():
    weights = np.ones((8,1))
    draws = bootstrap_metrics([dict(opening_goal=False,opening_return_seconds=None,goals_scored=0,
                                    goals_conceded=0,rejected_commands=0,command_count=1)],weights)
    assert interval(draws['conversion_pct']) is None
    assert draws['opening_goals_per_100'] == pytest.approx(np.zeros(8))

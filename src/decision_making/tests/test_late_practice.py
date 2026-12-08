# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
import json
from pathlib import Path

import numpy as np
import pytest

from decision_making.rl.train_ppo import make_env
from decision_making.cluster.late_practice import SUITES


def test_late_practice_schedule_only_affects_training_resets():
    cfg = json.loads((Path(__file__).parents[1]/'rl/configs/match_2d.json').read_text())
    cfg.update(interface_version=6, observation_schema='opponent_position_v1')
    config = cfg['environment_kwargs']
    config.update(action_mode='xy_velocity_time', vary_serves=True, serve_curriculum=True)
    original = make_env(cfg)
    config['late_practice_probability'] = .2
    retained = make_env(cfg)
    try:
        for progress in (486400,499999,None):
            original.training_step = retained.training_step = progress
            for seed in range(12):
                a,_ = original.reset(seed=seed)
                b,_ = retained.reset(seed=seed)
                np.testing.assert_array_equal(a,b)
                assert original.practice == retained.practice
                if progress is None:
                    assert not retained.practice
        original.training_step = retained.training_step = 500000
        retained_starts = 0
        for seed in range(100):
            original.reset(seed=seed)
            retained.reset(seed=seed)
            assert not original.practice
            retained_starts += retained.practice
        assert 0 < retained_starts < 100
    finally:
        retained.close()
        original.close()
    config['late_practice_probability'] = 1.01
    with pytest.raises(ValueError,match='late_practice_probability'):
        make_env(cfg)


def test_continuation_evaluation_seed_blocks_are_disjoint():
    from decision_making.cluster.serve_timing_study import TRAIN_EVAL, LIVE_TEST, SERVE_TEST
    reserved = set()
    for start in (TRAIN_EVAL,LIVE_TEST,SERVE_TEST):
        reserved.update(range(start,start+100))
    for start,count in SUITES.values():
        paired = set(range(start,start+count//2))
        assert not reserved.intersection(paired)
        reserved.update(paired)

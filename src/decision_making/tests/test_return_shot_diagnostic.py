# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
from contextlib import closing
from types import SimpleNamespace

import numpy as np

from decision_making.cluster import return_shot_diagnostic as diagnostic
from decision_making.cluster.return_refire_campaign import DRILLS, _config_for
from decision_making.rl.train_ppo import DEFAULT_CONFIG, load_config, make_env


def test_mirrored_suite_replays_same_opening_in_both_drills():
    config = dict(
        load_config(DEFAULT_CONFIG),
        environment='return_2d', interface_version=4,
        environment_kwargs=dict(return_profile='back_wall_v1', defense_y=.1,
                                shot_mixture={'direct': .4, 'left_bank': .3, 'right_bank': .3},
                                shot_speed_range=[.6, 1.4], launch_y_range=[.75, 1.15],
                                randomize_mallet=True, refire=False))
    suite = diagnostic.freeze_openings(config, 94100000, 2)
    openings = suite['openings']
    assert len(openings) == 8
    for first, second in zip(openings[::2], openings[1::2], strict=True):
        assert first['pair'] == second['pair']
        assert diagnostic.REFLECTED[first['shot_type']] == second['shot_type']
        reflected_twice = diagnostic.reflect(second['options'], suite['center_x'])
        for key, value in first['options'].items():
            np.testing.assert_allclose(reflected_twice[key], value, atol=1e-14)

    states = []
    for drill in DRILLS:
        with closing(make_env(_config_for(config, drill))) as env:
            states.append([])
            for row in openings:
                obs, info = env.reset(seed=row['seed'], options=row['options'])
                assert diagnostic.initial_state(info) == row['options']
                states[-1].append(obs)
    np.testing.assert_array_equal(*states)


def test_opening_events_ignore_a_contact_and_return_after_refire(monkeypatch):
    class Environment:
        return_y = .68

        def __init__(self):
            self.physics = SimpleNamespace(_qpos={'puck_y': 0},
                                           data=SimpleNamespace(qpos=[.9], time=0.))
            self.refire_count = 0
            self.contact = False

        def _advance(self):
            self.physics.data.time += .1
            return dict(time=self.physics.data.time, puck_y=.7, puck_vy=1.)

        def _contact(self):
            return self.contact

    def episode(agent, env, seed, options):
        env._advance()
        env.refire_count = 1
        env.physics.data.qpos[0] = .6
        env.contact = True
        env._advance()
        return 10., 2, True, False, dict(outcome='goal_scored', goals_scored=1,
                                         goals_conceded=0, command_count=2,
                                         rejected_commands=0, refire_count=1)

    monkeypatch.setattr(diagnostic, '_episode', episode)
    env = Environment()
    result = diagnostic.observe_opening(None, env, 0, {})
    assert result['first_contact_seconds'] is None
    assert result['opening_return_seconds'] is None
    assert result['first_refire_seconds'] == .1
    assert not result['opening_goal']
    assert result['goals_scored'] == 1
    assert '_advance' not in vars(env)

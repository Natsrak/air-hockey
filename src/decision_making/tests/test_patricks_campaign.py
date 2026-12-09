# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
from copy import deepcopy
from pathlib import Path
import pytest

from decision_making.cluster import campaign, patricks_campaign
from decision_making.cluster.experiments import read
from decision_making.cluster.return_campaign import ARCHITECTURES, PARENTS
from decision_making.rl.train_ppo import load_config

ROOT = Path(__file__).parents[1]


def test_search_confirmation_and_evaluation_resources(tmp_path):
    config = load_config(ROOT / 'rl/configs/patricks_env.json')
    space = read(ROOT / 'cluster/search_space.json')
    del space['network.hidden_sizes']
    parents = [dict(label=label, initialization=dict(mode='transfer'),
                    hidden_sizes=ARCHITECTURES[architecture])
               for label, architecture in zip(PARENTS, (2, 3, 1, 0, 0))]
    manifest = dict(workflow=dict(type='patricks-env', smoke_only=False, stages=patricks_campaign.STAGES),
                    config=config, space=space, parents=parents, search_seed=42,
                    confirmation_seeds=[601, 701, 801],
                    evaluation=dict(validation=dict(seed_start=100, episodes=300),
                                    test=dict(seed_start=1000, episodes=600)),
                    slurm=dict(cpus=8, controller_cpus=8, partition='compsci', mem_gb=16,
                               time=None, concurrency=0))

    assert len(patricks_campaign.build_tasks(manifest, tmp_path, 'pilot')) == 4
    search = patricks_campaign._search(manifest)
    assert len(search) == 54
    matching = {(task['recipe_id'], task['role']): task for task in search if task['pair_id'] == 'scratch'}
    for task in search:
        baseline = matching[task['recipe_id'], task['role']]
        assert task['config'] == baseline['config']
        assert task['config']['training']['total_steps'] == 262_144

    candidates = [dict(task, id=f'return-search:{index}', final_steps=262_144, score=index)
                  for index, task in enumerate(search)]
    confirm = patricks_campaign._confirmation(manifest, candidates)
    assert len(confirm) == 18
    assert {task['config']['training']['total_steps'] for task in confirm} == {1_048_576}
    assert {task['seed'] for task in confirm} == {601, 701, 801}
    for stage in ('validation', 'test'):
        tasks = patricks_campaign._evaluation_tasks(manifest, confirm, stage)
        assert len(tasks) == 19
        assert {task['config']['execution']['evaluation_workers'] for task in tasks} == {8}
        assert tasks[-1]['kind'] == 'patricks-goal-cover'
        assert all(row['feed'] == 'fast' for row in tasks[-1]['episodes'])
    for stage in patricks_campaign.STAGES:
        command = campaign.submission_command(tmp_path, stage, 4, manifest)
        assert '--cpus-per-task=8' in command
        assert '--time=' not in command

    wrong = deepcopy(manifest)
    wrong['slurm']['cpus'] = 2
    with pytest.raises(ValueError, match='eight CPUs'):
        patricks_campaign.resolve(wrong)


def test_validation_qualifies_and_exports_only_the_selected_policy(tmp_path):
    from decision_making.cluster.experiments import checksum, write
    from decision_making.rl.patricks_env import by_feed, summarize

    suite = [dict(seed=1, feed='crawl_direct', crawl_band='crawl_low'), dict(seed=2, feed='fast')]
    rows = [
        dict(seed=1, shot_type='crawl_direct', crawl_band='crawl_low', initially_feasible=True,
             successful_return=True, goals_conceded=0, goals_scored=0, episode_return=1.25, length=30,
             feasible_contacts=1, feasible_misses=0, fallback_steps=0, fallback_failures=0,
             command_count=30, rejected_commands=0, incoming_speed=.15, launch_speed=.16,
             outcome='opponent_back_wall', timeout=False),
        dict(seed=2, shot_type='fast', initially_feasible=False, successful_return=False,
             goals_conceded=0, goals_scored=0, episode_return=0., length=500,
             feasible_contacts=0, feasible_misses=0, fallback_steps=30, fallback_failures=0,
             command_count=470, rejected_commands=0, incoming_speed=1.9, launch_speed=2.,
             outcome='timeout', timeout=True),
    ]
    outputs = []
    for index, mode in enumerate(patricks_campaign.MODES):
        checkpoint = tmp_path / f'{mode}.pt'
        checkpoint.write_bytes(mode.encode())
        records = deepcopy(rows)
        if mode == 'learned':
            records[1]['goals_conceded'] = 1
        path = tmp_path / f'{mode}.json'
        write(path, records)
        scores = dict(summarize(records), by_shot=by_feed(records), success_rate=.5)
        candidate = dict(id=f'return-confirm:{index}', seed=601, role=mode, pair_id='scratch',
                         recipe_id='r', checkpoint=str(checkpoint), policy_sha256=mode,
                         checkpoint_sha256=checksum(checkpoint), validation=scores,
                         episode_records=str(path))
        outputs.append(dict(evaluation=dict(suite=suite, candidates=[candidate])))
    outputs.append(dict(goal_cover=[2]))
    config = load_config(ROOT / 'rl/configs/patricks_env.json')
    result = patricks_campaign.collect(dict(config=config), tmp_path, 'validation', outputs)
    assert result['winner'] == 'return-confirm:1'
    assert result['candidates'][0]['qualification_failures'] == ['defensive concessions']
    assert result['candidates'][1]['qualified']
    assert result['paired_enforced_minus_learned'][0]['difference']['goal_conceded_rate'] == -.5
    assert result['paired_enforced_minus_learned'][0]['by_shot']['crawl_low']['feasible_return_rate'] == 0
    selected, = read(result['pool'])['selected']
    assert selected['id'] == result['winner']
    assert checksum(selected['checkpoint']) == selected['checkpoint_sha256']

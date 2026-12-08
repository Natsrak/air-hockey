# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
import copy
import pytest
from decision_making.cluster.campaign import build_tasks, submission_command
from decision_making.cluster.overnight_recovery import RECOVERY_STAGES


def test_recovery_tasks_preserve_curriculum_and_seed_budget():
    c = dict(workflow={'type':'velocity-recovery'}, confirmation_seeds=[101,102,103],
             interception={'config':{'curriculum':{'reference_steps':1000000},
                            'training':{}, 'seed':0, 'early_stopping':{}}},
             evaluation={'development':{'seed_start':10000,'episodes':100}})
    original = copy.deepcopy(c)
    tasks = build_tasks(c, None, 'interception-confirm')
    assert c == original
    assert [t['config']['seed'] for t in tasks] == [101,102,103]
    assert all(t['config']['training']['total_steps']==1000000 for t in tasks)
    assert all(t['config']['curriculum']['reference_steps']==1000000 for t in tasks)
    assert all(t['initialization']['mode']=='scratch' for t in tasks)
    assert RECOVERY_STAGES == ['interception-confirm','parents','return-search','return-confirm','pool','test']


def test_comparison_nice_propagates_to_submission():
    c={'slurm':dict(concurrency=0,partition='compsci',cpus=8,mem_gb=8,time='1-00:00:00',nice=1000)}
    assert '--nice=1000' in submission_command('/tmp/comparison','pilot',2,c)

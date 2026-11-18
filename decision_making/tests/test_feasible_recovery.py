"""Recovery reuses exact actors/configs/schedules and never rewrites old results."""
import copy
from pathlib import Path
import subprocess
import os
import pytest

from decision_making.cluster import feasible_recovery as recovery
from decision_making.cluster.feasible_comparison import create,path_for
from decision_making.cluster.experiments import read,write,checksum
from decision_making.rl.ppo_agent import PPOAgent
from decision_making.rl.train_ppo import save_checkpoint


def fixture(tmp_path,monkeypatch):
    original=create(tmp_path/'original')
    manifest=read(original/'experiment.json')
    manifest['code_fingerprint']=recovery.ORIGINAL_FINGERPRINT
    write(original/'experiment.json',manifest)
    monkeypatch.setattr(recovery,'audit_source',lambda path:dict(changed=['CSV only']))
    dataset=tmp_path/'dataset';dataset.mkdir()
    q=tmp_path/'qualification.json'
    write(q,dict(gates=dict(clone_max_rejection=.05,clone_success_tolerance=.05)))
    write(dataset/'dataset.json',dict(qualification=str(q)))
    tasks=[t for t in manifest['tasks'] if t['stage']=='interception']
    for i,task in enumerate(tasks):
        folder=path_for(original,'interception',task)
        if i<6:
            checkpoint=folder/'checkpoint.pt';checkpoint.parent.mkdir(parents=True);checkpoint.write_bytes(b'completed fixture')
            write(folder/'result.json',dict(status='completed',task=task,qualified=False,
                checkpoint=str(checkpoint),checkpoint_sha256=checksum(checkpoint),
                ppo_transitions=1000000,metrics=dict(success_rate=.3)))
        else:
            checkpoint=folder/'supervised/initialized.pt'
            provenance=dict(kind='supervised_actor_initialization',passed=True,
                code_fingerprint=recovery.ORIGINAL_FINGERPRINT,
                source_environment_steps=0,parent_transfer=None,
                clone=dict(metrics=dict(success_rate=.93,rejection_rate=.02)),
                teacher=dict(metrics=dict(success_rate=.94)),
                datasets=[dict(path=str(dataset))],
                evaluation=dict(transferred_policy=dict(success_rate=.93,rejection_rate=.02,episodes=300,commands=10000,failure_rate=.02)))
            agent=PPOAgent(8,4,task['config'])
            save_checkpoint(checkpoint,agent,task['config'],environment_steps=0,update_count=0,
                best_success_rate=.93,transfer_provenance=provenance)
            write(checkpoint.parent/'supervised.json',provenance)
    return original,manifest


def test_prepare_preserves_completed_lineages_and_recovery_dependencies(tmp_path,monkeypatch):
    original,manifest=fixture(tmp_path,monkeypatch)
    before={str(p):checksum(p) for p in original.rglob('*') if p.is_file()}
    output=tmp_path/'recovery'
    result=recovery.prepare(original,output)
    assert result['tasks']==manifest['tasks'] and result['suites']==manifest['suites']
    assert result['advancement']==manifest['advancement']
    assert set(result['recovery']['initializations'])==set(map(str,range(6,12)))
    assert len(list((output/'interception').glob('*/result.json')))==6
    assert '--array=6-11' in (output/'recover-interception.slurm').read_text()
    assert before=={str(p):checksum(p) for p in original.rglob('*') if p.is_file()}
    # Simulated scheduler checks parallel recovery/qualification and joined gate.
    bindir=tmp_path/'bin';bindir.mkdir();log=tmp_path/'calls';log.touch()
    sbatch=bindir/'sbatch';sbatch.write_text('#!/bin/bash\nn=$(wc -l < "$FAKE_LOG")\necho "$*" >> "$FAKE_LOG"\necho $((100+n))\n');sbatch.chmod(0o755)
    env=os.environ | dict(PATH=str(bindir)+':'+os.environ['PATH'],FAKE_LOG=str(log),
        FEASIBLE_REPO=str(Path.cwd()),FEASIBLE_EXPERIMENT=str(output),FEASIBLE_PYTHON='fake')
    p=subprocess.run(['bash',str(output/'submit_recovery.sh')],env=env,text=True,capture_output=True)
    assert p.returncode==0,p.stderr
    calls=log.read_text().splitlines()
    assert len(calls)==7
    assert '--array=1' in calls[1] and '--array=1' in calls[2]
    assert '--dependency=afterok:101' in calls[2]
    assert '--dependency=afterok:100:102' in calls[3]
    again=subprocess.run(['bash',str(output/'submit_recovery.sh')],env=env,text=True,capture_output=True)
    assert again.returncode!=0 and len(log.read_text().splitlines())==7


def test_prepare_rejects_changed_saved_actor_before_output(tmp_path,monkeypatch):
    original,manifest=fixture(tmp_path,monkeypatch)
    task=manifest['tasks'][0]
    Path(read(path_for(original,'interception',task)/'result.json')['checkpoint']).write_bytes(b'changed')
    with pytest.raises(ValueError,match='artifact changed'):
        recovery.prepare(original,tmp_path/'recovery')
    assert not (tmp_path/'recovery').exists()

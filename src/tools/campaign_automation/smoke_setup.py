#!/usr/bin/env python3
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Create an isolated two-stage Slurm smoke fixture; never trains a policy."""
import argparse
import json
from pathlib import Path
import sys

from controller import fingerprint, write

STUB = '''import argparse, json, os, shlex, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('command')
p.add_argument('--root', type=Path, required=True)
p.add_argument('--stage', required=True)
a=p.parse_args()
d=a.root/a.stage
d.mkdir(parents=True, exist_ok=True)
def save(path, data):
    path.write_text(json.dumps(data))
if a.command=='prepare':
    save(d/'tasks.json', {'tasks':[{},{}]})
    print(shlex.join(['sbatch','-p','compsci','--nodes=1','--ntasks=1',
        '--cpus-per-task=1','--mem=128M','--time=00:02:00','--array=0-1',
        'decision_making/cluster/campaign.sbatch','--root',str(a.root),'--stage',a.stage]))
elif a.command=='run-task':
    attempt=d/('task_%04d'%int(os.environ['SLURM_ARRAY_TASK_ID']))/'attempt_0000'
    attempt.mkdir(parents=True)
    save(attempt/'status.json', {'state':'running'})
    time.sleep(2)
    if json.loads((a.root/'campaign.json').read_text()).get('smoke_fail'):
        save(attempt/'status.json', {'state':'failed'})
        raise SystemExit(1)
    save(attempt/'result.json', {})
    save(attempt/'status.json', {'state':'complete'})
elif a.command=='collect':
    assert all(json.loads((d/('task_%04d'%i)/'attempt_0000/status.json').read_text())['state']=='complete' for i in range(2))
    save(d/'collected.json', {'smoke':True})
'''


def main():
    """Build a fake repo with a stub campaign module and a pre-collected campaign root."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--fail', action='store_true')
    p.add_argument('--dependency-root', type=Path)
    a = p.parse_args()
    repo = a.directory.resolve()
    repo.mkdir(parents=True, exist_ok=False)
    folder = repo / 'decision_making/cluster'
    folder.mkdir(parents=True)
    (folder / 'campaign.py').write_text(STUB)
    (folder / 'campaign.sbatch').write_text('#!/bin/bash\nset -euo pipefail\nexec "$PYTHON" -m decision_making.cluster.campaign run-task "$@"\n')
    (repo / '.venv/bin').mkdir(parents=True)
    (repo / '.venv/bin/python').symlink_to(sys.executable)
    root = repo / 'runs/smoke'
    root.mkdir(parents=True)
    write(root / 'campaign.json', dict(code_fingerprint=fingerprint(repo),
          slurm={'partition':'compsci'}, smoke_fail=a.fail))
    # Optionally make this fixture wait on another smoke campaign's test stage
    if a.dependency_root:
        import hashlib
        path = root / 'campaign.json'
        config = json.loads(path.read_text())
        dependency_root = a.dependency_root.resolve()
        config['workflow'] = dict(stages=['pool','test'], dependency=dict(
            root=str(dependency_root), stages=['test'],
            campaign_sha256=hashlib.sha256((dependency_root/'campaign.json').read_bytes()).hexdigest()))
        write(path, config)
    # Mark the early stages collected so only the last two run
    for stage in ['pilot', 'interception-search', 'interception-confirm', 'parents', 'return-search', 'return-confirm']:
        (root / stage).mkdir()
        write(root / stage / 'collected.json', {'smoke':True})
    print(json.dumps(dict(repo=str(repo), root=str(root))))


if __name__ == '__main__':  # run as a script
    main()

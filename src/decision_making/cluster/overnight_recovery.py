# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Prepare corrected overnight experiments; submission remains controller-owned."""
import copy
from pathlib import Path

from .experiments import read, write, checksum, ranked_candidates
from .campaign import prepare

RECOVERY_STAGES = ['interception-confirm', 'parents', 'return-search',
                   'return-confirm', 'pool', 'test']


def recovery_config(source):
    """Derive a velocity-recovery campaign that reconfirms the source's best interception config."""
    source = Path(source)
    c = copy.deepcopy(read(source / 'campaign.json'))
    candidates = read(source / 'interception-search/collected.json')['candidates']
    winner = ranked_candidates(candidates, 1)[0]
    # The winning checkpoint must be the one that was collected
    if checksum(winner['checkpoint']) != winner['checkpoint_sha256']:
        raise ValueError('Original winning checkpoint checksum changed')
    c['interception']['config'] = copy.deepcopy(winner['config'])
    c['confirmation_seeds'] = [101, 102, 103]
    c['interception']['config']['curriculum']['reference_steps'] = 1000000
    c['slurm'].update(cpus=8, mem_gb=8, concurrency=3)
    c['workflow'] = dict(type='velocity-recovery', stages=RECOVERY_STAGES,
                         source_root=str(source), source_sha256=checksum(source/'campaign.json'),
                         selected_from=winner['id'])
    c.pop('code_fingerprint', None)
    return c


def freeze(c, root, stage, nice=0):
    """Write the input config beside a new campaign root and prepare its first stage."""
    c = copy.deepcopy(c)
    c.pop('code_fingerprint', None)
    c['slurm']['nice'] = nice
    path = Path(root).parent / (Path(root).name + '_input.json')
    # Never reuse an existing root or input file
    if path.exists() or Path(root).exists():
        raise FileExistsError(root)
    write(path, c)
    return prepare(path, root, stage)

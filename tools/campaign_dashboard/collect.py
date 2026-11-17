"""Read-only, standard-library collector; also executed over SSH via stdin."""
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime, timezone

NAMES = {'campaign.json', 'config.json', 'metadata.json', 'summary.json',
         'tasks.json', 'status.json', 'result.json', 'collected.json',
         'pool.json', 'test_report.json', 'report.json', 'comparison.json', 'state.json',
         'events.jsonl', 'metrics.csv', 'journal.log'}
SKIP = {'source', 'checkpoints', '.git', '.venv', '__pycache__', 'evaluation'}


def collect(config):
    files, warnings, roots, registrations = {}, [], set(), []
    total = 0

    def read(path):
        nonlocal total
        key = str(path)
        if key in files:
            return
        limit = 24_000_000 if path.name == 'journal.log' else 5_000_000
        try:
            if path.stat().st_size > limit:
                warnings.append('Artifact too large: ' + key)
                return
            data = path.read_text()
            total += len(data.encode())
            if total > 180_000_000:
                raise RuntimeError('Snapshot exceeds 180 MB collection limit')
            files[key] = data
        except (OSError, UnicodeError) as e:
            warnings.append(key + ': ' + str(e))

    for home in config.get('controller_homes', []):
        for p in Path(home).glob('state/*/config.json'):
            if p.parent.name.startswith('smoke'):
                continue
            try:
                registration = json.loads(p.read_text())
                roots.add(registration['root'])
                registrations.append(dict(path=str(p), **registration))
                for name in ('config.json', 'state.json', 'events.jsonl'):
                    if (p.parent / name).exists():
                        read(p.parent / name)
            except (OSError, ValueError, KeyError) as e:
                warnings.append(str(p) + ': ' + str(e))
    for base in config.get('search_directories', []):
        base = Path(base)
        candidates = [base] if (base / 'campaign.json').exists() else list(base.glob('*/decision_making/runs/*'))
        for p in candidates:
            if (p / 'campaign.json').exists() and any(p.glob('*/tasks.json')):
                roots.add(str(p))
    for root in sorted(roots):
        if not Path(root).is_dir():
            warnings.append('Missing campaign directory: ' + root)
            continue
        for directory, dirs, names in os.walk(root):
            dirs[:] = [d for d in dirs if d not in SKIP and not Path(directory, d).is_symlink()]
            for name in names:
                if name in NAMES:
                    p = Path(directory, name)
                    if not p.is_symlink():
                        read(p)
    jobs = []
    try:
        result = subprocess.run(['squeue', '--me', '--json'], capture_output=True, text=True, timeout=25)
        if result.returncode:
            raise ValueError(result.stderr.strip())
        response = json.loads(result.stdout)
        if response.get('errors'): raise ValueError(str(response['errors']))
        jobs = response.get('jobs', [])
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        warnings.append('Scheduler unavailable: ' + str(e))
    return dict(collected_at=datetime.now(timezone.utc).isoformat(), files=files,
                roots=sorted(roots), registrations=registrations, jobs=jobs, warnings=warnings)


if __name__ == '__main__':
    import sys
    print(json.dumps(collect(json.loads(sys.argv[1]))))

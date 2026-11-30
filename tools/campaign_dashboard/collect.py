"""Read-only, standard-library collector; also executed over SSH via stdin."""
import json
import csv
import io
import os
from pathlib import Path
import subprocess
from datetime import datetime, timezone
import re

NAMES = {'campaign.json', 'config.json', 'metadata.json', 'summary.json',
         'tasks.json', 'status.json', 'result.json', 'collected.json',
         'pool.json', 'test_report.json', 'report.json', 'comparison.json', 'reward_ablation.json', 'state.json',
         'events.jsonl', 'metrics.csv', 'journal.log', 'experiment.json',
         'qualification.json', 'supervised.json', 'dataset.json', 'collection.json',
         'evaluation_context.json', 'evaluation_config.json', 'comparison_contract.json', 'jobs.txt'}
SKIP = {'source', 'checkpoints', '.git', '.venv', '__pycache__', 'evaluation'}
INCOMING_METRIC = re.compile(
    r'^(?:incoming_|(?:training_)?mean_(?:goal_reward|approach_reward|slow_approach_penalty|'
    r'behind_penalty|collision_reward|puck_still_penalty|rejection_penalty|parking_penalty)_total$)')
PATRICKS_METRIC = re.compile(
    r'^(?:(?:(?:crawl_direct|crawl_low|crawl_high|direct|left_bank|right_bank|stationary|drifting|fast)_)?'
    r'(?:feasible_return_rate|initially_feasible_episodes|feasible_contacts|feasible_misses|fallback_rate|'
    r'fallback_failures|stall_rate|mean_launch_speed|mean_incoming_speed)|'
    r'(?:crawl_direct|crawl_low|crawl_high|direct|left_bank|right_bank|stationary|drifting|fast)_'
    r'(?:successful_return_rate|goal_scored_rate|goal_conceded_rate|opponent_back_wall_rate|timeout_rate|'
    r'command_rejection_rate)|curriculum_phase|defensive_(?:infeasible_)?concession_rate|'
    r'defensive_(?:baseline|infeasible)_save_episodes)$')


def collect(config):
    files, warnings, roots, registrations = {}, [], set(), []
    total = 0
    total_limit = 180_000_000
    curve_sampling = {}

    def read(path, *, large_search=False):
        nonlocal total
        key = str(path)
        if key in files:
            return
        bulk = large_search and path.name in ('tasks.json','collected.json','comparison.json','campaign.json','comparison_contract.json')
        limit = 128_000_000 if bulk else 24_000_000 if path.name == 'journal.log' else 5_000_000
        try:
            if path.stat().st_size > limit:
                warnings.append('Artifact too large: ' + key)
                return
            data = path.read_text()
            if large_search and path.name == 'metrics.csv':
                rows=list(csv.DictReader(io.StringIO(data)))
                if rows:
                    # Preserve every development evaluation, endpoints, and at
                    # most 64 evenly spaced training rows. Source files stay intact.
                    keep={i for i,row in enumerate(rows) if row.get('success_rate')}
                    keep.update((len(rows)-1)*i//63 for i in range(64))
                    fields=[k for k in rows[0] if k in ('environment_steps','elapsed_seconds','steps_per_second',
                        'success_rate','mean_return','successful_return_rate','win_rate','goal_scored_rate',
                        'goal_conceded_rate','command_rejection_rate','mean_score_difference','timeout_rate',
                        'contact_rate','opponent_back_wall_rate',
                        'raw_std_min','raw_std_max','training_mean_task_reward_total','training_mean_rejection_penalty_total',
                        'mean_path_length_m','mean_stationary_seconds','mean_contact_count')
                        or INCOMING_METRIC.match(k) or PATRICKS_METRIC.match(k)]
                    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
                    writer.writeheader();writer.writerows(rows[i] for i in sorted(keep));data=stream.getvalue()
                    curve_sampling[key]=dict(source_rows=len(rows),retained_rows=len(keep),
                        note='All development evaluations plus endpoints and up to 64 training samples; full CSV remains on source.')
            if bulk:
                data=json.dumps(json.loads(data),separators=(',',':'))
            total += len(data.encode())
            if total > total_limit:
                raise RuntimeError(f'Snapshot exceeds {total_limit//1000000} MB collection limit')
            files[key] = data
        except (OSError, UnicodeError, ValueError) as e:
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
    def recognized(path):
        if (path/'campaign.json').is_file():
            return True
        try:
            legacy = json.loads((path/'experiment.json').read_text())
            return bool(legacy.get('tasks')) and all(
                isinstance(t,dict) and {'stage','condition','seed','config'} <= set(t)
                for t in legacy['tasks'])
        except (OSError,ValueError,TypeError):
            return False

    for base in config.get('search_directories', []):
        base = Path(base)
        candidates = ([base] if recognized(base) else
                      list(base.glob('*/decision_making/runs/*')) +
                      list(base.glob('*/*/decision_making/runs/*'))) # optional category/checkout layout
        for p in candidates:
            if recognized(p):
                roots.add(str(p))
    for root in sorted(roots):
        if not Path(root).is_dir():
            warnings.append('Missing campaign directory: ' + root)
            continue
        try:
            large_search = bool(json.loads((Path(root)/'campaign.json').read_text()).get('workflow',{}).get('search'))
        except (OSError,ValueError):
            large_search = False
        if large_search:
            total_limit = 512_000_000
        for directory, dirs, names in os.walk(root):
            dirs[:] = [d for d in dirs if d not in SKIP and not Path(directory, d).is_symlink()]
            for name in names:
                if name in NAMES:
                    p = Path(directory, name)
                    if not p.is_symlink():
                        read(p,large_search=large_search)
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
                roots=sorted(roots), registrations=registrations, jobs=jobs, warnings=warnings,curve_sampling=curve_sampling)


if __name__ == '__main__':
    import sys
    print(json.dumps(collect(json.loads(sys.argv[1]))))

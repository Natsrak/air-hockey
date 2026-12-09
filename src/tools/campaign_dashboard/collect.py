# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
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
BULK_JSON = {'tasks.json', 'collected.json', 'comparison.json', 'campaign.json',
             'comparison_contract.json', 'result.json', 'test_report.json', 'report.json',
             'manifest.json', 'ranking.json'}
TRAINING_METRICS = ('actor_loss', 'critic_loss', 'mean_episode_return')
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


def collect(config, cache=None):
    """Gather campaign artifacts, Slurm jobs and run timings changed since `cache`."""
    files, warnings, roots, registrations = {}, [], set(), []
    standalone_roots = set()
    fingerprints = {}
    cache = cache or {}
    cached_files = cache.get('files', {})
    legacy_before_ns = cache.get('legacy_before_ns', 0)
    total = 0
    total_limit = 512_000_000
    curve_sampling = {}
    visited = set()
    deferred = 0
    training = {}
    training_jobs = {}

    def read(path, *, large_search=False):
        """Add one artifact's text to the bundle unless cached, too large or changing."""
        nonlocal total, deferred
        key = str(path)
        if key in visited:  # already read this refresh
            return
        visited.add(key)
        bulk = path.name in BULK_JSON
        limit = 128_000_000 if bulk else 24_000_000 if path.name in ('journal.log', 'metrics.csv') else 5_000_000
        try:
            stat = path.stat()
            fingerprint = [stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size]
            # Unchanged since the dashboard's cached copy: send only the fingerprint
            if key in cached_files and (cached_files[key] == fingerprint or
                    cached_files[key] is None and stat.st_mtime_ns <= legacy_before_ns):
                fingerprints[key] = fingerprint
                return
            if stat.st_size > limit:  # over the per-file size cap
                warnings.append('Artifact too large: ' + key)
                return
            data = path.read_text()
            current = path.stat()
            # Skip files still being written; next refresh picks them up
            if [current.st_mtime_ns, current.st_ctime_ns, current.st_size] != fingerprint:
                warnings.append('Artifact changed during refresh; will retry: ' + key)
                return
            sampling = None
            # Downsample large learning curves before sending them
            if path.name == 'metrics.csv' and (large_search or stat.st_size > 5_000_000):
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
                        'mean_path_length_m','mean_stationary_seconds','mean_contact_count',*TRAINING_METRICS)
                        or INCOMING_METRIC.match(k) or PATRICKS_METRIC.match(k)]
                    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
                    writer.writeheader();writer.writerows(rows[i] for i in sorted(keep));data=stream.getvalue()
                    sampling=dict(source_rows=len(rows),retained_rows=len(keep),
                        note='All development evaluations plus endpoints and up to 64 training samples; full CSV remains on source.')
            # Validate JSON; re-serialize bulky files compactly
            if path.suffix == '.json':
                document = json.loads(data)
                if bulk:
                    data = json.dumps(document, separators=(',', ':'))
            size = len(data.encode())
            if total + size > total_limit:  # over this refresh's transfer budget: defer
                deferred += 1
                return
            total += size
            files[key] = data
            fingerprints[key] = fingerprint
            if sampling:  # note how the curve was downsampled
                curve_sampling[key] = sampling
        except (OSError, UnicodeError, ValueError) as e:
            warnings.append(key + ': ' + str(e))

    # Campaigns registered with the automation controller
    for home in config.get('controller_homes', []):
        for p in Path(home).glob('state/*/config.json'):
            if p.parent.name.startswith('smoke'):  # ignore smoke-test fixtures
                continue
            try:
                registration = json.loads(p.read_text())
                roots.add(registration['root'])
                registrations.append(dict(path=str(p), **registration))
                # Controller config, state and event log
                for name in ('config.json', 'state.json', 'events.jsonl'):
                    if (p.parent / name).exists():
                        read(p.parent / name)
            except (OSError, ValueError, KeyError) as e:
                warnings.append(str(p) + ': ' + str(e))
    def recognized(path):
        """Tell whether a directory is a campaign, standalone study, or legacy experiment."""
        if (path/'campaign.json').is_file():  # standard campaign
            return True
        standalone = ((path/'jobs.tsv').is_file() and
                      any((path/name).is_file() for name in ('spec.json', 'manifest.json', 'report.json')))
        # Otherwise look for a standalone study manifest
        if not standalone:
            try:
                manifest = json.loads((path/'manifest.json').read_text())
                standalone = isinstance(manifest, dict) and (
                    {'learner', 'parent_sha256', 'tasks'} <= manifest.keys()
                    or {'stage', 'source', 'settings', 'seed'} <= manifest.keys()
                    and manifest['stage'] in ('cycle', 'defense'))
            except (OSError, ValueError):
                pass
        if standalone:  # remember it for the standalone file set
            standalone_roots.add(str(path))
            return True
        try:
            legacy = json.loads((path/'experiment.json').read_text())
            return bool(legacy.get('tasks')) and all(
                isinstance(t,dict) and {'stage','condition','seed','config'} <= set(t)
                for t in legacy['tasks'])
        except (OSError,ValueError,TypeError):
            return False

    # Unregistered campaigns found under the configured search directories
    for base in config.get('search_directories', []):
        base = Path(base)
        candidates = ([base] if recognized(base) else
                      [p for pattern in ('*/decision_making/runs/*', '*/*/decision_making/runs/*',
                                         '*/run', '*/results', '*/manifest.json')
                       for p in (match.parent if match.is_file() else match for match in base.glob(pattern))])
        for p in candidates:
            if recognized(p):  # keep only real campaign roots
                roots.add(str(p))
    def latest_run(root):
        """Return a root's modification time, or 0 if it is unreadable."""
        try:
            return Path(root).stat().st_mtime_ns
        except OSError:
            return 0

    # Read newest roots first so the transfer budget favors recent work
    for root in sorted(roots, key=lambda key: (-latest_run(key), key)):
        if not Path(root).is_dir():  # registered but deleted
            warnings.append('Missing campaign directory: ' + root)
            continue
        # Standalone studies: read a fixed file list and the job ledger
        if root in standalone_roots:
            for name in ('jobs.tsv', 'spec.json', 'manifest.json', 'report.json', 'ranking.json',
                         'summary.json', 'baseline.json', 'pilot_report.json', 'smoke/report.json'):
                artifact = Path(root, name)
                if artifact.is_file() and not artifact.is_symlink():  # skip links out of the tree
                    read(artifact)
            ledger = Path(root, 'jobs.tsv')
            if ledger.is_file():  # map Slurm jobs to trained runs
                try:
                    collect_training_runs(Path(root), ledger.read_text(), training, training_jobs)
                except OSError as error:
                    warnings.append(f'{ledger}: {error}')
            continue
        try:
            large_search = bool(json.loads((Path(root)/'campaign.json').read_text()).get('workflow',{}).get('search'))
        except (OSError,ValueError):
            large_search = False
        # Walk the campaign tree, skipping checkpoints, sources and symlinks
        for directory, dirs, names in os.walk(root):
            dirs[:] = [d for d in dirs if d not in SKIP and not Path(directory, d).is_symlink()]
            for name in names:
                if name in NAMES:  # known artifact file names only
                    p = Path(directory, name)
                    if not p.is_symlink():
                        read(p,large_search=large_search)
    jobs = []
    try:
        result = subprocess.run(['squeue', '--me', '--json'], capture_output=True, text=True, timeout=25)
        if result.returncode:  # squeue failed
            raise ValueError(result.stderr.strip())
        response = json.loads(result.stdout)
        if response.get('errors'): raise ValueError(str(response['errors']))  # Slurm-reported errors
        jobs = response.get('jobs', [])
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        warnings.append('Scheduler unavailable: ' + str(e))
    # Look up wall time of completed training jobs from Slurm accounting
    if training_jobs:
        try:
            result = subprocess.run(['sacct', '-X', '-n', '-P', '-j', ','.join(training_jobs),
                                     '--format=JobID%80,State,ElapsedRaw'],
                                    capture_output=True, text=True, timeout=25, check=True)
            # Each line is "job[_task]|state|seconds"
            for line in result.stdout.splitlines():
                job_task, state, seconds = line.split('|')
                job, _, task = job_task.partition('_')
                if state != 'COMPLETED' or not seconds.isdecimal():  # time only finished jobs
                    continue
                for run in training_jobs.get(job, {}).get(int(task) if task.isdecimal() else 0, []):  # runs from this array task
                    run['seconds'] = int(seconds)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            warnings.append('Training job timing unavailable: ' + str(error))
    if deferred:  # tell the user to refresh again for the rest
        warnings.append(f'{deferred} artifacts deferred at the {total_limit//1000000} MB transfer limit. Refresh again to continue.')
    return dict(collected_at=datetime.now(timezone.utc).isoformat(), files=files,
                roots=sorted(roots), registrations=registrations, jobs=jobs, warnings=warnings,
                curve_sampling=curve_sampling, fingerprints=fingerprints, training=training)


def collect_training_runs(root, ledger, training, training_jobs):
    """Count actual trained array entries. Successful skips never wrote a trained policy."""
    records = training[str(root)] = {}
    # Each ledger line is "<stage> <job id>"
    for line in ledger.splitlines():
        parts = line.split()
        if len(parts) != 2:  # malformed line
            continue
        stage, job = parts
        if stage not in ('screen', 'train', 'confirm') or not job.isdecimal():  # not a training stage
            continue
        directory = root / ('confirm' if stage == 'train' else stage)
        # Per-task result files are named by array index
        for path in directory.glob('*.json'):
            if not path.stem.isdecimal():
                continue
            try:
                row = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            steps = row.get('steps')
            if not isinstance(steps, int) or steps <= 0 or row.get('skipped'):  # nothing was trained
                continue
            record = records.setdefault(f'{directory.name}/{path.stem}', {'seconds': None})
            training_jobs.setdefault(job, {}).setdefault(int(path.stem), []).append(record)


if __name__ == '__main__':  # over SSH: config in argv, cache index prepended as CACHE_INDEX
    import sys
    print(json.dumps(collect(json.loads(sys.argv[1]), globals().get('CACHE_INDEX'))))

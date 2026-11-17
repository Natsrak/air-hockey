"""Normalize existing campaign artifacts without importing training code."""
import csv
import hashlib
import io
import json
import posixpath
import shlex
from pathlib import PurePosixPath as Path
import tempfile

METRICS = ('success_rate', 'mean_return', 'successful_return_rate', 'win_rate',
           'goal_scored_rate', 'goal_conceded_rate', 'command_rejection_rate',
           'mean_score_difference', 'timeout_rate')
STAGES = ['pilot', 'interception-search', 'interception-confirm', 'parents',
          'return-search', 'return-confirm', 'pool', 'test', 'match-pilot',
          'match-search', 'match-confirm', 'match-pool', 'match-test',
          'bridge-train', 'bridge-evaluation', 'experiment-match',
          'experiment-validation', 'experiment-test']


def job_root(job):
    try:
        tokens = shlex.split(job.get('submit_line') or '')
        value = next((t.split('=', 1)[1] if t.startswith('--root=') else tokens[i+1]
                      for i,t in enumerate(tokens) if t == '--root' or t.startswith('--root=')), None)
        return posixpath.normpath(posixpath.join(job.get('current_working_directory') or '/', value)) if value else None
    except (ValueError, IndexError): return None


def normalize(bundle):
    files = bundle['files']
    warnings = list(bundle.get('warnings', []))

    def read(path, default=None):
        try:
            return json.loads(files[str(path)])
        except KeyError:
            return {} if default is None else default
        except ValueError:
            warnings.append('Incomplete JSON: ' + str(path))
            return {} if default is None else default

    campaigns = []
    for root in bundle['roots']:
        prefix = root.rstrip('/') + '/'
        paths = {p: v for p, v in files.items() if p.startswith(prefix)}
        config = read(prefix + 'campaign.json')
        registration = next((r for r in bundle.get('registrations', []) if r.get('root') == root), {})
        state = read(str(Path(registration.get('path', '/missing')).parent / 'state.json'))
        cid = hashlib.sha256(root.encode()).hexdigest()[:16]
        stages, runs, studies, scores, models = [], [], [], [], []
        reconstructed = {}
        result_by_run = {}
        for p in paths:
            if p.endswith('/result.json'):
                result = read(p)
                for candidate in result.get('candidates', [result]):
                    if candidate.get('run_directory'):
                        result_by_run[candidate['run_directory']] = candidate
        for p in sorted(paths):
            rel = p[len(prefix):]
            parts = rel.split('/')
            if rel.endswith('/export/pool.json'):
                pool = read(p)
                candidates = pool.get('selected', pool.get('candidates', pool.get('policies', [])))
                if isinstance(candidates, dict): candidates = list(candidates.values())
                for candidate in candidates:
                    if not isinstance(candidate, dict): continue
                    checkpoint = candidate.get('checkpoint')
                    if checkpoint:
                        models.append(dict(policy=candidate.get('id', '?'), stage=parts[0],
                            checkpoint=checkpoint, sha256=candidate.get('checkpoint_sha256'),
                            validation={k:v for k,v in candidate.get('validation', {}).items() if k in METRICS},
                            qualification='qualified' if read(prefix + parts[0] + '/collected.json').get('target_met') is True else 'all-seed scoring export' if parts[0] in ('bridge-train', 'experiment-match') else 'inspect qualification'))
            if len(parts) == 2 and parts[-1] == 'tasks.json':
                stage = parts[0]
                latest = {}
                for q in sorted(paths):
                    if q.startswith(prefix + stage + '/') and q.endswith('/status.json'):
                        latest[str(Path(q).parent.parent)] = read(q)
                statuses = list(latest.values())
                collected = read(prefix + stage + '/collected.json')
                tasks = read(p).get('tasks', [])
                stages.append(dict(name=stage, tasks=len(tasks),
                    complete=sum(s.get('state') == 'complete' for s in statuses),
                    failed=sum(s.get('state') == 'failed' for s in statuses),
                    target_met=collected.get('target_met'), collected=bool(collected)))
                for index, task in enumerate(tasks):
                    if 'trial_index' not in task: continue
                    attempt_prefix = prefix + stage + f'/task_{index:04d}/'
                    result_paths = sorted(q for q in paths if q.startswith(attempt_prefix)
                                          and q.endswith('/result.json') and len(q[len(attempt_prefix):].split('/')) == 2)
                    candidates = read(result_paths[-1]).get('candidates', []) if result_paths else []
                    candidate = candidates[0] if candidates else {}
                    config_ = task.get('config', {})
                    params = dict(config_.get('ppo', {}))
                    params['hidden_sizes'] = str(config_.get('network', {}).get('hidden_sizes', []))
                    status_ = latest.get(prefix + stage + f'/task_{index:04d}', {}).get('state', 'pending')
                    reconstructed.setdefault((stage, task.get('search_branch', 0)), []).append(dict(
                        number=task['trial_index'], params=params, value=candidate.get('score'),
                        seed=config_.get('seed'), state='COMPLETE' if candidate else status_.upper()))
            if len(parts) == 2 and parts[-1] in ('collected.json', 'test_report.json', 'comparison.json', 'report.json'):
                report = read(p)
                # Test reports embed original candidates too; only the dedicated test suite is test evidence.
                candidates = (report.get('test_evaluation', {}).get('candidates', [])
                              if parts[-1] == 'test_report.json' else report.get('candidates', []))
                for candidate in candidates:
                    for split, key in [('development', 'metrics'),
                                       ('test' if parts[-1] == 'test_report.json' else 'validation', 'validation')]:
                        if parts[-1] == 'test_report.json' and split == 'development':
                            continue
                        metrics = {k: v for k, v in candidate.get(key, {}).items() if k in METRICS}
                        if metrics:
                            scores.append(dict(stage=parts[0], policy=candidate.get('id', '?'),
                                               split=split, metrics=metrics))
                if parts[-1] == 'report.json':
                    for variant, evaluation in report.get('evaluations', {}).items():
                        for candidate in evaluation.get('candidates', []):
                            scores.append(dict(stage=parts[0], policy=candidate.get('id', '?'),
                                variant=variant, seed=candidate.get('seed'),
                                split='test' if parts[0] == 'experiment-test' else 'validation',
                                metrics={k:v for k,v in candidate.get('validation', {}).items() if k in METRICS}))
            if p.endswith('/metrics.csv'):
                directory = str(Path(p).parent)
                run_config = read(directory + '/config.json')
                metadata = read(directory + '/metadata.json')
                training_result = result_by_run.get(directory, {})
                rows = []
                for row in csv.DictReader(io.StringIO(paths[p])):
                    try:
                        # Reject truncated rows, even when a trailing field we don't plot is malformed.
                        numeric = {k: float(v) for k, v in row.items() if k and v not in ('', None)}
                        values = {k:v for k,v in numeric.items() if k in METRICS or k in ('environment_steps', 'elapsed_seconds', 'steps_per_second')}
                        if 'environment_steps' in values:
                            rows.append(values)
                    except (TypeError, ValueError):
                        continue
                # Full resolution stays in raw cache; cap plot payload deterministically.
                stride = max(1, len(rows) // 1200)
                sampled = rows[::stride]
                if rows and sampled[-1] != rows[-1]:
                    sampled.append(rows[-1])
                runs.append(dict(id=rel.rsplit('/', 1)[0], stage=parts[0],
                    name=Path(directory).name, seed=run_config.get('seed', metadata.get('seed')),
                    architecture=run_config.get('network', {}).get('hidden_sizes', []),
                    initialization=training_result.get('initialization', metadata.get('initialization', run_config.get('initialization'))),
                    revision=metadata.get('revision') or config.get('code_fingerprint'),
                    rows=sampled, config=run_config))
            if p.endswith('/journal.log'):
                try:
                    studies.extend(load_journal(paths[p], rel))
                except Exception as e:
                    warnings.append('Journal ' + rel + ': ' + str(e))
        status = state.get('mode', 'historical')
        related_jobs = []
        for job in bundle.get('jobs', []):
            submit = str(job.get('submit_line', ''))
            if job_root(job) == posixpath.normpath(root):
                related_jobs.append(dict(id=job.get('job_id'), state=job.get('job_state'),
                                         name=job.get('name'), stage=submit.split('--stage ')[-1].split()[0] if '--stage ' in submit else None))
        if related_jobs and status == 'historical':
            status = 'active'
        if status == 'active' and state.get('dependency') and not related_jobs:
            status = 'waiting'
        for (stage, branch), trials in reconstructed.items():
            studies.append(recorded_study(stage + ' · branch ' + str(branch), trials))
        for model in models:
            model['test'] = [s for s in scores if s['policy'] == model['policy'] and s['split'] == 'test']
        architectures = {'×'.join(map(str, r['architecture'])) for r in runs if r['architecture']}
        for kind in ('interception', 'return', 'match'):
            section = config.get(kind, {})
            if isinstance(section, dict) and isinstance(section.get('config'), dict):
                layers = section['config'].get('network', {}).get('hidden_sizes', [])
                if layers: architectures.add('×'.join(map(str, layers)))
        from datetime import datetime
        started = registration.get('registered_at')
        elapsed = max(0, datetime.fromisoformat(bundle['collected_at']).timestamp() - started) if isinstance(started, (int, float)) else None
        stages.sort(key=lambda s: STAGES.index(s['name']) if s['name'] in STAGES else len(STAGES))
        campaigns.append(dict(id=cid, name=registration.get('name', Path(root).name),
            status=status, stage=state.get('stage') or next((j['stage'] for j in related_jobs if j['stage']), None),
            reason=state.get('reason') or ('Waiting for upstream ' + ', '.join(state['dependency'].get('stages', [])) if status == 'waiting' else None),
            elapsed_seconds=elapsed,
            updated=state.get('updated'), stages=stages, runs=runs, studies=studies,
            scores=scores, jobs=related_jobs, scheduler_known=not any('Scheduler unavailable' in w for w in warnings),
            revision='corrected' if 'corrected' in root or 'recovery_20261117' in root else 'original / unspecified',
            family='scoring' if 'scoring' in root else 'timed' if 'time_' in root else 'hardware' if 'hardware' in root else 'velocity',
            architectures=sorted(architectures),
            config=config, models=models))
    # Round-trip eliminates NaN/Infinity from partially written metrics or library output.
    import math
    def clean(value):
        if isinstance(value, float) and not math.isfinite(value): return None
        if isinstance(value, dict): return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list): return [clean(v) for v in value]
        return value
    return clean(dict(schema_version=1, collected_at=bundle['collected_at'], campaigns=campaigns, warnings=warnings))


def recorded_study(name, trials):
    """Reconstruct visualization only; never persist a study or sample new trials."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.create_study(direction='maximize')
    complete = [t for t in trials if t['value'] is not None]
    for t in complete:
        distributions = {k:optuna.distributions.CategoricalDistribution(list(dict.fromkeys(
            row['params'][k] for row in complete if k in row['params']))) for k in t['params']}
        study.add_trial(optuna.trial.create_trial(params=t['params'], distributions=distributions, value=t['value']))
    figures = {}
    if complete:
        from optuna import visualization as vis
        from plotly.utils import PlotlyJSONEncoder
        figures = {label:json.loads(json.dumps(factory(study), cls=PlotlyJSONEncoder)) for label,factory in [
            ('Optimization history', vis.plot_optimization_history), ('Parameter relationships', vis.plot_parallel_coordinate)]}
    return dict(name=name, source='Recorded task manifest (reconstructed, not an original journal)',
                trials=trials, figures=figures,
                importance_note='Reconstructed from frozen task configs and final scores; categorical axes show observed values. Original sampling distributions are not inferred.')


def load_journal(text, source):
    import optuna
    from optuna.storages.journal import JournalFileBackend
    from plotly.utils import PlotlyJSONEncoder
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    # Ignore only an incomplete final record. Never edit the source journal.
    lines = text.splitlines(keepends=True)
    if lines:
        try: json.loads(lines[-1])
        except ValueError: lines.pop()
    with tempfile.TemporaryDirectory() as tmp:
        from pathlib import Path as LocalPath
        path = LocalPath(tmp) / 'journal.log'
        path.write_text(''.join(lines))
        storage = optuna.storages.JournalStorage(JournalFileBackend(str(path)))
        output = []
        for summary in optuna.get_all_study_summaries(storage):
            study = optuna.load_study(study_name=summary.study_name, storage=storage)
            trials = [dict(number=t.number, state=t.state.name, value=t.value,
                           params=t.params, seed=t.user_attrs.get('seed')) for t in study.trials]
            figures = {}
            complete = [t for t in study.trials if t.state.name == 'COMPLETE' and t.value is not None]
            if complete:
                from optuna import visualization as vis
                for label, factory in [('Optimization history', vis.plot_optimization_history),
                                       ('Parameter relationships', vis.plot_parallel_coordinate)]:
                    if label.startswith('Parameter') and not any(t.params for t in complete): continue
                    try: figures[label] = json.loads(json.dumps(factory(study), cls=PlotlyJSONEncoder))
                    except (ValueError, RuntimeError): pass
                if len(complete) >= 10 and any(t.params for t in complete):
                    try: figures['Parameter importance'] = json.loads(json.dumps(vis.plot_param_importances(study), cls=PlotlyJSONEncoder))
                    except (ValueError, RuntimeError, ImportError): pass
            output.append(dict(name=summary.study_name, source=source, trials=trials, figures=figures,
                importance_note='Importance omitted for small studies; inspect parameter relationships instead.'))
        return output

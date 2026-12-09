# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Normalize existing campaign artifacts without importing training code."""
import csv
from collections import Counter
import hashlib
import io
import json
import math
import posixpath
import shlex
from pathlib import PurePosixPath as Path
import tempfile
from .collect import INCOMING_METRIC, PATRICKS_METRIC, TRAINING_METRICS
from .standalone import standalone_campaign

METRICS = ('success_rate', 'mean_return', 'successful_return_rate', 'win_rate',
           'goal_scored_rate', 'goal_conceded_rate', 'command_rejection_rate',
           'contact_rate', 'opponent_back_wall_rate',
           'goal_difference_per_100', 'aimed_shot_rate', 'aimed_shot_conversion',
           'mean_aim_reward_total', 'mean_rejected_seconds',
           'mean_refires', 'refire_episode_rate', 'post_refire_goal_rate',
           'post_refire_concession_rate', 'post_refire_timeout_rate', 'post_refire_wall_rate',
           'mean_score_difference', 'draw_rate', 'loss_rate', 'scoreless_draw_rate', 'timeout_rate', 'raw_std_min', 'raw_std_max',
           'training_mean_task_reward_total', 'training_mean_rejection_penalty_total',
           'mean_path_length_m', 'mean_stationary_seconds', 'mean_contact_count') + TRAINING_METRICS + tuple(
               label + '_duration_' + metric for label in ('requested', 'accepted')
               for metric in ('count', 'min_s', 'p50_s', 'p95_s', 'max_s'))
STAGES = ['pilot', 'interception-search', 'interception-confirm', 'parents',
          'return-search', 'return-confirm', 'pool', 'test', 'match-pilot',
          'match-search', 'match-confirm', 'match-pool', 'match-test',
          'bridge-train', 'bridge-evaluation', 'experiment-match',
          'experiment-validation', 'experiment-test', 'extension']

def is_metric(key):
    """Tell whether a column or key is a metric the dashboard shows."""
    return key in METRICS or INCOMING_METRIC.match(key) is not None or PATRICKS_METRIC.match(key) is not None


def training_runtime(rows, summary):
    """Sum elapsed session timers, using the finished summary for the final tail."""
    last = None
    completed = []
    # A drop in elapsed time marks a resumed session; bank the previous session's total
    for row in rows:
        elapsed = row.get('elapsed_seconds')
        if not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed <= 0:  # no usable timer
            continue
        if last is not None and elapsed < last:
            completed.append(last)
        last = elapsed
    elapsed = summary.get('elapsed_seconds')
    if isinstance(elapsed, (int, float)) and math.isfinite(elapsed) and elapsed > 0:  # summary covers the final tail
        last = max(last or 0, elapsed)
    return (sum(completed) + last) if last is not None else None


def add_training_totals(campaign):
    """Fill in a campaign's run count and total training time if not already set."""
    if 'recorded_run_count' in campaign:  # already computed
        return
    timing = [r['training_seconds'] for r in campaign['runs'] if r.get('training_seconds') is not None]
    campaign.update(recorded_run_count=len(campaign['runs']), timed_run_count=len(timing),
                    training_seconds=sum(timing) if timing else None)


def job_root(job):
    """Return the absolute --root a Slurm job was submitted with, or None."""
    try:
        tokens = shlex.split(job.get('submit_line') or '')
        value = next((t.split('=', 1)[1] if t.startswith('--root=') else tokens[i+1]
                      for i,t in enumerate(tokens) if t == '--root' or t.startswith('--root=')), None)
        return posixpath.normpath(posixpath.join(job.get('current_working_directory') or '/', value)) if value else None
    except (ValueError, IndexError): return None


def suite_identity(config, context=None, revision=None):
    """Conservative grouping: an unknown historical suite never shares a group."""
    if context is None:  # derive the context from the training config
        context = {k:config.get(k) for k in ('environment','interface_version','observation_schema','environment_kwargs')}
        context['seed_start'] = config.get('training',{}).get('evaluation_seed_start')
        context['episodes'] = config.get('training',{}).get('evaluation_episodes')
    return hashlib.sha256(json.dumps(dict(context=context,source=revision),sort_keys=True).encode()).hexdigest()


def verified_task_suite(campaign, context, condition):
    """Group native interfaces only after checking the recorded task contract."""
    contract = campaign.get('comparison_contract', {})
    # Only action-interface comparisons with matching code qualify
    if (contract.get('kind') != 'action-interface' or condition not in ('xy', 'xy_velocity')
            or not context or contract.get('code_fingerprint') != campaign.get('code_fingerprint')):
        return None
    context = json.loads(json.dumps(context))
    environment = context.get('environment', '').removesuffix('_2d')
    native = contract.get('native_interfaces', {}).get(environment, {}).get(condition, {})
    # Interface version and action mode must be the condition's native ones
    if (context.pop('interface_version', None) != native.get('interface_version')
            or context.get('environment_kwargs', {}).pop('action_mode', None) != condition):
        return None
    context['source_fingerprint'] = campaign['code_fingerprint']
    identity = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
    return identity if identity in contract.get('task_suite_ids', {}).values() else None


def paired_patricks_suite(campaign, context):
    """Return one suite ID for learned and enforced defense runs so they compare directly."""
    if campaign.get('workflow', {}).get('type') != 'patricks-env' or not context:  # only Patrick's env campaigns
        return None
    fields = dict(context.get('environment_kwargs', {}))
    if fields.pop('defense_mode', None) not in ('learned', 'enforced') or not context.get('schedule'):  # need a defense mode and schedule
        return None
    shared = dict(context, environment_kwargs=fields)
    return suite_identity({}, shared, campaign.get('code_fingerprint'))


def verified_candidate_suite(campaign, report, candidate):
    """Return a candidate's task-suite ID if its recorded hashes check out, else None."""
    if campaign.get('comparison_contract', {}).get('kind') != 'action-interface':  # no contract to check
        return None
    evaluations = report.get('evaluations', [])
    if not isinstance(evaluations, list):  # malformed report
        return None
    # Find the evaluation that scored this candidate and recompute its IDs
    for evaluation in evaluations:
        if not any(p.get('id') == candidate.get('id') for p in evaluation.get('candidates', [])):
            continue
        config = evaluation.get('config', {})
        context = {k:config.get(k) for k in ('interface_version','environment','observation_schema','environment_kwargs')}
        context['schedule'] = evaluation.get('suite')
        identity = verified_task_suite(campaign, context, candidate.get('condition'))
        native = hashlib.sha256(json.dumps(context,sort_keys=True).encode()).hexdigest()
        # Both recomputed IDs must match what the candidate recorded
        if native == candidate.get('evaluation_suite_id') and identity == candidate.get('task_suite_id'):
            return identity
    return None


def legacy_campaign(root, bundle):
    """Read-only view of archived feasible experiments; no synthetic statuses."""
    prefix=root.rstrip('/')+'/'
    files={k:v for k,v in bundle['files'].items() if k.startswith(prefix)}
    def read(path, default=None):
        """Parse a bundled JSON file, or return a default if missing or invalid."""
        try:return json.loads(files[path])
        except (KeyError,ValueError):return {} if default is None else default
    experiment=read(prefix+'experiment.json')
    recovered=experiment.get('recovery',{})
    stage_names=list(dict.fromkeys(t['stage'] for t in experiment['tasks']))
    stages=[];scores=[];models=[];runs=[];rows=[]
    report=read(prefix+'report.json')
    indexed={(r['task']['stage'],r['task']['condition'],r['task']['seed']):r for r in report.get('lineages',[])}
    reused=0;new_steps=0
    # Tally each stage's task outcomes, scores and models
    for stage in stage_names:
        members=[t for t in experiment['tasks'] if t['stage']==stage]
        complete=failed=skipped=0;qualified=[]
        for task in members:
            name=f"{task['condition']}_seed{task['seed']}"
            directory=prefix+stage+'/'+name+'/'
            result=read(directory+'result.json') or indexed.get((stage,task['condition'],task['seed']),{})
            status=result.get('status','unknown')
            complete+=status=='completed';failed+=status in ('failed','clone_failed')
            skipped+=status=='not_advanced'
            # Completed tasks contribute validation scores and possibly a model
            if status=='completed':
                qualified.append(bool(result.get('qualified')))
                if result.get('reused_result_sha256'):  # reused result vs newly trained steps
                    reused+=1
                else:new_steps+=result.get('ppo_transitions',0)
                common=dict(task['config'])
                common['environment_kwargs']=dict(common.get('environment_kwargs',{}),rejection_penalty_per_second=0.)
                suite=experiment.get('suites',{}).get('validation',{})
                common['training']=dict(common.get('training',{}),evaluation_seed_start=suite.get('seed_start'),evaluation_episodes=suite.get('episodes'))
                identity=suite_identity(common,revision=experiment.get('code_fingerprint'))
                scores.append(dict(stage=stage,policy=name,condition=task['condition'],seed=task['seed'],
                    split='validation',phase='PPO final validation',suite_id=identity,
                    metrics={k:v for k,v in result.get('metrics',{}).items() if is_metric(k)}))
                if result.get('checkpoint') and result.get('checkpoint_sha256'):  # list downloadable checkpoints
                    models.append(dict(policy=name,stage=stage,checkpoint=result['checkpoint'],sha256=result['checkpoint_sha256'],
                        qualification='qualified' if result.get('qualified') else 'unqualified · simulation review',
                        validation={k:v for k,v in result.get('metrics',{}).items() if is_metric(k)},test=[]))
            supervision=read(directory+'supervised/supervised.json')
            if supervision:  # behavior-cloning qualification scores, kept in their own suite
                metrics=supervision.get('clone',{}).get('metrics',{})
                metrics=dict(metrics,command_rejection_rate=metrics.get('rejection_rate'))
                # Qualification distributions differ from PPO evaluation.
                identity=hashlib.sha256(json.dumps(supervision.get('clone',{}).get('episodes',[]),sort_keys=True).encode()).hexdigest()
                scores.append(dict(stage=stage,policy=name,condition=task['condition'],seed=task['seed'],
                    split='qualification',phase='clone qualification · different suite',suite_id='clone:'+identity,
                    metrics={k:v for k,v in metrics.items() if is_metric(k)}))
            rows.append(result)
        stages.append(dict(name=stage,tasks=len(members),complete=complete,failed=failed,skipped=skipped,
            collected=complete+failed+skipped==len(members),
            target_met=any(qualified) if qualified else False if skipped else None))
    # Build a learning curve from each stage run's metrics.csv
    for path, text in files.items():
        if not path.endswith('/metrics.csv'):continue  # curves only
        if path[len(prefix):].split('/')[0] not in stage_names:continue  # outside the experiment's stages
        directory=str(Path(path).parent)
        config=read(directory+'/config.json');context=read(directory+'/evaluation_context.json') or None
        parsed=[]
        # Keep numeric metric columns from rows with a step count
        for row in csv.DictReader(io.StringIO(text)):
            try:
                values={k:float(v) for k,v in row.items() if k and v not in ('',None)}
                if 'environment_steps' not in values:continue  # not a training row
                # Old step-zero rows may contain clone-qualification scores.
                if context is None and values['environment_steps']==0:continue
                parsed.append({k:v for k,v in values.items()
                               if is_metric(k) or k in ('environment_steps', 'elapsed_seconds')})
            except (TypeError,ValueError):continue
        rel=path[len(prefix):].split('/')
        runs.append(dict(id=directory,stage=rel[0],name=Path(directory).name,seed=config.get('seed'),
            condition=rel[1].split('_seed')[0] if len(rel)>1 else None,
            architecture=config.get('network',{}).get('hidden_sizes',[]),initialization=None,
            training_seconds=training_runtime(parsed, read(directory+'/summary.json')),
            revision=experiment.get('code_fingerprint'),rows=parsed[::max(1,len(parsed)//1200)],config=config,
            suite_id=suite_identity(config,context,experiment.get('code_fingerprint')),
            evaluation_note='Historical step-zero qualification excluded; suite inferred from recorded config' if context is None else 'Recorded common suite'))
    active=[]
    ids={line.split()[1] for path,text in files.items() if path.endswith('/submission/jobs.txt')
         for line in text.splitlines() if len(line.split())==2 and line.split()[1].isdigit()}
    # Queued jobs that this experiment submitted
    for job in bundle.get('jobs',[]):
        identifier=str(job.get('array_job_id') or job.get('job_id','')).split('_')[0]
        if identifier in ids:active.append(dict(id=job.get('job_id'),state=job.get('job_state'),name=job.get('name'),stage=None))
    known=[r for r in rows if r.get('status') in ('completed','clone_failed','not_advanced','failed')]
    status='active' if active else 'blocked' if known and any(s['target_met'] is False for s in stages) else 'historical'
    architectures=sorted({'×'.join(map(str,t['config'].get('network',{}).get('hidden_sizes',[]))) for t in experiment['tasks']})
    return dict(id=hashlib.sha256(root.encode()).hexdigest()[:16],name=Path(root).name,status=status,stage=None,
        reason='Read-only standalone history. Execution completion and qualification are separate; unrecorded outcomes remain unknown.',
        elapsed_seconds=None,updated=None,stages=stages,runs=runs,studies=[],scores=scores,jobs=active,
        scheduler_known=not any('Scheduler unavailable' in w for w in bundle.get('warnings',[])),
        revision=experiment.get('code_fingerprint','unrecorded'),family='fixed comparison · historical',architectures=architectures,
        config=experiment,models=models,source_format='legacy_experiment',recovery_of=recovered.get('original'),
        reused_results=reused,newly_trained_steps=new_steps)


def normalize(bundle):
    """Turn a collected artifact bundle into the dashboard's campaign snapshot."""
    files = bundle['files']
    warnings = list(bundle.get('warnings', []))

    def read(path, default=None):
        """Parse a bundled JSON file; warn on truncated JSON and return a default."""
        try:
            return json.loads(files[str(path)])
        except KeyError:
            return {} if default is None else default
        except ValueError:
            warnings.append('Incomplete JSON: ' + str(path))
            return {} if default is None else default

    campaigns = []
    locations = {}
    roots = sorted(bundle['roots'])
    # Build one campaign per root; nested roots are separate campaigns
    for root in bundle['roots']:
        prefix = root.rstrip('/') + '/'
        nested = tuple(other.rstrip('/') + '/' for other in roots if other.startswith(prefix))
        paths = {p: v for p, v in files.items() if p.startswith(prefix) and not p.startswith(nested)}
        config = read(prefix + 'campaign.json')
        # No campaign.json: try the standalone-study, then legacy-experiment formats
        if prefix + 'campaign.json' not in files:
            standalone = standalone_campaign(root, bundle, read)
            if standalone is not None:  # recognized standalone study
                campaigns.append(standalone)
                locations[standalone['id']] = Path(root).parent.name
                continue
        legacy = read(prefix + 'experiment.json')
        if not config and legacy.get('tasks') and all(isinstance(t,dict) and {'stage','condition','seed','config'} <= set(t) for t in legacy['tasks']):  # legacy experiment
            campaigns.append(legacy_campaign(root,bundle))
            locations[campaigns[-1]['id']] = Path(root).parent.name
            continue
        registration = next((r for r in bundle.get('registrations', []) if r.get('root') == root), {})
        state = read(str(Path(registration.get('path', '/missing')).parent / 'state.json'))
        cid = hashlib.sha256(root.encode()).hexdigest()[:16]
        locations[cid] = Path(root).parent.name
        stages, runs, studies, scores, models = [], [], [], [], []
        reconstructed = {}
        result_by_run = {}
        # Index task results by the training run directory they came from
        for p in paths:
            if p.endswith('/result.json'):
                result = read(p)
                for candidate in result.get('candidates', [result]):
                    if candidate.get('run_directory'):  # keep earlier condition/role labels
                        key=candidate['run_directory']
                        result_by_run[key] = dict(candidate, **{k:v for k,v in result_by_run.get(key,{}).items() if k not in candidate or k in ('condition','role')})
        # Dispatch each artifact by its path within the campaign
        for p in sorted(paths):
            rel = p[len(prefix):]
            parts = rel.split('/')
            # Exported pools list the downloadable models
            if rel.endswith('/export/pool.json'):
                pool = read(p)
                candidates = pool.get('selected', pool.get('candidates', pool.get('policies', [])))
                if isinstance(candidates, dict): candidates = list(candidates.values())  # keyed form
                for candidate in candidates:
                    if not isinstance(candidate, dict): continue  # skip malformed entries
                    checkpoint = candidate.get('checkpoint')
                    if checkpoint:  # only entries with a checkpoint are models
                        models.append(dict(policy=candidate.get('id', '?'), stage=parts[0],
                            checkpoint=checkpoint, sha256=candidate.get('checkpoint_sha256'),
                            validation={k:v for k,v in candidate.get('validation', {}).items() if is_metric(k)},
                            qualification=('qualified' if candidate['qualified'] else 'unqualified · simulation review') if 'qualified' in candidate else 'qualified' if read(prefix + parts[0] + '/collected.json').get('target_met') is True else 'all-seed scoring export' if parts[0] in ('bridge-train', 'experiment-match') else 'inspect qualification'))
            # Stage manifest: task progress and reconstructed search trials
            if len(parts) == 2 and parts[-1] == 'tasks.json':
                stage = parts[0]
                latest = {}
                # Latest attempt status per task (sorted, so later attempts win)
                for q in sorted(paths):
                    if q.startswith(prefix + stage + '/') and q.endswith('/status.json'):
                        latest[str(Path(q).parent.parent)] = read(q)
                statuses = list(latest.values())
                collected = read(prefix + stage + '/collected.json')
                tasks = read(p).get('tasks', [])
                stages.append(dict(name=stage, tasks=len(tasks),
                    complete=sum(s.get('state') == 'complete' for s in statuses),
                    failed=sum(s.get('state') == 'failed' for s in statuses),
                    target_met=collected.get('target_met'), execution_complete=collected.get('execution_complete'),
                    qualification_status=collected.get('qualification_status'), collected=bool(collected)))
                # Hyperparameter-search tasks become study trials
                for index, task in enumerate(tasks):
                    if 'trial_index' not in task: continue  # not a search trial
                    attempt_prefix = prefix + stage + f'/task_{index:04d}/'
                    result_paths = sorted(q for q in paths if q.startswith(attempt_prefix)
                                          and q.endswith('/result.json') and len(q[len(attempt_prefix):].split('/')) == 2)
                    candidates = read(result_paths[-1]).get('candidates', []) if result_paths else []
                    candidate = candidates[0] if candidates else {}
                    config_ = task.get('config', {})
                    params = dict(config_.get('ppo', {}))
                    params['hidden_sizes'] = str(config_.get('network', {}).get('hidden_sizes', []))
                    if 'initial_std' in config_.get('network', {}):  # searched exploration noise
                        params['initial_std'] = config_['network']['initial_std']
                    status_ = latest.get(prefix + stage + f'/task_{index:04d}', {}).get('state', 'pending')
                    reconstructed.setdefault((stage, task.get('search_branch', 0)), []).append(dict(
                        number=task['trial_index'], params=params, value=candidate.get('score'),
                        seed=config_.get('seed'), condition=task.get('condition'),recipe_id=task.get('recipe_id'),
                        parent_recipe_id=task.get('parent_recipe_id'),state='COMPLETE' if candidate else status_.upper()))
            # Stage reports: development, validation and test scores per candidate
            if len(parts) == 2 and parts[-1] in ('collected.json', 'test_report.json', 'comparison.json', 'report.json'):
                report = read(p)
                # Test reports embed original candidates too; only the dedicated test suite is test evidence.
                candidates = (report.get('test_evaluation', {}).get('candidates', [])
                              if parts[-1] == 'test_report.json' else report.get('candidates', []))
                per_actor = config.get('match', {}).get('evaluate_per_actor')
                # Per-actor match campaigns: pool scores live under 'evaluation'; test has none here
                if per_actor and parts == ['match-pool', 'collected.json']:
                    candidates = report.get('evaluation', {}).get('candidates', candidates)
                if per_actor and parts == ['match-test', 'collected.json']:
                    candidates = []
                # Turn each candidate's metrics into score rows
                for candidate in candidates:
                    patricks =config.get('workflow', {}).get('type') == 'patricks-env'
                    held_out_return = (config.get('workflow', {}).get('type') in (
                        'return-back-wall', 'return-goal-aim', 'return-scoring-curriculum', 'return-near-miss', 'return-refire', 'patricks-env')
                                       and parts == ['test', 'collected.json'])
                    # Development metrics, then validation (or held-out test) metrics
                    for split, key in [('development', 'metrics'),
                                       ('test' if held_out_return or parts[-1] == 'test_report.json'
                                        else 'validation', 'validation')]:
                        # Test and per-actor pool reports carry no development split
                        if split == 'development' and (parts[-1] == 'test_report.json'
                                or held_out_return or per_actor and parts[0] == 'match-pool'):
                            continue
                        metrics = {k: v for k, v in candidate.get(key, {}).items() if is_metric(k)}
                        if patricks:  # also flatten per-shot-type metrics
                            metrics.update({f'{group}_{name}': value
                                            for group, values in candidate.get(key, {}).get('by_shot', {}).items()
                                            for name, value in values.items() if is_metric(f'{group}_{name}')})
                        if metrics:  # record a score row, grouped by its verified suite
                            scores.append(dict(stage=parts[0], policy=candidate.get('id', '?'),
                                               split='development' if parts[0]=='baseline-evaluation' else split, metrics=metrics,
                                               phase=candidate.get('role','evaluation'),condition=candidate.get('condition'),seed=candidate.get('seed'),
                                               native_suite_id=candidate.get('evaluation_suite_id'),
                                               suite_id=(report.get('paired_suite_id') if patricks else None)
                                               or verified_candidate_suite(config, report, candidate) or candidate.get('evaluation_suite_id',report.get('suite_id','unverified:'+p))))
                # Experiment reports hold one evaluation per variant
                if parts[-1] == 'report.json':
                    for variant, evaluation in report.get('evaluations', {}).items():
                        for candidate in evaluation.get('candidates', []):
                            scores.append(dict(stage=parts[0], policy=candidate.get('id', '?'),
                                variant=variant, seed=candidate.get('seed'),
                                split='test' if parts[0] == 'experiment-test' else 'validation',
                                metrics={k:v for k,v in candidate.get('validation', {}).items() if is_metric(k)}))
            # Training curves
            if p.endswith('/metrics.csv'):
                if config.get('workflow',{}).get('type')=='fixed-comparison' and parts[0] not in config['workflow']['stages']:  # outside the workflow's stages
                    continue
                directory = str(Path(p).parent)
                run_config = read(directory + '/config.json')
                metadata = read(directory + '/metadata.json')
                training_result = result_by_run.get(directory, {})
                context = read(directory+'/evaluation_context.json')
                paired_suite = paired_patricks_suite(config, context)
                rows = []
                # Keep plotted columns from complete numeric rows
                for row in csv.DictReader(io.StringIO(paths[p])):
                    try:
                        # Reject truncated rows, even when a trailing field we don't plot is malformed.
                        numeric = {k: float(v) for k, v in row.items() if k and v not in ('', None)}
                        values = {k:v for k,v in numeric.items() if is_metric(k) or k in ('environment_steps', 'elapsed_seconds', 'steps_per_second')}
                        if 'environment_steps' in values:  # training rows only
                            rows.append(values)
                    except (TypeError, ValueError):
                        continue
                # Full resolution stays in raw cache; cap plot payload deterministically.
                stride = max(1, len(rows) // 1200)
                sampled = rows[::stride]
                if rows and sampled[-1] != rows[-1]:  # always keep the final point
                    sampled.append(rows[-1])
                runs.append(dict(id=rel.rsplit('/', 1)[0], stage=parts[0],
                    name=Path(directory).name, seed=run_config.get('seed', metadata.get('seed')),
                    architecture=run_config.get('network', {}).get('hidden_sizes', []),
                    initialization=training_result.get('initialization', metadata.get('initialization', run_config.get('initialization'))),
                    revision=metadata.get('revision') or config.get('code_fingerprint'),
                    training_seconds=training_runtime(rows, read(directory + '/summary.json')),
                    rows=sampled, config=run_config,condition=training_result.get('condition'),
                    selected_from=training_result.get('selected_from'),
                    recipe_id=training_result.get('recipe_id'),parent_recipe_id=training_result.get('parent_recipe_id'),
                    pipeline_id=training_result.get('pipeline_id'),seed_role=training_result.get('seed_role'),
                    comparison_views=training_result.get('comparison_views',[]),
                    native_suite_id=training_result.get('evaluation_suite_id'),
                    suite_id=paired_suite or verified_task_suite(config,context,training_result.get('condition')) or training_result.get('evaluation_suite_id') or suite_identity(run_config,context or None,config.get('code_fingerprint')),
                    evaluation_note='Paired defense suite' if paired_suite else 'Recorded common suite' if context else 'Legacy evaluation settings'))
            # Optuna study journals
            if p.endswith('/journal.log'):
                try:
                    studies.extend(load_journal(paths[p], rel))
                except Exception as e:
                    warnings.append('Journal ' + rel + ': ' + str(e))
        status = state.get('mode', 'historical')
        related_jobs = []
        # Queued Slurm jobs submitted against this campaign root
        for job in bundle.get('jobs', []):
            submit = str(job.get('submit_line', ''))
            if job_root(job) == posixpath.normpath(root):
                related_jobs.append(dict(id=job.get('job_id'), state=job.get('job_state'),
                                         name=job.get('name'), stage=submit.split('--stage ')[-1].split()[0] if '--stage ' in submit else None))
        if related_jobs and status == 'historical':  # unregistered but running
            status = 'active'
        if status == 'active' and state.get('dependency') and not related_jobs:  # waiting on an upstream campaign
            status = 'waiting'
        # One reconstructed study per search stage and branch
        for (stage, branch), trials in reconstructed.items():
            label = ' · '.join(str(v) for v in (trials[0].get('condition'),trials[0].get('parent_recipe_id')) if v)
            studies.append(recorded_study(stage + ' · ' + (label or 'branch '+str(branch)), trials))
        # Attach each model's held-out test scores
        for model in models:
            model['test'] = [s for s in scores if s['policy'] == model['policy'] and s['split'] == 'test']
        architectures = {'×'.join(map(str, r['architecture'])) for r in runs if r['architecture']}
        patricks_workflow = config.get('workflow', {}).get('type') == 'patricks-env'
        return_workflow = config.get('workflow', {}).get('type') in (
            'return-back-wall', 'return-goal-aim', 'return-scoring-curriculum', 'return-near-miss', 'return-refire')
        # Also list architectures declared in the config (parents, stage configs, recipes)
        if return_workflow or patricks_workflow:
            architectures.update('×'.join(map(str, p['hidden_sizes'])) for p in config['parents'])
        for kind in ('interception', 'return', 'match'):  # per-stage network configs
            section = config.get(kind, {})
            if isinstance(section, dict) and isinstance(section.get('config'), dict):  # stage has its own network config
                layers = section['config'].get('network', {}).get('hidden_sizes', [])
                if layers: architectures.add('×'.join(map(str, layers)))  # skip empty network lists
        # Incoming-reward experiments declare a network per recipe
        if config.get('workflow', {}).get('experiment') in (
                'xy-incoming-reward', 'xy-incoming-no-approach-reward', 'xy-incoming-parking-penalty'):
            architectures.update('×'.join(map(str, recipe['network']['hidden_sizes']))
                                 for recipe in config['match']['recipes'])
        shared_layers=config.get('shared_config',{}).get('network',{}).get('hidden_sizes',[])
        if shared_layers:architectures.add('×'.join(map(str,shared_layers)))  # network shared by all stages
        # Unregistered fixed comparisons: infer status from stage results
        if config.get('workflow',{}).get('type')=='fixed-comparison' and not related_jobs and not state:
            if any(s['target_met'] is False for s in stages):status='blocked'
            elif any(s['failed'] for s in stages):status='failed'
            elif stages and all(s['collected'] for s in stages) and len(stages)==len(config['workflow']['stages']):status='complete'
            else:status='prepared'
        # Unregistered extensions: status from the extension stage
        if config.get('workflow', {}).get('type') == 'extension' and not related_jobs and not state:
            extension = next((s for s in stages if s['name'] == 'extension'), {})
            status = ('complete' if extension.get('collected') else 'failed' if extension.get('failed')
                      else 'prepared')
        from datetime import datetime
        started = registration.get('registered_at')
        elapsed = max(0, datetime.fromisoformat(bundle['collected_at']).timestamp() - started) if isinstance(started, (int, float)) else None
        order=config.get('workflow',{}).get('stages',STAGES)
        stages.sort(key=lambda s: order.index(s['name']) if s['name'] in order else len(order))
        comparisons = read(prefix+'comparison.json').get('comparison_views')
        # Patrick's env: frozen winner, qualification, and paired held-out differences
        if patricks_workflow:
            validation = read(prefix+'validation/collected.json')
            held_out = read(prefix+'test/collected.json')
            comparisons = dict(
                frozen_winner=validation.get('winner'),
                qualification=[dict(policy=row['id'], passed=row['qualified'],
                                    failures=row['qualification_failures'])
                               for row in validation.get('candidates', [])],
                matched_search_transfer_minus_scratch=read(prefix+'return-search/collected.json').get(
                    'paired_transfer_minus_scratch', []),
                held_out_enforced_minus_learned=held_out.get('paired_enforced_minus_learned', []),
                held_out_transfer_minus_scratch=held_out.get('paired_transfer_minus_scratch', []))
        # Return workflows: recipe rankings plus experiment-specific paired comparisons
        if return_workflow:
            validation = read(prefix+'validation/collected.json')
            held_out = read(prefix+'test/collected.json')
            comparisons = dict(
                validation_recipes=validation.get('recipes', []),
                selected_recipes=validation.get('winners', []),
                held_out_recipes=held_out.get('recipes', []),
                paired_transfer_minus_scratch=validation.get('paired_transfer_minus_scratch', []))
            # Each return experiment reports its own treatment-minus-control results
            if config['workflow']['type'] == 'return-goal-aim':
                comparisons.update(paired_aim_minus_control=held_out.get('paired_aim_minus_control', []),
                                   average_aim_minus_control=held_out.get('average_aim_minus_control'),
                                   original_parents=held_out.get('original_parents', {}),
                                   scoring_improved=held_out.get('scoring_improved'))
            elif config['workflow']['type'] == 'return-scoring-curriculum':
                comparisons.update(
                    paired_curriculum_minus_control=held_out.get('paired_curriculum_minus_control', []),
                    average_curriculum_minus_control=held_out.get('average_curriculum_minus_control'),
                    original_parents=held_out.get('original_parents', {}),
                    scoring_improved=held_out.get('scoring_improved'))
            elif config['workflow']['type'] == 'return-near-miss':
                comparison = read(prefix+'comparison/collected.json')
                comparisons.update(
                    paired_near_miss_minus_control=comparison.get('test', {}).get('paired_near_miss_minus_control', []),
                    average_near_miss_minus_control=comparison.get('test', {}).get('average_near_miss_minus_control'),
                    scoring_improved=comparison.get('scoring_improved'))
            elif config['workflow']['type'] == 'return-refire':
                comparisons.update(validation_by_drill=validation.get('drill_reports', {}),
                                   held_out_by_drill=held_out.get('drill_reports', {}))
            validation_by_id = {item['id']: item['validation'] for item in validation.get('candidates', [])}
            # Held-out finalists with checkpoints become downloadable models
            for candidate in held_out.get('candidates', []):
                if candidate.get('checkpoint'):
                    policy = candidate['id']
                    models.append(dict(policy=policy, stage='test',
                        checkpoint=candidate['checkpoint'], sha256=candidate['checkpoint_sha256'],
                        validation={k: v for k, v in validation_by_id.get(policy, {}).items() if is_metric(k)},
                        test=[score for score in scores if score['policy'] == policy and score['split'] == 'test'],
                        qualification='held-out simulation finalist'))
        config_only = (prefix + 'campaign.json' in files and not
                       (stages or runs or scores or related_jobs or registration))
        campaigns.append(dict(id=cid, name=registration.get('name', Path(root).name),
            status=status, stage=state.get('stage') or next((j['stage'] for j in related_jobs if j['stage']), None),
            reason=state.get('reason') or ('Qualification unmet; thresholds unchanged' if status=='blocked' and any(s['target_met'] is False for s in stages) else None) or ('Waiting for upstream ' + ', '.join(state['dependency'].get('stages', [])) if status == 'waiting' else None),
            elapsed_seconds=elapsed,
            updated=state.get('updated'), stages=stages, runs=runs, studies=studies,
            scores=scores, jobs=related_jobs, scheduler_known=not any('Scheduler unavailable' in w for w in warnings),
            revision='corrected' if 'corrected' in root or 'recovery_20261117' in root else 'original / unspecified',
            family='patricks_env' if patricks_workflow else 'return' if return_workflow else 'fixed comparison' if config.get('workflow',{}).get('type')=='fixed-comparison' else 'scoring' if 'scoring' in root else 'timed' if 'time_' in root else 'hardware' if 'hardware' in root else 'velocity',
            architectures=sorted(architectures),
            config=config, models=models,source_format='campaign',comparison_contract=config.get('comparison_contract'),
            comparison_results=comparisons,
            search_rankings={stage:read(prefix+stage+'/collected.json').get('ranking') for stage in ('interception-evaluation','selection','match-search','match-confirm','match-pool','match-test')
                             if read(prefix+stage+'/collected.json').get('ranking')},
            physical_limits=config.get('stage_configs',{}).get('interception',{}).get('xy',{}).get('environment_kwargs',{}).get('limits')))
        if config_only:  # only campaign.json was copied here
            campaigns[-1].update(status='configuration only', reason='This copy contains campaign configuration only.')
    name_counts = Counter(c['name'] for c in campaigns)
    # Prefix duplicate names with their parent folder, and add totals
    for campaign in campaigns:
        if name_counts[campaign['name']] > 1:
            campaign['name'] = f'{locations[campaign["id"]]} / {campaign["name"]}'
        add_training_totals(campaign)
    # Round-trip eliminates NaN/Infinity from partially written metrics or library output.
    def clean(value):
        """Recursively replace non-finite floats with None."""
        if isinstance(value, float) and not math.isfinite(value): return None  # NaN or infinity
        if isinstance(value, dict): return {k: clean(v) for k, v in value.items()}  # recurse into containers
        if isinstance(value, list): return [clean(v) for v in value]
        return value
    return clean(dict(schema_version=1, collected_at=bundle['collected_at'], campaigns=campaigns, warnings=warnings,
                      curve_sampling=bundle.get('curve_sampling',{})))


def recorded_study(name, trials):
    """Reconstruct visualization only; never persist a study or sample new trials."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.create_study(direction='maximize')
    complete = [t for t in trials if t['value'] is not None]
    # Add scored trials with categorical distributions of the observed values
    for t in complete:
        distributions = {k:optuna.distributions.CategoricalDistribution(list(dict.fromkeys(
            row['params'][k] for row in complete if k in row['params']))) for k in t['params']}
        study.add_trial(optuna.trial.create_trial(params=t['params'], distributions=distributions, value=t['value']))
    figures = {}
    if complete:  # plots need at least one scored trial
        from optuna import visualization as vis
        from plotly.utils import PlotlyJSONEncoder
        figures = {label:json.loads(json.dumps(factory(study), cls=PlotlyJSONEncoder)) for label,factory in [
            ('Optimization history', vis.plot_optimization_history), ('Parameter relationships', vis.plot_parallel_coordinate)]}
    return dict(name=name, source='Recorded task manifest (reconstructed, not an original journal)',
                trials=trials, figures=figures,
                importance_note='Reconstructed from frozen task configs and final scores; categorical axes show observed values. Original sampling distributions are not inferred.')


def load_journal(text, source):
    """Load Optuna studies from journal text and build their trial lists and plots."""
    import optuna
    from optuna.storages.journal import JournalFileBackend
    from plotly.utils import PlotlyJSONEncoder
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    # Ignore only an incomplete final record. Never edit the source journal.
    lines = text.splitlines(keepends=True)
    if lines:  # drop a half-written last line
        try: json.loads(lines[-1])
        except ValueError: lines.pop()
    with tempfile.TemporaryDirectory() as tmp:
        from pathlib import Path as LocalPath
        path = LocalPath(tmp) / 'journal.log'
        path.write_text(''.join(lines))
        storage = optuna.storages.JournalStorage(JournalFileBackend(str(path)))
        output = []
        # One dashboard study per study in the journal
        for summary in optuna.get_all_study_summaries(storage):
            study = optuna.load_study(study_name=summary.study_name, storage=storage)
            trials = [dict(number=t.number, state=t.state.name, value=t.value,
                           params=t.params, seed=t.user_attrs.get('seed')) for t in study.trials]
            figures = {}
            complete = [t for t in study.trials if t.state.name == 'COMPLETE' and t.value is not None]
            # Plot only once some trials have finished
            if complete:
                from optuna import visualization as vis
                # History and parallel-coordinate plots; a failed plot is skipped
                for label, factory in [('Optimization history', vis.plot_optimization_history),
                                       ('Parameter relationships', vis.plot_parallel_coordinate)]:
                    if label.startswith('Parameter') and not any(t.params for t in complete): continue  # nothing to relate
                    try: figures[label] = json.loads(json.dumps(factory(study), cls=PlotlyJSONEncoder))
                    except (ValueError, RuntimeError): pass
                if len(complete) >= 10 and any(t.params for t in complete):  # importance needs enough trials
                    try: figures['Parameter importance'] = json.loads(json.dumps(vis.plot_param_importances(study), cls=PlotlyJSONEncoder))
                    except (ValueError, RuntimeError, ImportError): pass
            output.append(dict(name=summary.study_name, source=source, trials=trials, figures=figures,
                importance_note='Importance omitted for small studies; inspect parameter relationships instead.'))
        return output

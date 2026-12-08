# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Prepare immutable campaign stages, run indexed tasks, collect, and inspect status.

All relative configuration paths are relative to the repository root. Preparation
prints sbatch commands but never submits them. A stage must be collected before
its dependent stage can be prepared.
"""
from __future__ import annotations

import argparse
import copy
from decision_making import portable_lock as fcntl
import os
from pathlib import Path
import shlex
import time
import traceback

from .experiments import (REPO, checksum, code_fingerprint, digest, initialization,
                          ranked_candidates, read, run_experiment, write)

from .match_campaign import STAGES as MATCH_STAGES

STAGES = ('pilot', 'interception-search', 'interception-confirm', 'parents',
          'return-search', 'return-confirm', 'pool', 'test')
from .scoring_campaigns import STAGES as SCORING_STAGES
ALL_STAGES = STAGES + MATCH_STAGES + SCORING_STAGES
DEPENDENCIES = dict(zip(STAGES[1:], STAGES[:-1]))
EXTRA_STAGES = ('extension', 'validation', 'selection', 'baseline-evaluation',
                'teacher-qualification', 'demonstrations', 'supervised-initialization',
                'interception-evaluation', 'match-probe', 'comparison')


def resolve_campaign(path):
    from decision_making.rl.train_ppo import load_config, _resolve_config
    c = read(path)
    if c.get('workflow', {}).get('type') == 'patricks-env':
        from .patricks_campaign import resolve
        return resolve(c)
    if c.get('workflow', {}).get('type') == 'first-contact-speed-sweep':
        from .first_contact_speed_campaign import resolve
        return resolve(c)
    if c.get('workflow', {}).get('type') == 'goal-speed-fine-tune':
        from .goal_speed_campaign import resolve
        return resolve(c)
    if c.get('workflow', {}).get('type') == 'first-contact-placement':
        from .first_contact_campaign import resolve
        return resolve(c)
    if c.get('workflow', {}).get('type') == 'fixed-comparison':
        from .feasible_comparison import resolve
        return resolve(c)
    if c.get('workflow', {}).get('type') == 'return-back-wall':
        from .return_campaign import resolve
        return resolve(c)
    if c.get('workflow', {}).get('type') in ('return-goal-aim', 'return-scoring-curriculum'):
        from .return_aim_campaign import resolve
        return resolve(c)
    if c.get('workflow', {}).get('type') == 'return-near-miss':
        from .return_near_miss_campaign import resolve
        return resolve(c)
    if c.get('workflow', {}).get('type') == 'return-refire':
        from .return_refire_campaign import resolve
        return resolve(c)
    if c.get('workflow', {}).get('type') == 'return-refire-focus':
        from .return_refire_focus import resolve
        return resolve(c)
    if c.get('workflow', {}).get('type') in ('return-opening-goal', 'return-opening-near-miss', 'return-opening-only'):
        from .return_opening_goal import resolve
        return resolve(c)
    scratch_match = c.get('workflow', {}).get('type') == 'match-scratch'
    for key in (() if scratch_match else ('interception', 'return')):
        stage = c[key]
        stage['config'] = load_config(REPO / stage['config']) if isinstance(stage['config'], str) else stage['config']
        if c.get('code_fingerprint'):
            stage['config'] = _resolve_config(stage['config'], checkpoint=True)
        stage['space'] = read(REPO / stage['space']) if isinstance(stage['space'], str) else stage['space']
        expected = 'interception_2d' if key == 'interception' else 'return_2d'
        if stage['config']['environment'] != expected:
            raise ValueError(f'{key} requires {expected}')
        from decision_making.cluster.pool import validate_interface
        validate_interface(stage['config'], stage['config'])
        if not stage['config']['environment_kwargs'].get('shot_mixture'):
            raise ValueError('Campaign evaluation requires a shot_mixture for explicit bank shots')
        for field in ('search_trials', 'search_steps', 'confirm_steps', 'top_k'):
            if type(stage[field]) is not int or stage[field] < 1:
                raise ValueError(f'{key}.{field} must be positive')
        rules = stage['selection']
        if not (0 < rules['min_size'] <= rules['max_size'] and rules['tolerance'] >= 0):
            raise ValueError('Invalid selection counts/tolerance')
    if scratch_match:
        from .match_campaign import resolve_scratch
        resolve_scratch(c)
    elif 'match' in c:
        from .match_campaign import resolve_match
        resolve_match(c)
    if not scratch_match and (c['return']['scratch_trials'] < 1 or c['return']['scratch_top_k'] < 1):
        raise ValueError('Scratch comparison must have at least one trial and finalist')
    suites = [c['evaluation'][k] for k in ('development', 'validation', 'test')]
    from .pool import schedule
    for suite in suites:
        schedule(suite)
    ranges = [(s['seed_start'], s['seed_start']+s['episodes']) for s in suites]
    for i, (a, b) in enumerate(ranges):
        if any(max(a, x) < min(b, y) for x, y in ranges[:i]):
            raise ValueError('Development, validation and test seed ranges overlap')
    seeds = c['confirmation_seeds']
    if (not seeds or len(set(seeds)) != len(seeds) or c['search_seed'] in seeds
            or any(type(s) is not int or not 0 <= s < 2**32 for s in [*seeds, c['search_seed']])):
        raise ValueError('Confirmation seeds must be distinct and fresh relative to search')
    if c['pilot_steps'] < 1 or c['evaluation']['probe_limit'] < 1 or c['evaluation']['bootstrap_samples'] < 1:
        raise ValueError('Pilot/evaluation budgets must be positive')
    for key in ('cpus', 'mem_gb'):
        if c['slurm'][key] < 1:
            raise ValueError('SLURM resource counts must be positive')
    concurrency = c['slurm']['concurrency']
    if type(concurrency) is not int or concurrency < 0:
        raise ValueError('SLURM concurrency must be a nonnegative integer; 0 means no array throttle')
    c['code_fingerprint'] = code_fingerprint()
    return c


def task_config(c, kind, steps, seed, template=None):
    config = copy.deepcopy(template or c[kind]['config'])
    config['seed'] = seed
    if 'curriculum' in config:
        config['curriculum']['reference_steps'] = steps
    config['training'].update(total_steps=steps,
        evaluation_seed_start=c['evaluation']['development']['seed_start'],
        evaluation_episodes=c['evaluation']['development']['episodes'])
    config['early_stopping']['enabled'] = False
    return config


def stage_result(root, stage):
    path = root / stage / 'collected.json'
    if not path.exists():
        raise ValueError(f'Collect prerequisite stage first: {stage}')
    result = read(path)
    for item in result.get('candidates', []):
        if checksum(item['checkpoint']) != item['checkpoint_sha256']:
            raise ValueError('Prerequisite checkpoint changed or is missing')
    for artifact in result.get('artifacts', []):
        for name in ('qualification','checkpoint'):
            if name in artifact and checksum(artifact[name]) != artifact[name+'_sha256']:
                raise ValueError('Prerequisite artifact changed')
        if 'dataset' in artifact:
            directory=Path(artifact['dataset'])
            if (checksum(directory/'dataset.json') != artifact['manifest_sha256']
                    or checksum(directory/'demonstrations.npz') != artifact['dataset_sha256']):
                raise ValueError('Prerequisite dataset changed')
    return result


def build_tasks(c, root, stage):
    if c.get('workflow', {}).get('type') == 'patricks-env':
        from .patricks_campaign import build_tasks as build_patricks_tasks
        return build_patricks_tasks(c, root, stage)
    if c.get('workflow', {}).get('type') == 'first-contact-speed-sweep':
        from .first_contact_speed_campaign import build_tasks as build_speed_tasks
        return build_speed_tasks(c, root, stage)
    if c.get('workflow', {}).get('type') == 'goal-speed-fine-tune':
        from .goal_speed_campaign import build_tasks as build_goal_speed_tasks
        return build_goal_speed_tasks(c, stage)
    if c.get('workflow', {}).get('type') == 'first-contact-placement':
        from .first_contact_campaign import build_tasks as build_first_contact_tasks
        return build_first_contact_tasks(c, root, stage)
    if c.get('workflow', {}).get('type') == 'return-back-wall':
        from .return_campaign import build_tasks as build_return_tasks
        return build_return_tasks(c, root, stage)
    if c.get('workflow', {}).get('type') in ('return-goal-aim', 'return-scoring-curriculum'):
        from .return_aim_campaign import build_tasks as build_aim_tasks
        return build_aim_tasks(c, root, stage)
    if c.get('workflow', {}).get('type') == 'return-near-miss':
        from .return_near_miss_campaign import build_tasks as build_near_miss_tasks
        return build_near_miss_tasks(c, root, stage)
    if c.get('workflow', {}).get('type') == 'return-refire':
        from .return_refire_campaign import build_tasks as build_refire_tasks
        return build_refire_tasks(c, root, stage)
    if c.get('workflow', {}).get('type') == 'return-refire-focus':
        from .return_refire_focus import build_tasks as build_focus_tasks
        return build_focus_tasks(c, root, stage)
    if c.get('workflow', {}).get('type') in ('return-opening-goal', 'return-opening-near-miss', 'return-opening-only'):
        from .return_opening_goal import build_tasks as build_opening_tasks
        return build_opening_tasks(c, root, stage)
    if c.get('workflow', {}).get('type') == 'match-scratch' and stage not in MATCH_STAGES:
        raise ValueError('Scratch match workflows support match stages only')
    if c.get('workflow', {}).get('type') == 'fixed-comparison':
        from .feasible_comparison import tasks
        return tasks(c, root, stage)
    if c.get('workflow', {}).get('type') == 'velocity-recovery' and stage == 'interception-confirm':
        return [dict(kind='train', config=task_config(c, 'interception', 1000000, seed),
                     initialization=initialization()) for seed in c['confirmation_seeds']]
    if c.get('workflow', {}).get('type') == 'scoring-comparison':
        from .scoring_campaigns import tasks
        return tasks(c, root, stage)
    if stage in MATCH_STAGES:
        from .match_campaign import tasks
        return tasks(c, root, stage)
    if c.get('workflow', {}).get('target') == 'match':
        raise ValueError('Imported return pools start at match-pilot')
    workflow = c.get('workflow', {})
    if workflow.get('type') == 'extension':
        if stage == 'validation':
            previous = stage_result(root, 'extension')
            kind = workflow['environment']
            return [dict(kind='evaluate', candidates=previous['candidates'], config=c[kind]['config'],
                         suite=c['evaluation']['validation'], probes=True)]
        if stage == 'selection':
            previous = stage_result(root, 'validation')
            return [dict(kind='select', evaluation=previous['evaluation'],
                         rules=c[workflow['environment']]['selection'])]
        raise ValueError('Extension campaigns support extension, validation, and selection only')
    if workflow.get('type') == 'from-pool' and stage == 'return-search':
        previous = dict(candidates=read(root / 'imported_parents/pool.json')['selected'])
    else:
        if workflow.get('type') == 'from-pool' and stage not in ('return-search', 'return-confirm', 'pool', 'test'):
            raise ValueError('Imported-parent campaigns start at return-search')
        previous = stage_result(root, DEPENDENCIES[stage]) if stage in DEPENDENCIES else None
    scratch = initialization()
    def train(kind, steps, seed, init=scratch, template=None):
        return dict(kind='train', config=task_config(c, kind, steps, seed, template), initialization=init)
    def sweep(kind, trials, init=scratch):
        space = copy.deepcopy(c[kind]['space'])
        if init['mode'] == 'transfer':
            space = {k: v for k, v in space.items() if not k.startswith('network.')}
        return dict(kind='sweep', config=task_config(c, kind, c[kind]['search_steps'], c['search_seed']),
                    space=space, trials=trials, initialization=init)
    if stage == 'pilot':
        return [train(kind, c['pilot_steps'], c['search_seed']) for kind in ('interception', 'return')]
    if stage == 'interception-search':
        return [sweep('interception', c['interception']['search_trials'])]
    if stage in ('interception-confirm', 'return-confirm'):
        kind = 'interception' if stage.startswith('interception') else 'return'
        candidates = previous['candidates']
        if kind == 'return':
            transfer = [x for x in candidates if x['initialization']['mode'] == 'transfer']
            fresh = [x for x in candidates if x['initialization']['mode'] == 'scratch']
            best = ranked_candidates(transfer, c[kind]['top_k']) + ranked_candidates(fresh, c[kind]['scratch_top_k'])
            if not transfer or not fresh:
                raise ValueError('Both transfer and scratch results are required')
        else:
            best = ranked_candidates(candidates, c[kind]['top_k'])
        if not best:
            raise ValueError('No completed configurations available')
        return [dict(train(kind, c[kind]['confirm_steps'], seed, item['initialization'], item['config']),
                     selected_from=item['id']) for item in best for seed in c['confirmation_seeds']]
    if stage == 'return-search':
        parents = previous['candidates']
        if not parents:
            raise ValueError('No qualifying parents; thresholds were not relaxed')
        return [sweep('return', c['return']['search_trials'],
                      initialization(p['checkpoint'], c['reset_exploration'])) for p in parents] + [
                sweep('return', c['return']['scratch_trials'])]
    if stage in ('parents', 'pool', 'test'):
        kind = 'interception' if stage == 'parents' else 'return'
        candidates = previous['candidates']
        if stage == 'test' and not candidates:
            raise ValueError('No selected policies to test')
        return [dict(kind='evaluate', candidates=candidates, config=c[kind]['config'],
                     suite=c['evaluation']['test' if stage == 'test' else 'validation'],
                     probes=stage != 'test')]
    raise ValueError(f'Unknown stage {stage}')


def expand_trials(tasks, seed):
    """Freeze deterministic random-search trials before any workers start."""
    import optuna
    from .sweep import sample_config
    from .experiments import source_config
    result = []
    for branch, task in enumerate(tasks):
        if task['kind'] != 'sweep':
            result.append(task)
            continue
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=seed+branch))
        base = copy.deepcopy(task['config'])
        if task['initialization']['mode'] == 'transfer':
            base['network'] = source_config(task['initialization'])['network']
        for index in range(task['trials']):
            trial = study.ask()
            config = sample_config(trial, base, task['space'])
            result.append(dict(kind='train', config=config, initialization=task['initialization'],
                               trial_index=index, search_branch=branch))
    return result


def submission_command(root, stage, count, c):
    s = c['slurm']
    throttle = f'%{s["concurrency"]}' if s['concurrency'] else ''
    job_name = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in (Path(root).name+'-'+stage))
    command = ['sbatch', '--job-name='+job_name, '--output=slurm-%x-%A_%a.out', '-p', s['partition'], f'--cpus-per-task={s["cpus"]}',
               f'--mem={s["mem_gb"]}G',
               f'--array=0-{count-1}{throttle}']
    if s.get('time'):
        command.append(f'--time={s["time"]}')
    if s.get('account'):
        command += ['--account', s['account']]
    if s.get('gres'):
        command += ['--gres', s['gres']]
    if s.get('nice'):
        command += ['--nice=' + str(s['nice'])]
    command += ['decision_making/cluster/campaign.sbatch', '--root', str(root), '--stage', stage]
    return shlex.join(command)


def prepare(config_path, root, stage):
    root = Path(root).expanduser().resolve()
    if config_path is None and (root / 'campaign.json').exists():
        c = read(root / 'campaign.json')
        if c['code_fingerprint'] != code_fingerprint():
            raise ValueError('Campaign code changed; use a new campaign root')
    else:
        c = resolve_campaign(config_path or REPO / 'decision_making/cluster/campaign.json')
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        frozen = root / 'campaign.json'
        if frozen.exists():
            if read(frozen) != c:
                raise ValueError('Campaign config or code changed; use a new campaign root')
        else:
            write(frozen, c)
        if c.get('workflow', {}).get('type') == 'fixed-comparison':
            from .feasible_comparison import resolve
            checked = resolve(c)
            if checked != c:
                raise ValueError('Frozen comparison contract changed')
        manifest_path = root / stage / 'tasks.json'
        if manifest_path.exists():
            manifest = read(manifest_path)
        else:
            tasks = build_tasks(c, root, stage)
            if c.get('parallel_trials', False):
                tasks = expand_trials(tasks, c['search_seed'])
            manifest = dict(format_version=1, stage=stage, campaign_sha256=digest(c), tasks=tasks)
            write(manifest_path, manifest)
    print(submission_command(root, stage, len(manifest['tasks']), c))
    return manifest


def attempts(root, stage, index):
    return sorted((root / stage / f'task_{index:04d}').glob('attempt_*'))


def task_status(root, stage, index):
    history = attempts(root, stage, index)
    if not history:
        return dict(state='pending')
    path = history[-1] / 'status.json'
    return read(path) if path.exists() else dict(state='interrupted', attempt=str(history[-1]))


def run_task(root, stage, index, *, retry=False):
    root = Path(root).resolve()
    c = read(root / 'campaign.json')
    if (c.get('workflow', {}).get('type') == 'patricks-env' and os.environ.get('SLURM_JOB_ID')
            and os.environ.get('SLURM_CPUS_PER_TASK') != '8'):
        raise ValueError('patricks-env Slurm tasks require --cpus-per-task=8')
    if code_fingerprint() != c['code_fingerprint']:
        raise ValueError('Code changed since campaign preparation')
    manifest = read(root / stage / 'tasks.json')
    if manifest['campaign_sha256'] != digest(c):
        raise ValueError('Campaign manifest mismatch')
    if index < 0 or index >= len(manifest['tasks']):
        raise ValueError('Task index out of range')
    task = manifest['tasks'][index]
    directory = root / stage / f'task_{index:04d}'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Task already executing') from None
        old = task_status(root, stage, index)
        if old['state'] == 'complete':
            raise ValueError('Completed tasks cannot be rerun')
        if old['state'] != 'pending' and not retry:
            raise ValueError('Previous attempt failed/interrupted; use --retry explicitly')
        attempt = directory / f'attempt_{len(attempts(root, stage, index)):04d}'
        attempt.mkdir()
        status = dict(state='running', attempt=str(attempt), started=time.time(),
                      slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                      slurm_array_job_id=os.environ.get('SLURM_ARRAY_JOB_ID'),
                      slurm_array_task_id=os.environ.get('SLURM_ARRAY_TASK_ID'))
        write(attempt / 'status.json', status)
        try:
            if task['kind'] == 'train':
                if task.get('verify_refire'):
                    from .return_refire_campaign import verify_refire
                    verify_refire(task['config'])
                result = run_experiment(task['config'], task['initialization'], attempt / 'training', c['device'],
                                        **({'evaluation_config': task['evaluation_config']} if 'evaluation_config' in task else {}))
                result.update(id=f'{stage}:{index}', selected_from=task.get('selected_from'))
                for key in ('condition', 'seed', 'role', 'recipe_id', 'parent_recipe_id', 'pair_id',
                            'pipeline_id', 'comparison_views', 'seed_role', 'trial_index', 'search_branch'):
                    if key in task:
                        result[key] = task[key]
                environment = task['config']['environment']
                metric = 'success_rate' if environment.startswith('interception') else 'mean_return'
                if environment == 'match_2d':
                    metric = c.get('match', {}).get('ranking_metric', 'success_rate')
                result['score'] = result['metrics'][metric]
                if c.get('workflow', {}).get('type') == 'first-contact-speed-sweep':
                    from .first_contact_speed_campaign import evaluate_candidate
                    result = evaluate_candidate(c, stage, result, attempt / 'evaluation')
                elif c.get('workflow', {}).get('type') == 'goal-speed-fine-tune':
                    from .goal_speed_campaign import evaluate_comparison
                    result['goal_speed_comparison'] = evaluate_comparison(c, task, result, attempt / 'evaluation')
                output = dict(candidates=[result])
                if task.get('verify_focus'):
                    from .return_refire_focus import verify_smoke
                    output['smoke'] = verify_smoke(c, task, result)
                if task.get('verify_opening_goal'):
                    from .return_opening_goal import verify_smoke
                    output['smoke'] = verify_smoke(c, task, result)
            elif task['kind'] == 'first-contact-speed-test':
                from .first_contact_speed_campaign import evaluate_candidate
                output = dict(candidates=[evaluate_candidate(c, stage, task['candidate'], attempt / 'evaluation')])
            elif task['kind'] in ('teacher-qualification', 'demonstrations', 'supervised-initialization'):
                from .feasible_learning import qualify, collect as collect_demonstrations
                config = task['config']
                if task['kind'] == 'teacher-qualification':
                    destination = attempt/'qualification'
                    result = qualify(config, destination, seed_start=task['seed_start'],
                                     episodes=task.get('episodes',300), smoke=task.get('smoke',False))
                    output = dict(target_met=result['passed'], artifacts=dict(
                        qualification=str(destination/'qualification.json'), qualification_sha256=checksum(destination/'qualification.json'), seed=config['seed']))
                else:
                    prerequisite = stage_result(root, task['prerequisite_stage'])
                    matches = [a for a in prerequisite['artifacts'] if a['seed'] == config['seed']]
                    if len(matches)!=1 or not prerequisite.get('target_met',False):
                        raise ValueError('Qualified preparation prerequisite required')
                    source = matches[0]
                    if task['kind'] == 'demonstrations':
                        destination = attempt/'demonstrations'
                        collect_demonstrations(config, source['qualification'], destination,
                                               seed_start=task['seed_start'])
                        output = dict(target_met=True,artifacts=dict(dataset=str(destination),seed=config['seed'],
                            manifest_sha256=checksum(destination/'dataset.json'),dataset_sha256=checksum(destination/'demonstrations.npz')))
                    else:
                        from decision_making.rl.supervised import initialize
                        destination=attempt/'supervised'
                        report=initialize(config,source['dataset'],destination,parent=task.get('parent'),
                                          seed_base=task['seed_start'])
                        output=dict(target_met=report['passed'],artifacts=dict(
                            checkpoint=str(destination/'initialized.pt'),checkpoint_sha256=checksum(destination/'initialized.pt'),seed=config['seed']))
            elif task['kind'] == 'sweep':
                from .sweep import run_sweep
                # Each task/attempt owns its journal. No database is needed for parallel parents.
                output = dict(candidates=run_sweep(task['config'], task['space'], attempt / 'sweep',
                    study_name=f'{stage}-{index}', trials=task['trials'],
                    total_steps=task['config']['training']['total_steps'], device=c['device'],
                    init=task['initialization']))
            elif task['kind'] == 'select':
                from .pool import export_pool
                selected = export_pool(task['evaluation'], task['rules'], attempt / 'export')
                output = dict(pool=selected, pool_path=str(attempt / 'export/pool.json'))
            elif task['kind'] == 'near-miss-comparison':
                from .return_near_miss_campaign import compare
                output = dict(comparison=compare(c, root))
            elif task['kind'] == 'refire-focus-evaluation':
                from .return_refire_focus import evaluate_task
                output = evaluate_task(task, attempt)
            elif task['kind'] == 'patricks-goal-cover':
                from .patricks_campaign import evaluate_goal_cover
                output = evaluate_goal_cover(task, attempt, c['device'])
            else:
                from .pool import evaluate_candidates
                if task.get('evaluation_proxy'):
                    from .feasible_comparison import evaluation_proxies
                    task = evaluation_proxies(task, attempt / 'proxies')
                output = dict(evaluation=evaluate_candidates(task['candidates'], task['config'],
                    task['suite'], attempt / 'evaluation', device=c['device'],
                    probe_limit=c['evaluation']['probe_limit'],
                    bootstrap_samples=c['evaluation']['bootstrap_samples'], probes=task['probes']))
            write(attempt / 'result.json', output)
            status.update(state='complete', elapsed_seconds=time.time()-status['started'])
            write(attempt / 'status.json', status)
            return output
        except BaseException as exc:
            status.update(state='failed', error=str(exc), elapsed_seconds=time.time()-status['started'])
            (attempt / 'traceback.txt').write_text(traceback.format_exc())
            write(attempt / 'status.json', status)
            raise


def collect(root, stage):
    root = Path(root).resolve()
    c = read(root / 'campaign.json')
    directory = root / stage
    with (directory / '.collect.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (directory / 'collected.json').exists():
            return stage_result(root, stage)
        tasks = read(directory / 'tasks.json')['tasks']
        outputs = []
        for i in range(len(tasks)):
            state = task_status(root, stage, i)
            if state['state'] != 'complete':
                raise ValueError(f'Task {i} is {state["state"]}; all tasks must complete before collection')
            outputs.append(read(Path(state['attempt']) / 'result.json'))
        result = dict(format_version=1, stage=stage)
        if c.get('workflow', {}).get('type') == 'first-contact-speed-sweep':
            from .first_contact_speed_campaign import collect as collect_speed
            result = collect_speed(c, root, stage, outputs)
        elif c.get('workflow', {}).get('type') == 'first-contact-placement':
            from .first_contact_campaign import collect as collect_first_contact
            result = collect_first_contact(c, root, stage, outputs)
        elif c.get('workflow', {}).get('type') == 'fixed-comparison':
            from .feasible_comparison import collect as collect_comparison
            result = collect_comparison(c, root, stage, outputs)
        elif c.get('workflow', {}).get('type') == 'patricks-env':
            from .patricks_campaign import collect as collect_patricks
            result = collect_patricks(c, root, stage, outputs)
        elif c.get('workflow', {}).get('type') == 'return-back-wall':
            from .return_campaign import collect as collect_return
            result = collect_return(c, stage, outputs)
        elif c.get('workflow', {}).get('type') in ('return-goal-aim', 'return-scoring-curriculum'):
            from .return_aim_campaign import collect as collect_aim
            result = collect_aim(c, root, stage, outputs)
        elif c.get('workflow', {}).get('type') == 'return-near-miss':
            from .return_near_miss_campaign import collect as collect_near_miss
            result = collect_near_miss(c, root, stage, outputs)
        elif c.get('workflow', {}).get('type') == 'return-refire':
            from .return_refire_campaign import collect as collect_refire
            result = collect_refire(c, root, stage, outputs)
        elif c.get('workflow', {}).get('type') == 'return-refire-focus':
            from .return_refire_focus import collect as collect_focus
            result = collect_focus(c, root, stage, tasks, outputs)
        elif c.get('workflow', {}).get('type') in ('return-opening-goal', 'return-opening-near-miss', 'return-opening-only'):
            from .return_opening_goal import collect as collect_opening
            result = collect_opening(c, root, stage, tasks, outputs)
        elif c.get('workflow', {}).get('type') == 'scoring-comparison':
            from .scoring_campaigns import collect as collect_scoring
            result = collect_scoring(c, root, stage, outputs)
        elif stage in MATCH_STAGES:
            from .match_campaign import collect as collect_match
            result = collect_match(c, root, stage, outputs)
        elif stage == 'validation':
            result.update(evaluation=outputs[0]['evaluation'], candidates=outputs[0]['evaluation']['candidates'])
        elif stage == 'selection':
            selected = outputs[0]['pool']
            result.update(candidates=selected['selected'], target_met=selected['target_met'],
                          pool=outputs[0]['pool_path'])
        elif stage in ('parents', 'pool'):
            from .pool import export_pool
            kind = 'interception' if stage == 'parents' else 'return'
            destination = directory / 'export'
            pool = (read(destination / 'pool.json') if (destination / 'pool.json').exists() else
                    export_pool(outputs[0]['evaluation'], c[kind]['selection'], destination))
            result.update(candidates=pool['selected'], target_met=pool['target_met'], pool=str(destination / 'pool.json'))
        elif stage == 'test':
            # Selection remains immutable; final results live in a separate report.
            frozen = stage_result(root, 'pool')
            result.update(candidates=frozen['candidates'], test_evaluation=outputs[0]['evaluation'],
                          selected_pool_sha256=checksum(Path(frozen['pool'])))
            write(directory / 'test_report.json', result)
        else:
            candidates = [x for output in outputs for x in output['candidates']]
            result = training_collection(stage, candidates)
        write(directory / 'collected.json', result)
        return result


def status(root):
    root = Path(root).resolve()
    result = {}
    for stage in (*ALL_STAGES, *EXTRA_STAGES):
        path = root / stage / 'tasks.json'
        if path.exists():
            result[stage] = dict(collected=(root / stage / 'collected.json').exists(),
                tasks=[task_status(root, stage, i) for i in range(len(read(path)['tasks']))])
            collected = root / stage / 'collected.json'
            if collected.exists() and 'target_met' in read(collected):
                result[stage]['target_met'] = read(collected)['target_met']
        elif (root / stage / 'collected.json').exists():
            result[stage] = dict(collected=True, imported=True, tasks=[])
    return result


def training_collection(stage, candidates):
    return dict(format_version=2, stage=stage, candidates=candidates,
        target_steps=sum(x['target_steps'] for x in candidates),
        newly_trained_steps=sum(x.get('newly_trained_steps', x['target_steps']) for x in candidates),
        starting_steps=sum(x.get('starting_steps', 0) for x in candidates),
        inherited_steps=sum(x['inherited_steps'] for x in candidates),
        elapsed_seconds=sum(x['elapsed_seconds'] for x in candidates),
        cost_note='target_steps are cumulative; newly_trained_steps measure this stage. Inherited transfer steps are counted per child, not unique compute.')


def report(root):
    root = Path(root).resolve()
    print(__import__('json').dumps(status(root), indent=2))
    for stage in (*ALL_STAGES, *EXTRA_STAGES):
        path = root / stage / 'collected.json'
        if not path.exists():
            continue
        data = read(path)
        for candidate in data.get('candidates', []):
            metrics = candidate.get('metrics', {})
            print(f"{stage} {candidate['id']} seed={candidate.get('seed')} "
                  f"steps={candidate.get('final_steps', candidate.get('target_steps'))} "
                  f"new_steps={candidate.get('newly_trained_steps', candidate.get('target_steps'))} "
                  f"development_success={metrics.get('success_rate')} "
                  f"development_return={metrics.get('mean_return')}")
            if 'validation' in candidate:
                v = candidate['validation']
                print(f"  validation_success={v['success_rate']} validation_return={v['mean_return']}")
                for kind, values in v['by_shot'].items():
                    print(f"  {kind}: success={values['success_rate']} return={values['mean_return']}")
        if data.get('pool'):
            for key, reason in read(data['pool'])['excluded'].items():
                print(f'  excluded {key}: {reason}')


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'run-task', 'collect', 'status',
                                           'report', 'extend', 'import-runs', 'from-pool'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=(*ALL_STAGES, *EXTRA_STAGES))
    parser.add_argument('--config', type=Path)
    parser.add_argument('--index', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')))
    parser.add_argument('--retry', action='store_true')
    parser.add_argument('--from-root', type=Path)
    parser.add_argument('--from-stage', choices=(*ALL_STAGES, *EXTRA_STAGES))
    parser.add_argument('--tasks', type=int, nargs='+')
    parser.add_argument('--total-steps', type=int)
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--pool', type=Path)
    parser.add_argument('--cpus', type=int)
    parser.add_argument('--mem-gb', type=int)
    parser.add_argument('--time')
    parser.add_argument('--partition')
    parser.add_argument('--concurrency', type=int)
    args = parser.parse_args()
    def require(*names):
        for name in names:
            if getattr(args, name) is None:
                parser.error('--' + name.replace('_', '-') + ' is required')
    overrides = {k: getattr(args, k) for k in ('cpus', 'mem_gb', 'time', 'partition', 'concurrency')
                 if getattr(args, k) is not None}
    if overrides and args.command not in ('extend', 'import-runs', 'from-pool'):
        parser.error('Resource overrides apply when creating extend/import-runs/from-pool workflows')
    if args.command in ('prepare', 'run-task', 'collect'):
        require('stage')
    if args.command == 'extend':
        from .extensions import extend
        require('from_root', 'from_stage', 'tasks', 'total_steps')
        extend(args.from_root, args.from_stage, args.tasks, args.total_steps, args.root, overrides)
    elif args.command == 'import-runs':
        from .extensions import import_runs
        require('from_root', 'directory')
        import_runs(args.directory, args.from_root, args.root, overrides)
    elif args.command == 'from-pool':
        from .extensions import from_pool
        require('pool')
        from_pool(args.pool, args.config or REPO / 'decision_making/cluster/campaign.json', args.root, overrides)
    elif args.command == 'prepare':
        prepare(args.config, args.root, args.stage)
    elif args.command == 'run-task':
        run_task(args.root, args.stage, args.index, retry=args.retry)
    elif args.command == 'collect':
        result = collect(args.root, args.stage)
        print(json.dumps({k: v for k, v in result.items() if k not in ('candidates', 'test_evaluation', 'evaluation')}, indent=2))
    elif args.command == 'report':
        report(args.root)
    else:
        print(json.dumps(status(args.root), indent=2))


if __name__ == '__main__':
    main()

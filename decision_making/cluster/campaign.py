"""Prepare immutable campaign stages, run indexed tasks, collect, and inspect status.

All relative configuration paths are relative to the repository root. Preparation
prints sbatch commands but never submits them. A stage must be collected before
its dependent stage can be prepared.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import os
from pathlib import Path
import shlex
import time
import traceback

from .experiments import (REPO, checksum, code_fingerprint, digest, initialization,
                          ranked_candidates, read, run_experiment, write)

STAGES = ('pilot', 'interception-search', 'interception-confirm', 'parents',
          'return-search', 'return-confirm', 'pool', 'test')
DEPENDENCIES = dict(zip(STAGES[1:], STAGES[:-1]))


def resolve_campaign(path):
    from decision_making.rl.train_ppo import load_config
    c = read(path)
    for key in ('interception', 'return'):
        stage = c[key]
        stage['config'] = load_config(REPO / stage['config']) if isinstance(stage['config'], str) else stage['config']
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
    if c['return']['scratch_trials'] < 1 or c['return']['scratch_top_k'] < 1:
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
    for key in ('cpus', 'mem_gb', 'concurrency'):
        if c['slurm'][key] < 1:
            raise ValueError('SLURM resource counts must be positive')
    c['code_fingerprint'] = code_fingerprint()
    return c


def task_config(c, kind, steps, seed, template=None):
    config = copy.deepcopy(template or c[kind]['config'])
    config['seed'] = seed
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
    return result


def build_tasks(c, root, stage):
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


def submission_command(root, stage, count, c):
    s = c['slurm']
    command = ['sbatch', '-p', s['partition'], f'--cpus-per-task={s["cpus"]}',
               f'--mem={s["mem_gb"]}G', f'--time={s["time"]}',
               f'--array=0-{count-1}%{s["concurrency"]}']
    if s.get('account'):
        command += ['--account', s['account']]
    if s.get('gres'):
        command += ['--gres', s['gres']]
    command += ['decision_making/cluster/campaign.sbatch', '--root', str(root), '--stage', stage]
    return shlex.join(command)


def prepare(config_path, root, stage):
    root = Path(root).expanduser().resolve()
    c = resolve_campaign(config_path)
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        frozen = root / 'campaign.json'
        if frozen.exists():
            if read(frozen) != c:
                raise ValueError('Campaign config or code changed; use a new campaign root')
        else:
            write(frozen, c)
        manifest_path = root / stage / 'tasks.json'
        if manifest_path.exists():
            manifest = read(manifest_path)
        else:
            tasks = build_tasks(c, root, stage)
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
                result = run_experiment(task['config'], task['initialization'], attempt / 'training', c['device'])
                result.update(id=f'{stage}:{index}', selected_from=task.get('selected_from'))
                result['score'] = result['metrics']['success_rate' if stage.startswith('interception') else 'mean_return']
                output = dict(candidates=[result])
            elif task['kind'] == 'sweep':
                from .sweep import run_sweep
                # Each task/attempt owns its journal. No database is needed for parallel parents.
                output = dict(candidates=run_sweep(task['config'], task['space'], attempt / 'sweep',
                    study_name=f'{stage}-{index}', trials=task['trials'],
                    total_steps=task['config']['training']['total_steps'], device=c['device'],
                    init=task['initialization']))
            else:
                from .pool import evaluate_candidates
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
        if stage in ('parents', 'pool'):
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
            result.update(candidates=candidates,
                target_steps=sum(x['target_steps'] for x in candidates),
                inherited_steps=sum(x['inherited_steps'] for x in candidates),
                elapsed_seconds=sum(x['elapsed_seconds'] for x in candidates),
                cost_note='Inherited steps follow each lineage; reused parents are counted per child. Not a matched-compute comparison.')
        write(directory / 'collected.json', result)
        return result


def status(root):
    root = Path(root).resolve()
    result = {}
    for stage in STAGES:
        path = root / stage / 'tasks.json'
        if path.exists():
            result[stage] = dict(collected=(root / stage / 'collected.json').exists(),
                tasks=[task_status(root, stage, i) for i in range(len(read(path)['tasks']))])
            collected = root / stage / 'collected.json'
            if collected.exists() and 'target_met' in read(collected):
                result[stage]['target_met'] = read(collected)['target_met']
    return result


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'run-task', 'collect', 'status'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=STAGES)
    parser.add_argument('--config', type=Path, default=REPO / 'decision_making/cluster/campaign.json')
    parser.add_argument('--index', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')))
    parser.add_argument('--retry', action='store_true')
    args = parser.parse_args()
    if args.command != 'status' and not args.stage:
        parser.error('--stage is required')
    if args.command == 'prepare':
        prepare(args.config, args.root, args.stage)
    elif args.command == 'run-task':
        run_task(args.root, args.stage, args.index, retry=args.retry)
    elif args.command == 'collect':
        result = collect(args.root, args.stage)
        print(json.dumps({k: v for k, v in result.items() if k not in ('candidates', 'test_evaluation')}, indent=2))
    else:
        print(json.dumps(status(args.root), indent=2))


if __name__ == '__main__':
    main()

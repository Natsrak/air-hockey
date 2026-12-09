# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Immutable extension campaigns and explicit imports of trusted artifacts."""
from __future__ import annotations

import copy
from decision_making import portable_lock as fcntl
from pathlib import Path
import shutil
import tempfile

from .experiments import (read, write, checksum, digest, code_fingerprint,
                          checkpoint_state, resume_configuration, result_from_run)


def resources(c, overrides=None, *, reset=True):
    """Set a derived campaign's Slurm resources (default CPU-only) and apply overrides."""
    # Start from the default compsci CPU allocation
    if reset:
        c['device'] = 'cpu'
        c['slurm'] = dict(partition='compsci', cpus=2, mem_gb=8, time='1-00:00:00',
                          concurrency=1, account=None, gres=None)
    c['slurm'].update(overrides or {})
    # CPU and memory requests must be positive integers
    for key in ('cpus', 'mem_gb'):
        if type(c['slurm'][key]) is not int or c['slurm'][key] < 1:
            raise ValueError(f'{key} must be positive')
    # Array throttle must be a nonnegative integer
    if type(c['slurm']['concurrency']) is not int or c['slurm']['concurrency'] < 0:
        raise ValueError('concurrency must be nonnegative (0 leaves the array uncapped)')
    return c


def publish(root, config, tasks=None, imported=None, parents=None):
    """Publish a fully prepared tree atomically; identical repeated requests are safe."""
    root = Path(root).expanduser().resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    with (root.parent / ('.' + root.name + '.creation.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # An existing root is fine only if it holds the same config
        if root.exists():
            if not (root / 'campaign.json').exists() or read(root / 'campaign.json') != config:
                raise ValueError('Destination exists with different configuration; choose a new root')
            return root
        staging = Path(tempfile.mkdtemp(prefix='.campaign-', dir=root.parent))
        try:
            write(staging / 'campaign.json', config)
            # Extension task manifest
            if tasks is not None:
                write(staging / 'extension/tasks.json', dict(format_version=2, stage='extension',
                      campaign_sha256=digest(config), tasks=tasks))
            # Already-collected imported runs
            if imported is not None:
                write(staging / 'extension/collected.json', imported)
            # Snapshot parent checkpoints into the new root
            if parents is not None:
                snapshots = []
                # Copy each parent and repoint it at the copy
                for i, candidate in enumerate(parents['selected']):
                    candidate = copy.deepcopy(candidate)
                    filename = f'parent_{i:03d}.pt'
                    destination = staging / 'imported_parents' / filename
                    destination.parent.mkdir(exist_ok=True)
                    shutil.copyfile(candidate['checkpoint'], destination)
                    # The copy must match the recorded hash
                    if checksum(destination) != candidate['checkpoint_sha256']:
                        raise ValueError('Parent changed during snapshot')
                    candidate['upstream_checkpoint'] = candidate['checkpoint']
                    candidate['checkpoint'] = str(root / 'imported_parents' / filename)
                    snapshots.append(candidate)
                write(staging / 'imported_parents/pool.json', dict(parents, selected=snapshots))
            staging.rename(root)
        finally:
            # Remove the staging tree if publishing failed
            if staging.exists():
                shutil.rmtree(staging)
    return root


def verified_candidate(candidate):
    """Load a candidate's checkpoint after checking its hash."""
    state = checkpoint_state(candidate['checkpoint'], candidate['checkpoint_sha256'])
    return state


def extend(from_root, from_stage, indices, total_steps, root, overrides=None):
    """Create an extension campaign that resumes chosen runs to a larger step budget."""
    from .campaign import stage_result, task_status, submission_command
    from decision_making.rl.evaluate import evaluation_context
    from decision_making.rl.train_ppo import _resolve_config
    from_root = Path(from_root).resolve()
    old = read(from_root / 'campaign.json')
    collected = stage_result(from_root, from_stage)
    manifest = from_root / from_stage / 'tasks.json'
    source_tasks = read(manifest)['tasks'] if manifest.exists() else []
    # Task indices must be distinct and nonnegative
    if not indices or len(set(indices)) != len(indices) or any(i < 0 for i in indices):
        raise ValueError('Select distinct nonnegative task indices')
    by_id = {x['id']: x for x in collected['candidates']}
    tasks, selected, kinds = [], [], set()
    # Build one resume task per selected source run
    for index in indices:
        key = f'{from_stage}:{index}'
        # The source run must be collected and complete
        if key not in by_id:
            raise ValueError(f'No unambiguous collected training task: {key}')
        if not old.get('workflow', {}).get('imported_runs') and task_status(from_root, from_stage, index)['state'] != 'complete':
            raise ValueError(f'Source task {index} is not complete')
        candidate = by_id[key]
        state = verified_candidate(candidate)
        config = resume_configuration(state, total_steps)
        environment = config['environment']
        # Only the 2D environments can be extended
        if environment not in ('interception_2d', 'return_2d', 'match_2d'):
            raise ValueError('Only 2D interception, return and match extensions are supported')
        kinds.add({'interception_2d': 'interception', 'return_2d': 'return', 'match_2d': 'match'}[environment])
        selected.append(copy.deepcopy(candidate))
        task = dict(kind='train', config=config, selected_from=key,
            initialization=dict(mode='resume', source=str(Path(candidate['checkpoint']).resolve()),
                source_sha256=candidate['checkpoint_sha256'], source_candidate=candidate))
        source_task = source_tasks[index] if index < len(source_tasks) else {}
        evaluation_config = source_task.get('evaluation_config')
        # Imported runs: recover the evaluation config from the run directory
        if evaluation_config is None and not manifest.exists() and state.get('evaluation_context') is not None:
            # Imported runs have no task manifest but can retain the trainer input.
            saved_evaluation = Path(candidate['run_directory']) / 'evaluation_config.json'
            # Use the run's saved evaluation config if present
            if saved_evaluation.is_file():
                evaluation_config = read(saved_evaluation)
        context = evaluation_context(_resolve_config(evaluation_config)) if evaluation_config is not None else None
        # The resume must evaluate exactly as the checkpoint did
        if context != state.get('evaluation_context'):
            raise ValueError(f'{key}: evaluation configuration does not match the checkpoint context')
        # Carry the evaluation config into the resume task
        if evaluation_config is not None:
            task['evaluation_config'] = evaluation_config
        tasks.append(task)
    # An extension covers a single environment
    if len(kinds) != 1:
        raise ValueError('An extension must contain a single environment')
    c = resources(copy.deepcopy(old), overrides)
    c.update(format_version=2, code_fingerprint=code_fingerprint(), workflow=dict(
        type='extension', environment=next(iter(kinds)), from_root=str(from_root),
        from_stage=from_stage, source_code_fingerprint=old['code_fingerprint'],
        sources=selected, total_steps=total_steps))
    root = publish(root, c, tasks=tasks)
    print(submission_command(root, 'extension', len(tasks), c))
    return root


def import_runs(directory, from_root, root, overrides=None):
    """Import extension runs trained outside the campaign as a collected extension stage."""
    from .campaign import stage_result
    directory, from_root = Path(directory).resolve(), Path(from_root).resolve()
    old = read(from_root / 'campaign.json')
    sources = {}
    # Gather every collected source candidate by ID
    for stage in ('interception-confirm', 'return-confirm', 'match-confirm', 'extension'):
        if (from_root / stage / 'collected.json').exists():
            sources.update({x['id']: x for x in stage_result(from_root, stage)['candidates']})
    directories = [p for p in directory.glob('task_*') if p.is_dir()]
    # Need at least one task_N directory, all numbered
    if any(not p.name.removeprefix('task_').isdigit() for p in directories):
        raise ValueError('Expected task_N directories with numeric indices')
    directories.sort(key=lambda p: int(p.name.removeprefix('task_')))
    if not directories:
        raise ValueError('No task_N directories found')
    candidates, kinds, provenance = [], set(), []
    # Verify each imported run against its source and record it
    for task in directories:
        index = int(task.name.removeprefix('task_'))
        source = read(task / 'source.json')
        # The source record must match the collected campaign exactly
        if source['id'] not in sources or source != sources[source['id']]:
            raise ValueError(f'{task}: source record does not match collected source campaign')
        state = verified_candidate(source)
        config = read(task / 'config.json')
        expected = resume_configuration(state, config['training']['total_steps'])
        from decision_making.rl.train_ppo import _resolve_config
        # Only total_steps may differ from the source
        if _resolve_config(config) != expected:
            raise ValueError(f'{task}: extension config changed settings other than total_steps')
        runs = list((task / 'runs').glob('*'))
        # Exactly one finished run per task
        if len(runs) != 1 or not (runs[0] / 'summary.json').exists():
            raise ValueError(f'{task}: expected exactly one completed run; found {len(runs)} run directories')
        init = dict(mode='resume', source=str(Path(source['checkpoint']).resolve()),
                    source_sha256=source['checkpoint_sha256'], source_candidate=source)
        candidate = result_from_run(runs[0], expected, init)
        candidate.update(id=f'extension:{index}', selected_from=source['id'])
        # Only the 2D environments can be imported
        if expected['environment'] not in ('interception_2d', 'return_2d', 'match_2d'):
            raise ValueError('Only 2D interception, return and match imports are supported')
        kind = {'interception_2d': 'interception', 'return_2d': 'return', 'match_2d': 'match'}[expected['environment']]
        kinds.add(kind)
        candidate['score'] = candidate['metrics']['success_rate' if kind in ('interception', 'match') else 'mean_return']
        candidates.append(candidate)
        provenance.append(dict(task=str(task), checkpoint_sha256=candidate['checkpoint_sha256']))
    # All imports must share one environment
    if len(kinds) != 1:
        raise ValueError('Imported runs must share one environment')
    c = resources(copy.deepcopy(old), overrides)
    c.update(format_version=2, code_fingerprint=code_fingerprint(), workflow=dict(
        type='extension', environment=next(iter(kinds)), imported_runs=True,
        directory=str(directory), from_root=str(from_root), imports=provenance,
        source_code_fingerprint=old['code_fingerprint']))
    from .campaign import training_collection
    result = training_collection('extension', candidates)
    root = publish(root, c, imported=result)
    print(f'Imported {len(candidates)} completed runs. Next: prepare --root {root} --stage validation')
    return root


def from_pool(pool_path, config_path, root, overrides=None):
    """Start a campaign whose next stage transfers from an existing parent pool."""
    from .campaign import resolve_campaign, prepare
    from decision_making.rl.train_ppo import make_env, _resolve_config
    from decision_making.rl.transfer import select_adapter
    pool_path = Path(pool_path).resolve()
    pool = read(pool_path)
    # Nothing to transfer from an empty pool
    if not pool.get('selected'):
        raise ValueError('Parent pool is empty')
    c = resources(resolve_campaign(config_path), overrides, reset=False)
    environments = {verified_candidate(p)['config']['environment'] for p in pool['selected']}
    # Parents must all be interception or all return
    if len(environments) != 1 or not environments <= {'interception_2d', 'return_2d'}:
        raise ValueError('from-pool requires a homogeneous interception or return pool')
    target_kind = 'match' if environments == {'return_2d'} else 'return'
    # Return parents need the match stage configured
    if target_kind not in c:
        raise ValueError('Enable match configuration to import a return pool')
    # Check each parent can be adapted to the target environment
    for candidate in pool['selected']:
        state = verified_candidate(candidate)
        saved = _resolve_config(state['config'], checkpoint=True)
        target = copy.deepcopy(c[target_kind]['config'])
        target['network'] = saved['network']
        _, adapter = select_adapter(saved, target)
        a = b = None
        try:
            a, b = make_env(saved), make_env(target)
            adapter(saved, target, a, b)
        finally:
            # Close whichever environments were created
            if a is not None:
                a.close()
            if b is not None:
                b.close()
    c.update(format_version=2, workflow=dict(type='from-pool', target=target_kind, pool_path=str(pool_path),
        pool_sha256=checksum(pool_path), upstream_target_met=pool.get('target_met', False)))
    root = publish(root, c, parents=pool)
    # Warn when the upstream pool came up short
    if not pool.get('target_met', False):
        print('Upstream pool-size target was not met; continuing with verified available parents.')
    prepare(None, root, 'match-pilot' if target_kind == 'match' else 'return-search')
    return root

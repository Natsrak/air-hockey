# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Matched A/B/C/D workflows. Generate in a new checkout; no jobs are submitted."""
from __future__ import annotations
import argparse
import copy
from pathlib import Path

from .experiments import (read, write, checksum, code_fingerprint, initialization,
                          checkpoint_state)

STAGES = ('bridge-train', 'bridge-evaluation', 'experiment-match', 'experiment-validation', 'experiment-test')
SEEDS = (101, 102, 103)


def generate(source_root, output, *, steps=1000000, episodes=None):
    """Write campaigns A-D: A/B bridge a return parent (with/without return bonus), C adds a curriculum, D adds opponent sensing."""
    from decision_making.rl.train_ppo import _resolve_config
    source_root, output = Path(source_root).resolve(), Path(output).resolve()
    # Never overwrite; step and episode counts must be positive
    if output.exists():
        raise FileExistsError(output)
    if episodes is not None and (type(episodes) is not int or episodes < 1):
        raise ValueError('episodes must be positive')
    if type(steps) is not int or steps < 1:
        raise ValueError('steps must be positive')
    source = read(source_root / 'campaign.json')
    # The source campaign must carry a match config to start from
    if 'match' not in source or not isinstance(source['match'], dict):
        raise ValueError('Source must contain a resolved match configuration')
    base_match = _resolve_config(source['match']['config'], checkpoint=True)
    base_match.pop('curriculum', None)
    base_match.pop('observation_schema', None)
    base_match['environment_kwargs'].pop('opponent_sensor', None)
    evaluation = copy.deepcopy(source['evaluation'])
    # Separate the new comparison's tuning/testing from historical suites.
    ranges = [(s['seed_start'], s['seed_start']+s['episodes']) for s in evaluation.values()
              if isinstance(s, dict) and 'seed_start' in s]
    start = max(70000, max(b for a,b in ranges)+10000)
    # Place fresh development, validation and test blocks after all used seeds
    for label, count in (('development',100), ('validation',300), ('test',600)):
        evaluation[label] = dict(seed_start=start, episodes=episodes or count)
        start += max(10000, episodes or count)
    roots = {name: output / name for name in 'ABCD'}
    # One campaign per condition
    for name, root in roots.items():
        match = copy.deepcopy(base_match)
        match['training']['total_steps'] = steps
        # C and D train with the match curriculum
        if name in 'CD':
            from decision_making.rl.curriculum import preset
            match['curriculum'] = preset('match_2d', steps)
        # D also observes the opponent position
        if name == 'D':
            from decision_making.rl.opponent_observations import SCHEMA, sensor_config
            match['observation_schema'] = SCHEMA
            match['environment_kwargs']['opponent_sensor'] = sensor_config()
        dependency_root = source_root if name in 'AB' else roots['B']
        dependency_stages = ['pool','test'] if name in 'AB' else ['bridge-train']
        dep_hash = checksum(dependency_root / 'campaign.json')
        c = dict(format_version=1, device=source.get('device','cpu'), slurm=copy.deepcopy(source['slurm']),
                 code_fingerprint=code_fingerprint(), evaluation=copy.deepcopy(evaluation),
                 match=dict(config=_resolve_config(match)), confirmation_seeds=list(SEEDS),
                 workflow=dict(type='scoring-comparison', condition=name, steps=steps,
                     stages=list(STAGES if name in 'AB' else STAGES[2:]),
                     dependency=dict(root=str(dependency_root), stages=dependency_stages,
                                     campaign_sha256=dep_hash),
                     source_root=str(source_root), source_campaign_sha256=checksum(source_root/'campaign.json')))
        c['slurm']['concurrency'] = 0
        # Scoring experiments are primary work even when their source was a
        # lower-priority architecture comparison.
        c['slurm']['nice'] = 0
        write(root/'campaign.json', c)
    write(output/'experiment.json', dict(format_version=1, source_root=str(source_root),
        campaigns={name:str(root) for name,root in roots.items()}, training_jobs=18, transitions=18*steps,
        evaluation=evaluation, provisional_sensor_model=True))
    return roots


def dependency_candidates(c):
    """Parents from the upstream campaign: the best pooled return policy for A/B, B's bridge runs for C/D."""
    from .campaign import stage_result
    dep = c['workflow']['dependency']
    root = Path(dep['root'])
    # Upstream contract must be unchanged and its stages qualified
    if checksum(root/'campaign.json') != dep['campaign_sha256']:
        raise ValueError('Upstream campaign changed')
    results = [stage_result(root, stage) for stage in dep['stages']]
    if any(r.get('target_met') is False for r in results):
        raise ValueError('Upstream qualification failed')
    # A and B start from the single best return policy in the source pool
    if c['workflow']['condition'] in 'AB':
        candidates = results[0]['candidates']
        if not candidates:  # empty pool
            raise ValueError('Source return pool is empty')
        # Original pool validation, not test_evaluation or development score.
        return [sorted(candidates, key=lambda p:(-p['validation']['mean_return'], p['id']))[0]]
    return results[0]['candidates']


def import_candidates(c, root):
    """Copy upstream parents into this campaign once, then reuse the frozen copies."""
    destination = root/'imported_parents'
    frozen = destination/'pool.json'
    # Reuse an earlier import after re-checking each copy
    if frozen.exists():
        candidates = read(frozen)['selected']
        for p in candidates:  # each imported parent
            if checksum(p['checkpoint']) != p['checkpoint_sha256']:  # local copy changed
                raise ValueError('Imported parent checksum mismatch')
        return candidates
    candidates = dependency_candidates(c)
    destination.mkdir(exist_ok=True)
    result = []
    # Copy each parent, verifying the bytes match the upstream hash
    for index,p in enumerate(candidates):
        data = Path(p['checkpoint']).read_bytes()
        import hashlib
        if hashlib.sha256(data).hexdigest() != p['checkpoint_sha256']:  # upstream file changed
            raise ValueError('Upstream parent checksum mismatch')
        target = destination/f'parent_{index:02d}.pt'
        target.write_bytes(data)
        result.append(dict(p, upstream_checkpoint=p['checkpoint'], checkpoint=str(target)))
    write(frozen, dict(selected=result))
    return result


def training_config(c, template, seed):
    """Template config with the campaign's seed, step budget and development suite, no early stopping."""
    from decision_making.rl.train_ppo import _resolve_config
    config = _resolve_config(template, checkpoint=True)
    config['seed'] = seed
    config['training'].update(total_steps=c['workflow']['steps'],
        evaluation_seed_start=c['evaluation']['development']['seed_start'],
        evaluation_episodes=c['evaluation']['development']['episodes'])
    config['early_stopping']['enabled'] = False
    return config


def tasks(c, root, stage):
    """Return the task list for a stage: bridge training, match training, or evaluation variants."""
    from .campaign import stage_result
    condition = c['workflow']['condition']
    # Stage must belong to this condition, and the source campaign must be unchanged
    if stage not in c['workflow']['stages']:
        raise ValueError('Stage not in experiment workflow')
    if checksum(Path(c['workflow']['source_root'])/'campaign.json') != c['workflow']['source_campaign_sha256']:
        raise ValueError('Source campaign changed')
    # Bridge: keep training the return parent; only A pays the return bonus
    if stage == 'bridge-train':
        parent = import_candidates(c, root)[0]
        state = checkpoint_state(parent['checkpoint'], parent['checkpoint_sha256'])
        template = copy.deepcopy(state['config'])
        if template['environment'] != 'return_2d':  # bridge parent must be a return policy
            raise ValueError('Expected a return parent')
        template.pop('curriculum',None)
        template['environment_kwargs']['return_bonus'] = .25 if condition == 'A' else 0.
        return [dict(kind='train', config=training_config(c, template, seed),
                     initialization=initialization(parent['checkpoint'])) for seed in c['confirmation_seeds']]
    # Match training continues from one bridge parent per paired seed
    if stage == 'experiment-match':
        parents = (stage_result(root,'bridge-train')['candidates'] if condition in 'AB'
                   else import_candidates(c,root))
        if sorted(p['seed'] for p in parents) != c['confirmation_seeds']:  # one parent per seed
            raise ValueError('Expected one intermediate parent per paired seed')
        result=[]
        # Each match run keeps its parent's network shape
        for p in sorted(parents,key=lambda p:p['seed']):
            config = training_config(c, c['match']['config'],p['seed'])
            config['network'] = copy.deepcopy(checkpoint_state(p['checkpoint'],p['checkpoint_sha256'])['config']['network'])
            result.append(dict(kind='train',config=config,initialization=initialization(p['checkpoint'])))
        return result
    previous = 'bridge-train' if stage == 'bridge-evaluation' else 'experiment-match'
    parents = stage_result(root, previous)['candidates']
    suite = c['evaluation']['test' if stage == 'experiment-test' else 'validation']
    result=[]
    variants = ['standard'] if stage == 'bridge-evaluation' else ['clean','noisy','stress']
    # One evaluation per sensing variant
    for variant in variants:
        common = copy.deepcopy(parents[0]['config'])
        common.pop('curriculum',None)
        # Bridge runs share one reward; condition D adjusts its opponent sensor per variant
        if stage == 'bridge-evaluation':
            # Same reward-independent evaluation and common reward across A/B.
            common['environment_kwargs']['return_bonus'] = .25
        elif condition == 'D':
            sensor = common['environment_kwargs']['opponent_sensor']
            # Clean removes sensor noise and dropouts; stress doubles them; noisy keeps defaults
            if variant == 'clean':
                sensor.update(position_noise_std_m=0.,episode_bias_std_m=0.,dropout_start_probability=0.)
            elif variant == 'stress':
                sensor['position_noise_std_m'] *= 2
                sensor['episode_bias_std_m'] *= 2
                sensor['dropout_duration_s'] = [2*x for x in sensor['dropout_duration_s']]
        result.append(dict(kind='evaluate', candidates=parents, config=common, suite=suite,
                           probes=False, variant=variant))
    return result


def collect(c, root, stage, outputs):
    """Freeze every trained actor, or write an evaluation report and refresh the A-D comparison."""
    from .campaign import training_collection
    # Training stages: copy every final checkpoint into an export pool
    if stage in ('bridge-train','experiment-match'):
        candidates = [p for o in outputs for p in o['candidates']]
        # Freeze all final actors, without ranking/filtering by performance.
        frozen=[]
        for p in candidates:
            target = root/stage/'export'/f"seed_{p['seed']}.pt"
            target.parent.mkdir(exist_ok=True)
            data = Path(p['checkpoint']).read_bytes()
            import hashlib
            # Verify the source before copying, and any earlier export
            if hashlib.sha256(data).hexdigest() != p['checkpoint_sha256']:
                raise ValueError('Checkpoint changed before export')
            if target.exists() and checksum(target) != p['checkpoint_sha256']:
                raise ValueError('Frozen export changed')
            target.write_bytes(data)
            frozen.append(dict(p, original_checkpoint=p['checkpoint'],checkpoint=str(target)))
        result = training_collection(stage,frozen)
        write(root/stage/'export/pool.json',dict(selected=frozen))
        return result
    manifest = read(root/stage/'tasks.json')
    evaluations = {t['variant']:o['evaluation'] for t,o in zip(manifest['tasks'],outputs)}
    result = dict(format_version=1,stage=stage,evaluations=evaluations)
    write(root/stage/'report.json',result)
    # Inside an A-D experiment, refresh the cross-condition comparison
    if (root.parent/'experiment.json').exists():
        compare(root.parent)
    return result


def compare(output):
    """Rebuild the comparison under a file lock so concurrent collectors do not collide."""
    from decision_making import portable_lock as fcntl
    with (Path(output)/'.comparison.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _compare(output)


def _compare(output):
    """Summarize all seeds without selecting a winner or merging uncertainty types."""
    experiment = read(Path(output)/'experiment.json')
    rows=[]
    # One row per condition, finished evaluation stage, variant and seed
    for name,root in experiment['campaigns'].items():
        for stage in ('bridge-evaluation','experiment-validation','experiment-test'):  # evaluation stages
            path = Path(root)/stage/'report.json'
            if not path.exists():  # stage not run yet
                continue
            for variant,evaluation in read(path)['evaluations'].items():  # each sensing variant
                for p in evaluation['candidates']:  # each seed's policy
                    rows.append(dict(condition=name,stage=stage,variant=variant,seed=p['seed'],
                        metrics=p['validation'],checkpoint_sha256=p['checkpoint_sha256'],
                        learning_curve=str(Path(p['run_directory'])/'metrics.csv'),
                        parent_sha256=p['initialization']['source_sha256']))
    write(Path(output)/'comparison.json',dict(rows=rows, contrasts=['B-A','C-B','D-C'],
        note='All seeds retained. Bootstrap intervals describe episodes, not training-seed variability. Sensor settings are provisional.'))
    lines=['# Scoring experiment comparison','',
           '| Condition | Stage | Sensing | Seed | Return success / match wins | Scored | Conceded | Goal difference | Scoreless draws |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|']
    # One Markdown table row per result row
    for row in rows:
        m=row['metrics']
        lines.append('| {} | {} | {} | {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {} |'.format(
            row['condition'],row['stage'],row['variant'],row['seed'],m['success_rate'],m['goal_scored_rate'],
            m['goal_conceded_rate'],m['goal_scored_rate']-m['goal_conceded_rate'],m.get('scoreless_draw_rate','—')))
    (Path(output)/'comparison.md').write_text('\n'.join(lines)+'\n')
    return rows


def main():
    """Generate the four campaigns, or rebuild the comparison report."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['generate','compare'])
    parser.add_argument('--source-root',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=1000000)
    parser.add_argument('--episodes',type=int,help='Small smoke evaluations only; production defaults 100/300/600')
    args=parser.parse_args()
    # Dispatch on command
    if args.command=='generate':
        if args.source_root is None: parser.error('--source-root is required')  # generation needs a source
        for name,root in generate(args.source_root,args.output_dir,steps=args.steps,episodes=args.episodes).items():  # report each campaign root
            print(f'{name}: {root}')
    else:
        print(f'Reported {len(compare(args.output_dir))} policy evaluations')

# Run as a script
if __name__=='__main__': main()

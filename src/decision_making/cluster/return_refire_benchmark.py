# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Replay the frozen refire shortlist and rank opening scoring under a rejection limit."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from decision_making import portable_lock as fcntl
from itertools import product
import json
import os
from pathlib import Path

import numpy as np

from .experiments import REPO, checksum, code_fingerprint, digest, read, write
from .policy_diagnostics import reserved_ranges
from .return_refire_campaign import DRILLS, _config_for
from .return_refire_focus import STRATA, evaluate_task, freeze_suites, metrics
from .return_shot_diagnostic import XML_SHA256, initial_state
from decision_making.rl.train_ppo import _resolve_config, make_env


BUNDLES = {
    'return_refire_corrected_physics_held_out_top5_20261124': ('Corrected refire', 5),
    'return_refire_27_finetune_best_20261128': ('Weak-shot fine-tune', 3),
    'return_refire_27_opening_goal_manual_20261129': ('Opening-goal bonus', 1),
    'return_refire_27_near_miss_manual_20261129': ('Near-miss bonus', 1),
    'return_refire_27_opening_only_manual_20261130': ('Opening-only training', 1),
}
MIXES = ('nominal', 'targeted')
REFERENCE_SEED = 20261232
SEED_BLOCK = (95100000, 95180000)
STARTS = dict(nominal=95100000, targeted=95110000)
SMOKE_STARTS = dict(nominal=95140000, targeted=95150000)
REJECTION_MARGIN = .10
FIELDS = ('opening_goals_per_100', 'conversion_pct', 'return_pct', 'conceded_per_100',
          'net_per_100', 'rejection_pct')
CONDITIONS = tuple(product(MIXES, DRILLS))


def check_ranges(ranges):
    """Refuse if the benchmark seed block overlaps any archived seed range."""
    start, stop = SEED_BLOCK
    if any(lo < stop and start < hi for lo, hi in ranges):
        raise ValueError('Benchmark seed block overlaps archived experiments')


def inventory(downloads, cache):
    """List the eleven shortlisted checkpoints with verified NPZ exports, and audit the seed block."""
    bundle = read(cache)
    ranges = [span for name, value in bundle['files'].items()
              if Path(name).name in ('campaign.json', 'tasks.json', 'evaluation_context.json', 'suite.json')
              for span in reserved_ranges(json.loads(value))]
    check_ranges(ranges)
    actors = []
    # Read each downloaded bundle; single-model bundles use a different manifest layout
    for folder, (label, count) in BUNDLES.items():
        root = downloads/folder
        manifest = read(root/'manifest.json')
        rows = manifest['models'] if count > 1 else [
            dict(manifest['model'], local_checkpoint=manifest['local_checkpoint'], export=manifest['export'])]
        if len(rows) != count:  # bundle lost or gained a model
            raise ValueError(f'Unexpected checkpoint count in {folder}')
        # Verify each checkpoint and its hardware export
        for row in rows:
            path = (root/row['local_checkpoint']).resolve()
            sha = row['checkpoint_sha256']
            exported = row['export']
            artifact = Path(exported.get('path') or exported['file']).resolve()
            if checksum(path) != sha or checksum(artifact) != exported['sha256']:  # file changed
                raise ValueError(f'Checkpoint or NPZ checksum mismatch in {folder}')
            with np.load(artifact, allow_pickle=False) as arrays:
                meta = json.loads(arrays['metadata'].item())
            # The NPZ must be exported from this checkpoint for return_2d v4
            if (meta['source_sha256'],meta['interface']) != (sha,'return_2d_v4'):
                raise ValueError(f'NPZ provenance mismatch in {folder}')
            role = row.get('condition')
            suffix = f'{role} ' if role else ''
            actors.append(dict(id=f'{folder}/{row["id"]}', label=f'{label} {suffix}{row["seed"]}',
                seed=row['seed'], checkpoint=str(path), checkpoint_sha256=sha, npz=str(artifact),
                is_reference=(count==3 and role=='control' and row['seed']==REFERENCE_SEED)))
    # Expect eleven distinct checkpoints in total
    if len(actors) != 11 or len({r['checkpoint_sha256'] for r in actors}) != 11:
        raise ValueError('Expected eleven distinct checkpoints')
    reference, = [row['id'] for row in actors if row['is_reference']]
    return dict(actors=actors, reference=reference,
                audit=dict(seed_block=list(SEED_BLOCK), archived_ranges=len(ranges), snapshot=bundle['collected_at']))


def common_config(reference):
    """Reference actor's config with every reward-shaping option removed, for a fair replay."""
    from .experiments import checkpoint_state
    saved = checkpoint_state(reference['checkpoint'], reference['checkpoint_sha256'])['config']
    config = _config_for(_resolve_config(saved, checkpoint=True), 'standard')
    kw = config['environment_kwargs']
    # Drop the experiment-specific bonuses and opening options
    for key in ('opening_goal_bonus', 'opening_near_miss_bonus', 'opening_focus', 'stop_at_first_refire',
                'near_miss_bonus'):
        kw.pop(key, None)
    kw['aim_bonus'] = 0.
    # The reference must use the original 40/30/30 shot mix
    if kw['shot_mixture'] != {'direct': .4, 'left_bank': .3, 'right_bank': .3}:
        raise ValueError('Unexpected reference shot mixture')
    return config


def prepare(root, manifest, smoke):
    """Freeze opening suites and write one task per actor, shot mix and drill."""
    from .experiments import checkpoint_state
    # Require corrected physics and a seed audit for this block
    if checksum(REPO/'decision_making/physics/air_hockey.xml') != XML_SHA256:
        raise ValueError('Expected the corrected physics XML')
    if manifest['audit']['seed_block'] != list(SEED_BLOCK) or not manifest['audit']['archived_ranges']:
        raise ValueError('Expected a seed audit for the benchmark')
    actors = manifest['actors']
    reference, = [row for row in actors if row['id']==manifest['reference']]
    # Exactly eleven distinct actors
    if len(actors)!=11 or len({r['id'] for r in actors})!=11:
        raise ValueError('Unexpected actor manifest')
    # Every actor must be an XY return policy
    for actor in actors:
        model = checkpoint_state(actor['checkpoint'], actor['checkpoint_sha256'])['config']
        if (model['environment'],model['interface_version']) != ('return_2d',4):
            raise ValueError(f'Unexpected model interface for {actor["id"]}')
    common = common_config(reference)
    suites = freeze_suites(common, smoke, starts=SMOKE_STARTS if smoke else STARTS)
    counts = {key:Counter(row['shot_type' if key=='nominal' else 'stratum'] for row in rows)
              for key,rows in suites.items()}
    # Nominal suite keeps the 40/30/30 mix; targeted suite splits strata evenly
    if (counts['nominal'] != dict(direct=4 if smoke else 240,left_bank=3 if smoke else 180,
                                 right_bank=3 if smoke else 180)
            or counts['targeted'] != dict.fromkeys(STRATA,2 if smoke else 200)):
        raise ValueError('Unexpected opening counts')
    # No seed may appear in both suites
    if len({r['seed'] for rows in suites.values() for r in rows})!=sum(map(len,suites.values())):
        raise ValueError('Opening seeds overlap')
    # Smoke: two actors, and check both drills reproduce every frozen opening
    if smoke:
        actors = [reference, next(r for r in actors if r['label'].startswith('Opening-only'))]
        for drill in DRILLS:  # refire and standard
            with closing(make_env(_config_for(common, drill))) as env:
                for row in (r for rows in suites.values() for r in rows):  # every frozen opening
                    _, info = env.reset(seed=row['seed'], options=row['options'])
                    if initial_state(info) != row['options']:  # reset drifted from the frozen state
                        raise ValueError(f'{drill} reset differs from the frozen opening')
    suites_sha = {k:digest(v) for k,v in suites.items()}
    tasks = [dict(actor=actor, config=_config_for(common, drill), drill=drill, suite=mix,
                  suite_sha256=suites_sha[mix], openings=suites[mix])
             for actor,(mix,drill) in product(actors,CONDITIONS)]
    root.mkdir(parents=True,exist_ok=False)
    write(root/'checkpoint-manifest.json', manifest)
    write(root/'opening-suites.json', suites)
    write(root/'benchmark.json', dict(code_fingerprint=code_fingerprint(), xml_sha256=XML_SHA256,
        manifest_sha256=digest(manifest), suites_sha256=suites_sha,
        task_sha256=[digest(t) for t in tasks], smoke=smoke))
    write(root/'tasks.json', tasks)
    print(f'{len(tasks)} tasks, {sum(len(t["openings"]) for t in tasks)} episodes',flush=True)


def run(root, index):
    """Run one Slurm array task under a lock, skipping it if its result already exists."""
    contract = read(root/'benchmark.json')
    task = read(root/'tasks.json')[index]
    # Code, physics and this task must be unchanged since preparation
    if (contract['code_fingerprint']!=code_fingerprint()
            or contract['xml_sha256']!=checksum(REPO/'decision_making/physics/air_hockey.xml')
            or contract['task_sha256'][index]!=digest(task)):
        raise ValueError('Frozen benchmark inputs changed')
    dest = (root/f'task_{index:04d}').resolve()
    dest.mkdir(exist_ok=True)
    with (dest/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = dest/'result.json'
        # A requeued task reuses its finished result
        if not path.exists():
            write(path,evaluate_task(task,dest))


def paired_weights(openings, rng, draws):
    """Resample shared openings within each opening type and weak-shot stratum."""
    buckets = {}
    # Group opening indices by stratum and shot type
    for i,row in enumerate(openings):
        buckets.setdefault((row.get('stratum'),row['shot_type']),[]).append(i)
    weights = np.zeros((draws,len(openings)))
    # Multinomial resample counts within each group
    for indices in buckets.values():
        n = len(indices)
        weights[:,indices] = rng.multinomial(n,np.full(n,1/n),size=draws)
    return weights


def bootstrap_metrics(rows, weights):
    """Benchmark fields for every bootstrap draw, from per-episode counts and resample weights."""
    raw =np.array([[r['opening_goal'], r['opening_return_seconds'] is not None,
                      r['opening_goal'] and r['opening_return_seconds'] is not None,
                      r['goals_conceded'], r['goals_scored']-r['goals_conceded'],
                      r['rejected_commands'], r['command_count']] for r in rows])
    goals, returns, converted, conceded, net, rejected, commands = (weights @ raw).T
    n = len(rows)
    ratio = lambda numerator, denominator: np.divide(100*numerator,denominator,
        out=np.full(numerator.shape,np.nan),where=denominator!=0)
    return dict(zip(FIELDS,(100*goals/n,ratio(converted,returns),100*returns/n,
                            100*conceded/n,100*net/n,ratio(rejected,commands)),strict=True))


def interval(values):
    """95% percentile interval, or None if over 5% of draws are undefined."""
    data = values[np.isfinite(values)]
    return np.percentile(data,[2.5,97.5]).tolist() if data.size >= .95*values.size else None


def rank_results(cells, actors, reference):
    """Rank actors: rejection-qualified first, then opening goals, conversion and rejection."""
    records = []
    # Summarize each actor over the four mix/drill conditions
    for actor in actors:
        actor_id = actor['id']
        metrics_by_condition = {f'{mix}/{drill}':cells[actor_id,mix,drill] for mix,drill in CONDITIONS}
        rows = list(metrics_by_condition.values())
        qualifying = all(cell['rejection_pct'] <= cells[reference,mix,drill]['rejection_pct']+REJECTION_MARGIN+1e-12
                         for cell,(mix,drill) in zip(rows,CONDITIONS,strict=True))
        returns = sum(r['opening_returns'] for r in rows)
        records.append(dict(actor=actor, conditions=metrics_by_condition, qualifies=qualifying,
            opening_goals_per_100=sum(r['opening_goals_per_100'] for r in rows)/len(rows),
            opening_goals=sum(r['opening_goals'] for r in rows),
            pooled_conversion_pct=100*sum(r['converted_returns'] for r in rows)/returns if returns else None,
            mean_rejection_pct=sum(r['rejection_pct'] for r in rows)/len(rows)))
    records.sort(key=lambda r:(not r['qualifies'],-r['opening_goals'],
        -(r['pooled_conversion_pct'] if r['pooled_conversion_pct'] is not None else -1.),
        r['mean_rejection_pct'],r['actor']['id']))
    return records


def collect(root, draws=2000):
    """Verify every task's replay, rank the actors and add paired bootstrap comparisons to the reference."""
    contract = read(root/'benchmark.json')
    manifest = read(root/'checkpoint-manifest.json')
    suites = read(root/'opening-suites.json')
    tasks = read(root/'tasks.json')
    # Manifest, tasks and suites must match the frozen contract
    if (contract['manifest_sha256']!=digest(manifest)
            or contract['task_sha256']!=[digest(t) for t in tasks]
            or contract['suites_sha256']!={k:digest(v) for k,v in suites.items()}):
        raise ValueError('Benchmark manifests changed')
    actors = {t['actor']['id']:t['actor'] for t in tasks}
    cells, rows_by_key = {}, {}
    # Load and validate each task's episodes
    for index,task in enumerate(tasks):
        result = read(root/f'task_{index:04d}/result.json')
        path = Path(result['episodes_path'])
        # Result must belong to this task and its frozen openings
        if (any(result[k]!=task[k] for k in ('actor','suite','drill','suite_sha256'))
                or checksum(path)!=result['episodes_sha256']
                or digest(task['openings'])!=contract['suites_sha256'][task['suite']]):
            raise ValueError(f'Task {index} replay provenance mismatch')
        rows = read(path)
        fields = ('seed','shot_type','stratum')
        # Episodes must follow the frozen opening order
        if [tuple(r.get(k) for k in fields) for r in rows] != [
                tuple(r.get(k) for k in fields) for r in task['openings']]:
            raise ValueError(f'Task {index} opening schedule mismatch')
        # An opening goal must be scored before any relaunch
        if any(r['opening_goal'] and (r['refire_count'] or r['outcome']!='goal_scored') for r in rows):
            raise ValueError(f'Task {index} counted a goal after relaunch')
        key = task['actor']['id'],task['suite'],task['drill']
        # Each actor/mix/drill cell may come from only one task
        if key in cells:
            raise ValueError(f'Duplicate task group {key}')
        cells[key],rows_by_key[key] = metrics(rows),rows
    expected_actors = (2 if contract['smoke'] else 11)
    # Every actor needs every condition
    if len(actors)!=expected_actors or set(cells)!={(a,m,d) for a in actors for m,d in CONDITIONS}:
        raise ValueError('Incomplete actor and condition coverage')
    # Smoke stops after the coverage checks
    if contract['smoke']:
        print(f'Smoke passed for {len(tasks)} groups over {sum(len(rows) for rows in rows_by_key.values())} episodes.')
        write(root/'smoke-result.json',dict(groups=len(cells),passed=True))
        return
    # Production cells need the full 600 openings
    if any(len(rows)!=600 for rows in rows_by_key.values()):
        raise ValueError('Expected 600 rows for each model and condition')
    reference = manifest['reference']
    ranked = rank_results(cells,actors.values(),reference)
    rng = np.random.default_rng(95190000)
    weights = {mix:paired_weights(suites[mix],rng,draws) for mix in MIXES}
    estimates = {key:bootstrap_metrics(rows,weights[key[1]]) for key,rows in rows_by_key.items()}
    # Paired change versus the reference, with bootstrap intervals, per condition
    for r in ranked:
        a = r['actor']['id']
        r['paired_reference'] = {}
        for mix,drill in CONDITIONS:  # same resample weights for both actors
            cell, ref = estimates[a,mix,drill], estimates[reference,mix,drill]
            point, baseline = cells[a,mix,drill],cells[reference,mix,drill]
            r['paired_reference'][f'{mix}/{drill}'] = {f:dict(
                change=point[f]-baseline[f] if point[f] is not None and baseline[f] is not None else None,
                ci95=interval(cell[f]-ref[f])) for f in FIELDS}
    winner = ranked[0]
    eligible = [r for r in ranked if r['qualifies']]
    runner_gap = None
    # Gap between the top two qualifying actors, with a paired interval
    if len(eligible)>1:
        a,b = (row['actor']['id'] for row in eligible[:2])
        gap = np.mean([estimates[a,m,d]['opening_goals_per_100']-estimates[b,m,d]['opening_goals_per_100']
                       for m,d in CONDITIONS],axis=0)
        runner_gap = dict(actor=eligible[1]['actor']['label'],
                          change=winner['opening_goals_per_100']-eligible[1]['opening_goals_per_100'],
                          ci95=interval(gap))
    leaders = {}
    # Top opening scorer on each drill, qualified or not
    for drill in DRILLS:
        def drill_score(row):
            """Opening goals per 100 on this drill, averaged over shot mixes."""
            return sum(cells[row['actor']['id'],m,drill]['opening_goals_per_100'] for m in MIXES)/len(MIXES)
        best = min(ranked,key=lambda r:(-drill_score(r),r['actor']['id']))
        leaders[drill] = dict(actor=best['actor']['label'],opening_goals_per_100=drill_score(best),
                              qualifies=best['qualifies'])
    result = dict(reference=reference, draws=draws, ranked=ranked, leaders=leaders,
                  eligible_runner_up=runner_gap, suites_sha256=contract['suites_sha256'])
    write(root/'ranked-benchmark.json',result)
    (root/'ranked-benchmark.md').write_text(markdown(result))
    print(winner['actor']['label'],winner['opening_goals_per_100'],flush=True)


def markdown(result):
    """Markdown report: ranking table, per-drill leaders, runner-up gap and per-condition results."""
    def name(row):
        """Actor label with its short checkpoint ID."""
        actor = row['actor']
        return f'{actor["label"]} (`{actor["id"].rsplit("/",1)[-1]}`)'

    lines = ['# Shared-opening return policy benchmark', '',
             'Opening, net and conceded goals are per 100 episodes. Rates are percentages. '
             'Ranking weights the four drill and shot-mix combinations equally.',
             '', '| Rank | Actor | Rejection qualified | Opening goals | Pooled conversion | Mean rejection |',
             '|---:|---|---|---:|---:|---:|']
    # Ranking table; unqualified actors get no rank number
    for rank,row in enumerate(result['ranked'],1):
        conversion = row['pooled_conversion_pct']
        lines.append(f'| {rank if row["qualifies"] else "—"} | {name(row)} | '
                     f'{"Yes" if row["qualifies"] else "No"} | {row["opening_goals_per_100"]:.2f} | '
                     f'{conversion if conversion is None else format(conversion,".2f")} | {row["mean_rejection_pct"]:.2f} |')
    # One sentence per drill naming its top scorer
    for drill,leader in result['leaders'].items():
        qualified = 'qualified' if leader['qualifies'] else 'exceeded the rejection limit'
        top = min(result['ranked'], key=lambda row: (
            -sum(row['conditions'][f'{mix}/{drill}']['opening_goals_per_100'] for mix in MIXES),
            row['actor']['id']))
        lines.extend(['',f'The highest {drill} scorer was **{name(top)}** '
                         f'at **{leader["opening_goals_per_100"]:.2f}** opening goals per 100 and {qualified}.'])
    gap = result['eligible_runner_up']
    # Report the winner's lead only when its interval is defined
    if gap and gap['ci95']:
        low,high = gap['ci95']
        lines.extend(['',f'The winner led the next eligible actor, {gap["actor"]}, by {gap["change"]:.2f} '
                         f'opening goals per 100. The paired 95% interval was [{low:+.2f}, {high:+.2f}].'])
        # Flag an ordering the interval cannot separate
        if low<=0<=high:
            lines.append('The interval includes zero, so the observed ordering is uncertain.')
    lines.extend(['', '## Results by drill and shot mix', '',
                  '| Actor | Suite / drill | Opening goals | Conversion | Return rate | Conceded | Net | Rejection |',
                  '|---|---|---:|---:|---:|---:|---:|---:|'])
    # One row per actor and condition
    for row in result['ranked']:
        for label,cell in row['conditions'].items():  # each mix/drill
            fields = ['—' if cell[f] is None else f'{cell[f]:.2f}' for f in FIELDS]
            lines.append('| '+' | '.join([name(row),label,*fields])+' |')
    lines.extend(['','The JSON report contains paired differences and 95% intervals versus the reference in every condition.',''])
    return '\n'.join(lines)


def main():
    """Dispatch inventory, prepare, run (one Slurm array task) or collect."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('inventory','prepare','run','collect'))
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--inventory',type=Path)
    parser.add_argument('--downloads',type=Path,default=REPO/'decision_making/runs/downloaded_models')
    parser.add_argument('--cache',type=Path,default=REPO/'.campaign-dashboard/artifacts.json')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--index',type=int,default=int(os.environ.get('SLURM_ARRAY_TASK_ID','0')))
    args = parser.parse_args()
    # Dispatch on mode
    if args.mode=='inventory':
        write(args.root,inventory(args.downloads,args.cache))
    elif args.mode=='prepare':
        if not args.inventory:  # prepare reads the inventory file
            parser.error('prepare requires --inventory')
        prepare(args.root,read(args.inventory),args.smoke)
    elif args.mode=='run':
        run(args.root,args.index)
    else:
        collect(args.root)


# Run as a script
if __name__ == '__main__':
    main()

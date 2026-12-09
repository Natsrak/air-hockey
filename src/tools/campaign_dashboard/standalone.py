# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Dashboard records for the standalone Slurm runners."""

import hashlib
import json
from pathlib import PurePosixPath


def scripted_rows(report):
    """Yield each evaluated policy row from any of the scripted-opponent report layouts."""
    if isinstance(report.get('held_out'), list):  # flat held-out list
        yield from report['held_out']
        return
    # Frozen reference(s) followed by the candidate runs
    if 'frozen' in report:
        frozen = report['frozen']
        if 'checkpoint' in frozen:  # a single frozen policy, or several keyed by name
            yield frozen
        else:
            yield from frozen.values()
        yield from report.get('all_runs', report.get('candidates', report.get('ranking', ())))
        return
    # Grouped layout: each group has a frozen policy and confirmation runs
    for group in report.values():
        if isinstance(group, dict) and 'frozen' in group and 'confirmation' in group:
            yield group['frozen']
            yield from group['confirmation']


def scripted_metrics(row, scheduled_rallies=None):
    """Normalize a scripted-opponent result row to the dashboard's metric names."""
    details = row.get('metrics', {})
    outcomes = details.get('live_outcomes', row.get('live_outcomes', {}))
    goals = row.get('goals', outcomes.get('scored', 0) if outcomes else None)
    conceded = row.get('conceded', outcomes.get('conceded', 0) if outcomes else None)
    rallies = row.get('live_rallies') or (sum(outcomes.values()) if outcomes else scheduled_rallies)
    difference = row.get('goal_differential')
    if difference is None and goals is not None and conceded is not None:  # derive net goals
        difference = goals - conceded
    metrics = dict(live_rallies=rallies, goals_scored=goals, goals_conceded=conceded,
                   goal_differential=difference,
                   goal_conceded_rate=conceded / rallies if rallies and conceded is not None else None,
                   goal_difference_per_100=100 * difference / rallies if rallies and difference is not None else None,
                   command_rejection_rate=row.get('rejection_rate', details.get('rejection_rate')),
                   median_forward_release_speed=row.get('median_forward_release_speed',
                                                       row.get('forward_release_speed', {}).get('median')),
                   median_outgoing_speed=row.get('median_outgoing', details.get('outgoing_speed', {}).get('median')),
                   bank_concession_rate=row.get('bank', {}).get('concession_rate',
                                                               details.get('fast_bank_concession_rate')))
    # Per-drill trial and concession counts, when recorded
    for name in ('bank', 'fastest', 'late', 'direct'):
        if name in row:
            metrics[f'{name}_drills'] = row[name].get('count')
            metrics[f'{name}_concessions'] = row[name].get('conceded')
    if 'fastest_bank_conceded' in row:  # fastest-bank counts stored as flat fields
        metrics.update(fastest_concessions=row['fastest_bank_conceded'],
                       fastest_drills=row['fastest_bank_trials'])
    return {key: value for key, value in metrics.items() if value is not None}


def campaign5_scores(summary):
    """Yield Campaign 5 held-out score rows for the defense specialist and each cycle."""
    def suite_rows(reports, stage, role):
        """Yield one score row per held-out suite (match, banks, direct)."""
        for name, data in reports.items():
            if name not in ('match', 'banks', 'direct'):  # only the held-out suites
                continue
            count = data.get('rallies', data.get('feeds'))
            metrics = dict(episodes=count, goals_conceded=data['conceded'])
            if count:  # avoid dividing by zero
                metrics['goal_conceded_rate'] = data['conceded'] / count
            if 'net_goals' in data:  # add scoring when the suite recorded it
                metrics.update(goal_differential=data['net_goals'], goals_scored=data['scored'])
            yield dict(policy=role, stage=stage, variant=name, split='test', phase=role,
                       suite_id=f'{stage}:{name}:{data["seed"]}', metrics=metrics)

    # Defense-specialist comparisons
    for label, comparison in summary.get('held_out', {}).items():
        yield from suite_rows(comparison, 'defense specialist', label)
    # Every attempt of every training cycle
    for cycle in summary.get('cycles', ()):
        for attempt, comparison in enumerate(cycle['attempts'], start=1):
            for label, reports in comparison['held_out'].items():
                yield from suite_rows(reports, f'cycle {cycle["cycle"]} · attempt {attempt}', label)


def standalone_campaign(root, bundle, read):
    """Build a dashboard campaign for a standalone runner root, or None if not one."""
    prefix = root.rstrip('/') + '/'
    files = bundle['files']
    manifest = read(prefix + 'manifest.json')
    report = read(prefix + 'report.json')
    ledger = files.get(prefix + 'jobs.tsv')
    ranking = read(prefix + 'ranking.json')
    summary = read(prefix + 'summary.json')
    self_play = {'learner', 'parent_sha256', 'tasks'} <= manifest.keys()
    campaign5 = manifest.get('stage') in ('cycle', 'defense') and 'settings' in manifest
    if not (ledger is not None or self_play or campaign5):  # not a standalone runner
        return None

    directory = PurePosixPath(root)
    name = directory.parent.name if directory.name in ('run', 'results') else directory.name
    cid = hashlib.sha256(root.encode()).hexdigest()[:16]
    spec = manifest.get('spec', read(prefix + 'spec.json'))
    owner = next((part for i, part in enumerate(directory.parts)
                  if i and directory.parts[i - 1] == 'xtmp'), None)
    scores, models = [], []
    trained = set()
    # Campaign 5 has its own summary; others list rows in a ranking or report
    if campaign5:
        family = 'Campaign 5'
        scores = [dict(row, suite_id=f'{cid}:{row["suite_id"]}') for row in campaign5_scores(summary)]
    else:
        family = 'Self-play sweep' if self_play else 'Scripted opponent'
        schedule = manifest.get('evaluation_schedules', {}).get('held_out', ())
        scheduled_rallies = sum(row[3] is None for row in schedule) or None
        rows = ([ranking['baseline'], *ranking.get('candidates', ())] if ranking.get('baseline')
                else [] if self_play else scripted_rows(report))
        # One score row (and maybe a model) per evaluated policy
        for row in rows:
            if row.get('skipped'):  # never evaluated
                continue
            # Self-play rows vs scripted-opponent rows use different fields
            if self_play:
                policy = row['label']
                metrics = {k: row[k] for k in ('goal_difference', 'learner_stall_rate', 'selection_score')
                           if k in row}
                if 'goal_difference' in metrics:  # report per 100 rallies
                    metrics['goal_difference_per_100'] = 100 * metrics.pop('goal_difference')
                if row.get('hard_returns'):  # optional hard-return statistic
                    metrics['hard_return_rate'] = row['hard_returns']['rate']
                role = 'frozen' if row is ranking['baseline'] else 'candidate'
            else:
                role = row.get('label') or 'candidate'
                parent = row.get('parent', row.get('arm') or 'Task 533')
                cap = row.get('cap', row.get('forward_speed_cap'))
                policy = f'{parent}' + (f' · cap +{cap}' if cap is not None else '')
                if row.get('seed') is not None:  # distinguish seeds of the same recipe
                    policy += f' · seed {row["seed"]}'
                metrics = scripted_metrics(row, scheduled_rallies)
            if role != 'frozen' and row.get('checkpoint'):  # count newly trained policies
                trained.add(row['checkpoint'])
            score = dict(stage='held-out', split='test', policy=policy, phase=role,
                         condition=row.get('arm'), metrics=metrics, suite_id=cid)
            scores.append(score)
            if row.get('checkpoint') and row.get('sha256'):  # downloadable model with its gate result
                qualified = row.get('qualifies', row.get('eligible', row.get('passes_defense_gate')))
                models.append(dict(policy=policy, stage='held-out', checkpoint=row['checkpoint'],
                                   sha256=row['sha256'], validation={}, test=[score],
                                   qualification='frozen reference' if role == 'frozen' else
                                   'passed recorded gate' if qualified is True else
                                   'gate unmet' if qualified is False else 'evaluated'))
    complete = bool(report or ranking or summary)
    recorded_jobs = [parts for line in (ledger or '').splitlines() if len(parts := line.split()) == 2]
    stages = [dict(name=stage, tasks=None, complete=None, failed=None, job_id=job,
                   collected=False) for stage, job in recorded_jobs]
    revision = spec.get('code') or 'unrecorded'
    active_ids = {str(job.get('array_job_id') or job.get('job_id')) for job in bundle.get('jobs', [])}
    active = [stage for stage, job in recorded_jobs if job in active_ids]
    recorded = bundle.get('training', {}).get(root, {})
    times = [r['seconds'] for r in recorded.values() if r.get('seconds') is not None]
    return dict(id=cid, name=name, owner=owner, status='complete' if complete else 'active' if active else 'historical',
                stage=active[-1] if active else None, reason=None, elapsed_seconds=None, updated=None,
                stages=stages, runs=[], studies=[], scores=scores, jobs=[], scheduler_known=False,
                revision=revision[:12], family=family, architectures=[], config={},
                models=models, source_format='standalone', compared_policies=len(scores),
                recorded_run_count=max(len(recorded), len(trained)), timed_run_count=len(times),
                training_seconds=sum(times) if times else None,
                screening_tasks=len(manifest.get('tasks', ())) if self_play else None)

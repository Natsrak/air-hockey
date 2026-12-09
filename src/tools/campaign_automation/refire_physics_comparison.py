# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Verify a matched refire campaign and report paired changes across physics."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean
import shlex

from decision_making.cluster.campaign import submission_command, task_status
from decision_making.cluster.experiments import checksum, digest, read, write
from decision_making.cluster.return_aim_campaign import _rank
from decision_making.rl.evaluate import evaluation_context


ARMS = ('control', 'refire')
DRILLS = ('refire', 'standard')
SEEDS = (20261221, 20261222, 20261223)
SUITES = {
    'development': (94000000, 100),
    'validation': (94010000, 300), 'test': (94020000, 600),
    'standard_validation': (94030000, 300), 'standard_test': (94040000, 600),
}
METRICS = {
    'scored_per_100': ('goal_scored_rate', 100),
    'conceded_per_100': ('goal_conceded_rate', 100),
    'net_goals_per_100': ('goal_difference_per_100', 1),
    'timeouts_per_100': ('timeout_rate', 100),
    'rejected_commands_pct': ('command_rejection_rate', 100),
}


def require(condition, message):
    """Raise ValueError(message) unless condition holds."""
    if not condition:  # check failed
        raise ValueError(message)


def frozen_tasks(root, stage):
    """Load a campaign and one stage's task list, checking the manifest matches it."""
    campaign = read(root / 'campaign.json')
    manifest = read(root / stage / 'tasks.json')
    require(manifest['stage'] == stage and manifest['campaign_sha256'] == digest(campaign),
            f'{root}: invalid {stage} manifest')
    return campaign, manifest['tasks']


def training_key(task):
    """Identify a training run by (parent checkpoint hash, arm, seed)."""
    return task['initialization']['source_sha256'], task['condition'], task['config']['seed']


def development_context(task):
    """Return the in-training evaluation context a task would use."""
    config = dict(task['evaluation_config'], training=task['config']['training'])
    return evaluation_context(config)


def verify_manifests(old_root, new_root):
    """Check both campaigns train identical recipes and differ only in physics and code."""
    old, old_tasks = frozen_tasks(old_root, 'return-confirm')
    new, new_tasks = frozen_tasks(new_root, 'return-confirm')
    old_keyed = {training_key(task): task for task in old_tasks}
    new_keyed = {training_key(task): task for task in new_tasks}
    require(len(old_tasks) == len(new_tasks) == len(old_keyed) == len(new_keyed) == 84
            and old_keyed.keys() == new_keyed.keys(), 'Expected 84 distinct matched training tasks')
    parents = {p['initialization']['source_sha256'] for p in old['parents']}
    require(len(parents) == len(old['parents']) == len(new['parents']) == 14
            and set(old_keyed) == {(p, arm, seed) for p in parents for arm in ARMS for seed in SEEDS},
            'Unexpected parent, arm or seed')
    require({k: v for k, v in old.items() if k not in ('parents', 'code_fingerprint')}
            == {k: v for k, v in new.items() if k not in ('parents', 'code_fingerprint')},
            'Campaign settings changed')
    # Every evaluation suite must use its fixed seed range and size
    for suite, (start, size) in SUITES.items():
        require(new['evaluation'][suite] == dict(seed_start=start, episodes=size),
                f'Unexpected {suite} budget')
    checked = set()
    # Each corrected task must match its original apart from the parent's path
    for key, task in new_keyed.items():
        previous = old_keyed[key]
        path, old_path = task['initialization']['source'], previous['initialization']['source']
        if key[0] not in checked:  # hash each parent checkpoint once
            require(checksum(path) == checksum(old_path) == key[0], f'Parent checksum mismatch for {key}')
            checked.add(key[0])
        normalized = dict(task, initialization=dict(task['initialization'], source=old_path))
        require(normalized == previous, f'Mismatched training recipe for {key}')
        require(task['kind'] == 'train' and task['initialization']['mode'] == 'transfer'
                and task['config']['training']['total_steps'] == 1_000_000
                and not task['config']['early_stopping']['enabled'], f'Unexpected training budget for {key}')
        kwargs = task['config']['environment_kwargs']
        refire = key[1] == 'refire'
        require(kwargs['refire'] == refire and kwargs['episode_seconds'] == (12. if refire else 6.),
                f'Unexpected training drill for {key}')
        require(development_context(task) == development_context(previous), f'Development schedule changed for {key}')
    command = submission_command(new_root, 'return-confirm', len(new_tasks), new)
    argv = shlex.split(command)
    require(argv[argv.index('-p') + 1] == 'compsci'
            and '--cpus-per-task=8' in argv and '--array=0-83' in argv,
            'Unexpected production submission resources')
    original_xml = old_root.parents[2] / 'decision_making/physics/air_hockey.xml'
    corrected_xml = new_root.parents[2] / 'decision_making/physics/air_hockey.xml'
    sources = dict(original=dict(xml_sha256=checksum(original_xml), code_fingerprint=old['code_fingerprint'],
                                 campaign_digest=digest(old), campaign_file_sha256=checksum(old_root/'campaign.json')),
                   corrected=dict(xml_sha256=checksum(corrected_xml), code_fingerprint=new['code_fingerprint'],
                                  campaign_digest=digest(new), campaign_file_sha256=checksum(new_root/'campaign.json')))
    require(all(sources['original'][key] != value for key, value in sources['corrected'].items()),
            'Expected different physics and campaign fingerprints')
    return dict(provenance=sources, parent_sha256=sorted(parents), training_runs=len(new_tasks),
                new_transitions=84_000_000, command=command,
                development_schedule=development_context(new_tasks[0])['schedule'])


def metrics(row):
    """Convert raw evaluation rates to the reported per-100 or percent metrics."""
    return {key: row[field] * scale for key, (field, scale) in METRICS.items()}


def extract(row):
    """Return reported metrics overall and per opening shot type."""
    return {'overall': metrics(row), **{shot: metrics(values) for shot, values in row['by_shot'].items()}}


def difference(a, b):
    """Subtract metrics b from a, per shot type."""
    require(a.keys() == b.keys(), 'Opening shot types differ')
    return {shot: {key: a[shot][key] - b[shot][key] for key in METRICS} for shot in a}


def average(rows):
    """Average metrics across actors, weighting each actor equally."""
    return {shot: {key: mean(row[shot][key] for row in rows) for key in METRICS} for shot in rows[0]}


def delta(original, corrected):
    """Bundle original and corrected metrics with their change."""
    return dict(original=original, corrected=corrected, change=difference(corrected, original))


def verify_completed_training(old_root, new_root):
    """Check both campaigns finished the same 84 one-million-step transfer runs."""
    def keyed(root):
        """Map each training run to its inherited step count, checking budgets."""
        candidates = read(root / 'return-confirm/collected.json')['candidates']
        by_key = {(row['initialization']['source_sha256'], row['condition'], row['seed']): row
                  for row in candidates}
        require(len(candidates) == len(by_key) == 84 and all(
            (row['starting_steps'], row['newly_trained_steps'], row['final_steps'])
            == (0, 1_000_000, 1_000_000) for row in candidates
        ), f'{root}: expected 84 fresh million-transition transfers')
        return {key: row['inherited_steps'] for key, row in by_key.items()}

    require(keyed(old_root) == keyed(new_root), 'Training provenance changed across physics')


def verify_evaluation_manifests(old_root, new_root, stage):
    """Check both campaigns evaluate the same actors with the same settings."""
    def keyed(root):
        """Map (drill, parent, arm, seed) to its evaluation task, minus the actor."""
        campaign, tasks = frozen_tasks(root, stage)
        parents = {p['label']: p['initialization']['source_sha256'] for p in campaign['parents']}
        by_key = {}
        # One evaluated actor per task, each key once
        for task in tasks:
            actor, = task['candidates']
            key = actor['drill'], parents[actor['pair_id']], actor['condition'], actor.get('seed')
            require(key not in by_key, f'Duplicate {stage} evaluation task for {key}')
            if actor['condition'] == 'original':  # frozen parent must be evaluated as-is
                require(actor['checkpoint_sha256'] == key[1], f'Frozen checkpoint differs for {key}')
            by_key[key] = {k: v for k, v in task.items() if k != 'candidates'}
        return by_key
    require(keyed(old_root) == keyed(new_root), f'Mismatched {stage} evaluation manifests')


def results(root, stage):
    """Load and cross-check one stage's evaluation results, keyed per drill."""
    campaign, tasks = frozen_tasks(root, stage)
    parent_sha = {p['label']: p['initialization']['source_sha256'] for p in campaign['parents']}
    collected = read(root / stage / 'collected.json')
    by_drill = {drill: {} for drill in DRILLS}
    schedules = {}
    refire_collected = {row['id']: row['validation'] for row in collected['candidates']}
    # Read each completed task's result and verify its identity and seeds
    for index, task in enumerate(tasks):
        status = task_status(root, stage, index)
        require(status['state'] == 'complete', f'Incomplete {stage} task {index} in {root}')
        result_path = Path(status.get('attempt') or sorted((root/stage/f'task_{index:04d}').glob('attempt_*'))[-1])
        evaluation = read(result_path / 'result.json')['evaluation']
        expected, = task['candidates']
        row, = evaluation['candidates']
        drill = expected['drill']
        arm, label = expected['condition'], expected['pair_id']
        seed = expected.get('seed')
        parent = parent_sha[label]
        key = parent, arm, seed
        require(key not in by_drill[drill] and row['id'] == expected['id']
                and row['checkpoint_sha256'] == expected['checkpoint_sha256'],
                f'Evaluation identity mismatch for {stage} {drill} {key}')
        actual_parent = row['checkpoint_sha256'] if arm == 'original' else row['initialization']['source_sha256']
        require(actual_parent == parent, f'Evaluated parent hash mismatch: {key}')
        schedule = evaluation['suite']
        require(schedule == schedules.setdefault(drill, schedule), f'Schedule differs within {stage} {drill}')
        suite = stage if drill == 'refire' else f'standard_{stage}'
        start, size = SUITES[suite]
        require(task['suite'] == dict(seed_start=start, episodes=size)
                and [opening['seed'] for opening in schedule] == list(range(start, start + size)),
                f'Evaluation seeds differ for {stage} {drill} {key}')
        # Result must agree with the stage's collected summary
        if drill == 'refire':
            require(row['validation'] == refire_collected[row['id']],
                    f'Collected refire metrics differ for {key}')
        elif arm == 'original':
            require(row['validation'] == collected['drill_reports'][drill]['original_parents'][label],
                    f'Collected frozen parent metrics differ for {key}')
        by_drill[drill][key] = dict(parent=label, policy_sha256=row['policy_sha256'],
                                    metrics=extract(row['validation']))
    trained = {(p, arm, seed) for p in parent_sha.values() for arm in ARMS for seed in SEEDS}
    expected_keys = trained | ({(p, 'original', None) for p in parent_sha.values()} if stage == 'test' else set())
    require(all(rows.keys() == expected_keys for rows in by_drill.values()),
            f'Incomplete {stage} trained or frozen actor coverage in {root}')
    ranking = read(root/'validation/collected.json')
    require(len(ranking['recipes']) == 28
            and ranking['recipes'] == sorted(ranking['recipes'], key=_rank), 'Invalid refire validation ranking')
    if stage == 'test':  # test must use the frozen validation winners
        require(collected['validation_sha256'] == checksum(root/'validation/collected.json')
                and collected['winners'] == ranking['winners'], 'Test did not use frozen validation ranking')
    return by_drill, schedules, collected


def compare_stage(old_root, new_root, stage):
    """Pair each actor's original and corrected-physics metrics and average by arm."""
    verify_evaluation_manifests(old_root, new_root, stage)
    old, old_schedules, old_collected = results(old_root, stage)
    new, new_schedules, new_collected = results(new_root, stage)
    require(old_schedules == new_schedules, f'Opening schedule changed for {stage}')
    report = {}
    # Report the refire and standard drills separately
    for drill in DRILLS:
        pairs = []
        # Pair the same actor across the two physics versions
        for key, previous in old[drill].items():
            parent, arm, seed = key
            current = new[drill][key]
            require(previous['parent'] == current['parent'], f'Parent label changed for {key}')
            if arm == 'original':  # frozen parents must be byte-identical
                require(previous['policy_sha256'] == current['policy_sha256'], f'Frozen actor changed for {key}')
            pairs.append(dict(parent_sha256=parent, parent=current['parent'], arm=arm, seed=seed,
                              original_policy_sha256=previous['policy_sha256'],
                              corrected_policy_sha256=current['policy_sha256'],
                              **delta(previous['metrics'], current['metrics'])))
        groups = {}
        # Average per arm; frozen originals exist only on the test stage
        for arm in (*ARMS, 'original'):
            rows = [row for row in pairs if row['arm'] == arm]
            if rows:  # skip arms absent from this stage
                groups[arm] = delta(*(average([row[version] for row in rows])
                                      for version in ('original', 'corrected')))
        advantage = delta(*(difference(groups['refire'][version], groups['control'][version])
                            for version in ('original', 'corrected')))
        # Cross-check the refire-minus-control net goals against each collected report
        for version, collected in [('original', old_collected), ('corrected', new_collected)]:
            expected = collected['drill_reports'][drill]['average_refire_minus_control']['metrics']
            require(abs(advantage[version]['overall']['net_goals_per_100']
                        - expected['goal_difference_per_100']) < 1e-10, 'Collected advantage mismatch')
        report[drill] = dict(schedule=old_schedules[drill], pairs=pairs, averages=groups,
                             refire_training_advantage=advantage)
    if stage == 'validation':  # include both recipe rankings
        report['ranking'] = {version: collected['recipes'] for version, collected in
                             [('original', old_collected), ('corrected', new_collected)]}
    return report


def markdown(report):
    """Render the comparison report as Markdown tables."""
    lines =['# Refire experiment across physics versions', '',
             'Scoring, concessions, net goals and timeouts are per 100 episodes. '
             'Command rejection is the percentage of commands rejected. Changes are corrected minus original. '
             'Each actor receives equal weight within its group.', '']
    # One table per stage and drill
    for stage in ('test', 'validation'):
        for drill in DRILLS:
            lines.extend([f'## {stage.title()} on the {drill} drill', '',
                          '| Group | Opening | Physics | Scored | Conceded | Net | Timeouts | Rejection |',
                          '|---|---|---|---:|---:|---:|---:|---:|'])
            section = report[stage][drill]
            groups = dict(section['averages'], refire_minus_control=section['refire_training_advantage'])
            # One row per group, shot type and physics version
            for group, values in groups.items():
                for shot in values['original']:
                    for version, metrics_by_shot in values.items():
                        numbers = ' | '.join(f'{metrics_by_shot[shot][field]:.2f}' for field in METRICS)
                        lines.append(f'| {group} | {shot} | {version} | {numbers} |')
            lines.append('')
    return '\n'.join(lines)


def main():
    """Verify manifests, run a stage's preflight check, or write the final report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('verify', 'validation', 'test', 'report'))
    parser.add_argument('original_root', type=Path)
    parser.add_argument('corrected_root', type=Path)
    args = parser.parse_args()
    old, new = args.original_root.resolve(), args.corrected_root.resolve()
    manifest = verify_manifests(old, new)
    # verify: manifest parity; validation/test: preflight evidence; report: final comparison
    if args.mode == 'verify':
        output = new.parents[2] / 'verification/manifest-parity.json'
        write(output, manifest)
    elif args.mode in ('validation', 'test'):
        verify_completed_training(old, new)
        verify_evaluation_manifests(old, new, args.mode)
        output = new / args.mode / 'paired-manifest-verification.json'
        evidence = dict(original_manifest_sha256=checksum(old / args.mode / 'tasks.json'),
                        corrected_manifest_sha256=checksum(new / args.mode / 'tasks.json'))
        if args.mode == 'test':  # freeze the validation ranking before test runs
            compare_stage(old, new, 'validation')
            evidence['validation_sha256'] = checksum(new / 'validation/collected.json')
        write(output, evidence)
    else:
        verify_completed_training(old, new)
        frozen = read(new / 'test/paired-manifest-verification.json')
        require(frozen['validation_sha256'] == checksum(new / 'validation/collected.json')
                and frozen['corrected_manifest_sha256'] == checksum(new / 'test/tasks.json'),
                'Held-out manifest or validation ranking changed after submission checks')
        report = dict(manifest=manifest, validation=compare_stage(old, new, 'validation'),
                      test=compare_stage(old, new, 'test'))
        output = new / 'paired-physics-comparison.json'
        write(output, report)
        summary = new / 'paired-physics-comparison.md'
        temporary = summary.with_suffix('.tmp')
        temporary.write_text(markdown(report))
        temporary.replace(summary)
    print(output)


if __name__ == '__main__':  # run as a script
    main()

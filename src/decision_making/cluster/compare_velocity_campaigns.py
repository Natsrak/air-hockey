# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Evaluate frozen velocity-v2 campaign pools on a fresh common suite."""
import argparse
import copy
from pathlib import Path
import re

from .experiments import checkpoint_state, checksum, read, write
from .pool import evaluate_candidates, schedule, validate_interface
from decision_making.rl.evaluate import load_agent

POOLS = {'interception': 'parents', 'return': 'pool', 'match': 'match-pool'}


def check_seeds(suite, used):
    """Raise if the comparison suite's seeds overlap a suite already used."""
    lo, hi = suite['seed_start'], suite['seed_start'] + suite['episodes']
    start, end = used['seed_start'], used['seed_start'] + used['episodes']
    # Half-open seed ranges intersect
    if max(lo, start) < min(hi, end):
        raise ValueError('Comparison seeds overlap a recorded evaluation suite')


def training_cost(root, ancestors):
    """Total the training steps and time of a campaign's unique runs and ancestors."""
    # Collected candidates include pilots and unsuccessful selection candidates.
    # Deduplicate by run, never add inherited_steps once for every descendant.
    runs = {}
    # Index every collected candidate by its run directory
    for path in sorted(root.glob('*/collected.json')):
        for candidate in read(path).get('candidates', []):
            if candidate.get('run_directory'):
                runs[str(Path(candidate['run_directory']).resolve())] = candidate
    # Add transfer ancestors' runs, read from their summaries below
    for ancestor in ancestors:
        run = str(Path(ancestor['source_checkpoint']).resolve().parent.parent)
        runs.setdefault(run, {})
    records = []
    # Read each run's steps and time, preferring the collected record
    for directory, candidate in sorted(runs.items()):
        summary_path = Path(directory) / 'summary.json'
        summary = read(summary_path) if summary_path.exists() else {}
        steps = candidate.get('newly_trained_steps', summary.get('session_environment_steps'))
        # Older summaries only record cumulative steps
        if steps is None:
            steps = summary.get('environment_steps', candidate.get('target_steps'))
        records.append(dict(run_directory=directory, newly_trained_steps=steps,
                            elapsed_seconds=candidate.get('elapsed_seconds', summary.get('elapsed_seconds'))))
    return dict(unique_runs=len(records),
                newly_trained_steps=sum(r['newly_trained_steps'] or 0 for r in records),
                elapsed_seconds=sum(r['elapsed_seconds'] or 0 for r in records),
                missing_step_counts=sum(r['newly_trained_steps'] is None for r in records),
                missing_timing_counts=sum(r['elapsed_seconds'] is None for r in records),
                note='Unique collected training runs and recorded ancestors; excludes failed/uncollected attempts, queue time, and separate pool evaluation. Missing values are not estimated.',
                runs=records)


def markdown(report):
    """Render the comparison's metric and training-cost tables as Markdown."""
    lines = ['# Frozen velocity campaign comparison', '',
             'Common held-out evaluation only; no policies are reselected.', '',
             '| Task | Campaign / policy | Hidden layers | Parameters (actor / total) | Metrics (95% intervals where available) |',
             '| --- | --- | --- | --- | --- |']
    metrics_by_kind = {'interception': ('success_rate',),
                       'return': ('mean_return', 'success_rate', 'goal_conceded_rate'),
                       'match': ('win_rate', 'draw_rate', 'loss_rate', 'mean_score_difference')}
    # One table row per evaluated policy
    for kind, evaluation in report['evaluations'].items():
        for candidate in evaluation['candidates']:
            metrics = candidate['validation']
            intervals = metrics['bootstrap_95_percent_intervals']
            values = []
            # Format this task's metrics
            for key in metrics_by_kind[kind]:
                value = f'{key}={metrics[key]:.4f}'
                # Append the bootstrap interval when there is one
                if key in intervals:
                    low, high = intervals[key]
                    value += f' [{low:.4f}, {high:.4f}]'
                values.append(value)
            lines.append(f"| {kind} | {candidate['id']} | {candidate['architecture']} | "
                         f"{candidate['actor_parameters']} / {candidate['total_parameters']} | {'; '.join(values)} |")
    lines += ['', '## Training cost', '',
              '| Campaign | Unique runs | Recorded transitions | Recorded elapsed hours | Missing step / timing counts |',
              '| --- | --- | --- | --- | --- |']
    # One cost row per campaign
    for name, campaign in report['campaigns'].items():
        cost = campaign['training_cost']
        lines.append(f"| {name} | {cost['unique_runs']} | {cost['newly_trained_steps']} | "
                     f"{cost['elapsed_seconds']/3600:.3f} | {cost['missing_step_counts']} / {cost['missing_timing_counts']} |")
    lines += ['', 'Cost counts unique collected training runs and ancestors, including tuning and pilots. '
              'Failed/uncollected attempts, queue time, and separate pool evaluation are excluded. '
              'Missing historical timings are not estimated.', '',
              'Environment differences from the baseline are recorded in comparison.json. '
              'Historical v2 searched architectures; these are campaign-outcome comparisons, not a depth-only ablation.', '']
    return '\n'.join(lines)


def run(campaigns, baseline, output, seed_start=60000, episodes=600):
    """Evaluate every campaign's frozen pools on one fresh suite in the baseline's environments."""
    output = Path(output)
    # Validate the output path and campaign names and roots
    if output.exists():
        raise FileExistsError(output)
    if len(campaigns) < 2 or baseline not in campaigns:
        raise ValueError('Provide at least two named campaigns, including the baseline')
    if any(not re.fullmatch(r'[A-Za-z0-9_-]+', name) for name in campaigns):
        raise ValueError('Campaign names must contain only letters, numbers, underscores, or hyphens')
    roots = {name: Path(root).resolve() for name, root in campaigns.items()}
    # Roots must be distinct and must not contain the output
    if len(set(roots.values())) != len(roots):
        raise ValueError('Campaign roots must be distinct')
    if any(output.resolve().is_relative_to(root) for root in roots.values()):
        raise ValueError('Comparison output must be outside the frozen campaign roots')
    suite = dict(seed_start=seed_start, episodes=episodes)
    schedule(suite)
    configs = {name: read(root / 'campaign.json') for name, root in roots.items()}
    common = {kind: copy.deepcopy(configs[baseline][kind]['config']) for kind in POOLS}
    # Evaluate without curriculum, on the velocity-v2 interface only
    for cfg in common.values():
        cfg.pop('curriculum', None)
        if cfg['interface_version'] != 5:
            raise ValueError('Comparison requires velocity-v2 interface version 5')
    candidates = {kind: [] for kind in POOLS}
    metadata = {}
    # Validate every input before creating any output or beginning evaluation.
    for name, root in roots.items():
        config = configs[name]
        # The comparison seeds must be unseen by the campaign's own suites
        for used in config['evaluation'].values():
            if isinstance(used, dict) and 'seed_start' in used:
                check_seeds(suite, used)
        # Return and match tests must have run on the frozen pools
        for stage, pool_stage in (('test', 'pool'), ('match-test', 'match-pool')):
            test = read(root / stage / 'collected.json')
            pool = read(root / pool_stage / 'collected.json')
            if test.get('stage') != stage or test.get('selected_pool_sha256') != checksum(pool['pool']):
                raise ValueError('Completed tests must match the frozen selected pools')
        pools, ancestors, differences = {}, [], {}
        # Load each task's selected pool and note environment differences from the baseline
        for kind, stage in POOLS.items():
            selected = read(root / stage / 'collected.json')
            pool_path = Path(selected['pool'])
            pool = read(pool_path)
            # Pool file must match the collected selection
            if not pool['selected'] or pool['selected'] != selected['candidates']:
                raise ValueError('Collected selection differs from frozen pool or is empty')
            pools[kind] = dict(path=str(pool_path), sha256=checksum(pool_path))
            original = config[kind]['config']
            differences[kind] = {key: dict(baseline=common[kind].get(key), campaign=original.get(key))
                                 for key in ('environment', 'interface_version', 'environment_kwargs')
                                 if original.get(key) != common[kind].get(key)}
            seen = set()
            # Verify each selected checkpoint and record its size and lineage
            for source in pool['selected']:
                # Candidate IDs must be unique within a pool
                if source['id'] in seen:
                    raise ValueError('Duplicate candidate IDs within a campaign pool')
                seen.add(source['id'])
                state = checkpoint_state(source['checkpoint'], source['checkpoint_sha256'])
                saved = state['config']
                validate_interface(saved, common[kind])
                settings = saved['training']
                check_seeds(suite, dict(seed_start=settings['evaluation_seed_start'], episodes=settings['evaluation_episodes']))
                provenance = state.get('transfer_provenance')
                # Walk the transfer chain, checking each ancestor's seeds too
                while provenance:
                    ancestors.append(provenance)
                    check_seeds(suite, provenance['evaluation'])
                    training = provenance['source_config']['training']
                    check_seeds(suite, dict(seed_start=training['evaluation_seed_start'], episodes=training['evaluation_episodes']))
                    provenance = provenance.get('parent_transfer')
                agent, _ = load_agent(Path(source['checkpoint']))
                candidate = copy.deepcopy(source)
                candidate.update(id=f"{name}:{source['id']}", campaign=name,
                                 architecture=saved['network']['hidden_sizes'],
                                 actor_parameters=sum(p.numel() for p in agent.network.actor.parameters()) + agent.network.log_std.numel(),
                                 total_parameters=sum(p.numel() for p in agent.network.parameters()),
                                 newly_trained_transitions=state['environment_steps'])
                candidates[kind].append(candidate)
        metadata[name] = dict(root=str(root), campaign_sha256=checksum(root / 'campaign.json'),
                              code_fingerprint=config.get('code_fingerprint'),
                              pools=pools, environment_differences=differences,
                              training_cost=training_cost(root, ancestors))
    output.mkdir(parents=True, exist_ok=False)
    report = dict(format_version=1, purpose='Held-out comparison only; never policy selection',
                  baseline=baseline, suite=suite, campaigns=metadata, evaluations={})
    write(output / 'inputs.json', {k: v for k, v in report.items() if k != 'evaluations'})
    # Evaluate all campaigns' policies per task in the common environment
    for kind in POOLS:
        report['evaluations'][kind] = evaluate_candidates(
            candidates[kind], common[kind], suite, output / kind, probes=False)
    write(output / 'comparison.json', report)
    (output / 'comparison.md').write_text(markdown(report))
    return report


def main():
    """Parse NAME=ROOT campaigns and run the comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', action='append', required=True, metavar='NAME=ROOT')
    parser.add_argument('--baseline', required=True, help='Name of the campaign supplying the common environments')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed-start', type=int, default=60000)
    parser.add_argument('--episodes', type=int, default=600)
    args = parser.parse_args()
    campaigns = {}
    # Parse each NAME=ROOT entry
    for entry in args.campaign:
        name, separator, root = entry.partition('=')
        # Reject malformed or duplicate names
        if not separator or not root or name in campaigns:
            parser.error('Use distinct --campaign NAME=ROOT entries')
        campaigns[name] = Path(root)
    run(campaigns, args.baseline, args.output_dir, args.seed_start, args.episodes)
    print(args.output_dir / 'comparison.md')


# Run as a script
if __name__ == '__main__':
    main()

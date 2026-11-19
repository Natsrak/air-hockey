"""Compare independently selected match actors under their native observation schemas."""
import argparse
from pathlib import Path

from decision_making.cluster.experiments import checksum, code_fingerprint, digest, read, write
from decision_making.cluster.match_campaign import rank_recipes
from decision_making.cluster.pool import evaluate_candidates, schedule

METRICS = ('win_rate', 'draw_rate', 'loss_rate', 'mean_score_difference', 'goal_scored_rate',
           'goal_conceded_rate', 'scoreless_draw_rate', 'command_rejection_rate')


def summarize(candidates, key, seeds):
    for p in candidates:
        metrics = p[key]
        if 'command_rejection_rate' not in metrics and key == 'validation':
            records = read(p['episode_records'])
            rejected = sum(sum(r['rejection_reasons'].values()) for r in records)
            metrics['command_rejection_rate'] = rejected / sum(r['length'] for r in records)
    ranking = rank_recipes(candidates, seeds, key)
    return {
        'recipe_means': {r['recipe_id']: {k: r['mean_metrics'].get(k) for k in METRICS} for r in ranking},
        'missing_metric': 'null indicates the frozen run did not record the metric',
        'individual_seeds': [dict(recipe_id=p['recipe_id'], seed=p['seed'],
                                  metrics={k: p[key].get(k) for k in METRICS}) for p in candidates],
    }


def compare(directory, mode):
    provenance = read(directory / 'provenance.json')
    paths = provenance['campaigns'][mode]
    reservation = directory / 'seed_reservations.json'
    if checksum(reservation) != provenance['reservation_sha256'] or code_fingerprint() != provenance['source_fingerprint']:
        raise ValueError('Comparison contract has changed')
    frozen = read(reservation)
    suite = frozen['suites']['fresh_common']
    roots = {'baseline': Path(paths['source']).parent, 'camera': Path(paths['root'])}
    inputs = {}
    for label, root in roots.items():
        path = root / 'campaign.json'
        if checksum(path) != paths['source_sha256' if label == 'baseline' else 'campaign_sha256']:
            raise ValueError(f'{label} campaign changed')
        c = read(path)
        cfg = c['match']['config']
        if schedule(suite, cfg) != frozen['schedule']:
            raise ValueError('Fresh game schedule changed')
        selected = read(root / 'match-pool/collected.json')
        tested = read(root / 'match-test/collected.json')
        pool = Path(selected['pool'])
        if tested['selected_pool_sha256'] != checksum(pool):
            raise ValueError('Tested pool changed')
        actors = read(pool)['selected']
        ranked = rank_recipes(actors, c['confirmation_seeds'], 'validation')
        if len(ranked) != 1 or ranked[0]['recipe_id'] != selected['ranking'][0]['recipe_id']:
            raise ValueError('Expected three independently selected winning seed actors')
        inputs[label] = c, actors, tested, selected
    out = directory / 'comparison' / mode
    out.mkdir(parents=True, exist_ok=False)
    report = {}
    for label, root in roots.items():
        c, actors, tested, selected = inputs[label]
        cfg = c['match']['config']
        seeds = c['confirmation_seeds']
        fresh = evaluate_candidates(actors, cfg, suite, out / label, probes=False,
                                    bootstrap_samples=c['evaluation']['bootstrap_samples'])
        history = {}
        for stage, group in [('match-search', c['match']['search_seeds']), ('match-confirm', seeds)]:
            history[stage] = summarize(read(root / stage / 'collected.json')['candidates'], 'metrics', group)
        history['match-pool'] = summarize(selected['evaluation']['candidates'], 'validation', seeds)
        history['match-test'] = summarize(tested['test_evaluation']['candidates'], 'validation', seeds)
        report[label] = dict(campaign=root.name, observation_schema=cfg.get('observation_schema', 'goal_v1'),
                             fresh_suite_id=fresh['candidates'][0]['evaluation_suite_id'],
                             fresh_schedule_sha256=digest(fresh['suite']),
                             historical_matched_comparison=history,
                             fresh_post_selection=summarize(fresh['candidates'], 'validation', seeds))
    if report['camera']['fresh_suite_id'] == report['baseline']['fresh_suite_id']:
        raise ValueError('Distinct observation schemas require distinct suite identities')
    write(out / 'comparison.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('interface', choices=('xy', 'xy_velocity', 'xy_velocity_time'))
    args = parser.parse_args()
    compare(args.directory, args.interface)

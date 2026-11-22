"""Repeat a frozen incoming-shot campaign with the distance bonus disabled."""
from itertools import product
from pathlib import Path
from statistics import mean

from .experiments import checksum, read, write

ORIGINAL = 'incoming_v1'
ABLATION = 'incoming_no_approach_v1'
REPORT_NAME = 'reward_ablation.json'
METRICS = ('mean_score_difference', 'win_rate', 'loss_rate', 'draw_rate',
           'goal_scored_rate', 'goal_conceded_rate')


def generate(baseline_manifest, output):
    from .match_campaign import resolve_scratch

    baseline_manifest = Path(baseline_manifest).resolve()
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    campaign = read(baseline_manifest)
    settings = campaign['match']['config']['environment_kwargs']
    if (campaign['workflow'].get('experiment') != 'xy-incoming-reward'
            or settings.get('reward_profile') != ORIGINAL):
        raise ValueError('Expected the frozen original XY incoming-shot campaign')
    baseline_fingerprint = campaign.pop('code_fingerprint')
    stage_hashes = {
        stage: checksum(baseline_manifest.parent / stage / 'collected.json')
        for stage in ('match-search', 'match-test')
    }
    campaign['workflow']['experiment'] = 'xy-incoming-no-approach-reward'
    settings['reward_profile'] = ABLATION
    campaign['reward_ablation'] = dict(
        baseline_manifest=str(baseline_manifest), manifest_sha256=checksum(baseline_manifest),
        code_fingerprint=baseline_fingerprint, stage_sha256=stage_hashes)
    resolve_scratch(campaign)
    write(output, campaign)
    return output


def comparison_metrics(metrics, *, original):
    bonus = metrics['mean_approach_reward_total']
    if not original and bonus != 0.:
        raise ValueError('The ablation logged a nonzero approach reward')
    return dict({key: metrics[key] for key in METRICS},
                native_mean_return=metrics['mean_return'], mean_approach_reward_total=bonus,
                mean_return_without_approach=metrics['mean_return'] - bonus)


def indexed(candidates, fields, expected):
    rows = {tuple(candidate[field] for field in fields): candidate for candidate in candidates}
    if len(rows) != len(candidates) or rows.keys() != set(expected):
        raise ValueError('Incomplete or duplicate paired candidate coverage')
    return rows


def search_report(campaign, original, ablation):
    match = campaign['match']
    keys = list(product((r['id'] for r in match['recipes']), match['search_seeds']))
    originals = indexed(original['candidates'], ('recipe_id', 'seed'), keys)
    ablations = indexed(ablation['candidates'], ('recipe_id', 'seed'), keys)
    recipes = []
    for recipe in match['recipes']:
        pairs = []
        for seed in match['search_seeds']:
            key = (recipe['id'], seed)
            left = comparison_metrics(originals[key]['metrics'], original=True)
            right = comparison_metrics(ablations[key]['metrics'], original=False)
            pairs.append(dict(seed=seed, original=left, ablation=right,
                              delta={metric: right[metric] - left[metric] for metric in left}))
        recipes.append(dict(recipe_id=recipe['id'], architecture=recipe['network']['hidden_sizes'],
                            pairs=pairs, mean_delta={
                                metric: mean(pair['delta'][metric] for pair in pairs)
                                for metric in pairs[0]['delta']}))
    return dict(recipes=recipes)


def heldout_arm(evaluation, seeds, *, original):
    candidates = indexed(evaluation['candidates'], ('seed',), ((seed,) for seed in seeds))
    recipes = {candidate['recipe_id'] for candidate in candidates.values()}
    if len(recipes) != 1:
        raise ValueError('Expected one selected recipe per campaign')
    rows = [candidates[(seed,)]['validation'] for seed in seeds]
    outcomes = [comparison_metrics(row, original=original) for row in rows]
    shot_types = ('direct', 'left_bank', 'right_bank')
    shot_summary = {}
    for kind in shot_types:
        prefix = f'incoming_{kind}_'
        count = sum(row.get(prefix + 'shots', 0) for row in rows)
        if count:
            shot_summary[kind] = dict(shots=count, **{
                rate: sum(row[prefix + 'shots'] * row[prefix + rate]
                          for row in rows if row.get(prefix + 'shots', 0)) / count
                for rate in ('contact_rate', 'scored_rate', 'conceded_rate')})
    return dict(recipe_id=recipes.pop(), episodes_per_actor=len(evaluation['suite']),
                actors=[dict(seed=seed, metrics=metrics) for seed, metrics in zip(seeds, outcomes)],
                mean_metrics={metric: mean(outcome[metric] for outcome in outcomes)
                              for metric in outcomes[0]},
                by_shot=shot_summary)


def write_comparison(campaign, directory, stage, result):
    baseline = campaign['reward_ablation']
    manifest = Path(baseline['baseline_manifest'])
    report = manifest.parent / stage / 'collected.json'
    if checksum(manifest) != baseline['manifest_sha256'] or checksum(report) != baseline['stage_sha256'][stage]:
        raise ValueError('Frozen original campaign evidence changed')
    original = read(report)
    if stage == 'match-search':
        comparison = search_report(campaign, original, result)
    else:
        left, right = (arm['test_evaluation'] for arm in (original, result))
        if left['suite'] != right['suite']:
            raise ValueError('Held-out schedules differ between the two campaigns')
        seeds = campaign['confirmation_seeds']
        comparison = dict(original=heldout_arm(left, seeds, original=True),
                          ablation=heldout_arm(right, seeds, original=False))
    write(directory / REPORT_NAME, dict(stage=stage, baseline=baseline, **comparison))

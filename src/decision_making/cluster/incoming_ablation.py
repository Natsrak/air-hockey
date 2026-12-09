# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Repeat a frozen incoming-shot campaign with one reward term changed."""
from itertools import product
from pathlib import Path
from statistics import mean

from .experiments import checksum, read, write

ORIGINAL = 'incoming_v1'
ABLATION = 'incoming_no_approach_v1'
REPORT_NAME = 'reward_ablation.json'
METRICS = ('mean_score_difference', 'win_rate', 'loss_rate', 'draw_rate',
           'goal_scored_rate', 'goal_conceded_rate')


def generate(baseline_manifest, output, *, parking=False):
    """Copy a frozen incoming-shot campaign with its reward profile swapped for the ablation."""
    from .match_campaign import resolve_scratch
    from decision_making.rl.match_2d_env import PARKING_REWARD_PROFILE

    baseline_manifest = Path(baseline_manifest).resolve()
    output = Path(output)
    # Never overwrite an existing campaign file
    if output.exists():
        raise FileExistsError(output)
    campaign = read(baseline_manifest)
    settings = campaign['match']['config']['environment_kwargs']
    baseline_experiment = 'xy-incoming-no-approach-reward' if parking else 'xy-incoming-reward'
    baseline_profile = ABLATION if parking else ORIGINAL
    # The baseline must be the expected frozen campaign and reward profile
    if (campaign['workflow'].get('experiment') != baseline_experiment
            or settings.get('reward_profile') != baseline_profile):
        raise ValueError(f'Expected the frozen {baseline_experiment} campaign')
    baseline_fingerprint = campaign.pop('code_fingerprint')
    stage_hashes = {
        stage: checksum(baseline_manifest.parent / stage / 'collected.json')
        for stage in ('match-search', 'match-test')
    }
    campaign['workflow']['experiment'] = ('xy-incoming-parking-penalty' if parking
                                          else 'xy-incoming-no-approach-reward')
    settings['reward_profile'] = PARKING_REWARD_PROFILE if parking else ABLATION
    campaign['reward_ablation'] = dict(
        baseline_manifest=str(baseline_manifest), manifest_sha256=checksum(baseline_manifest),
        code_fingerprint=baseline_fingerprint, stage_sha256=stage_hashes)
    # Name the changed reward term for the parking variant
    if parking:
        campaign['reward_ablation']['reward_component'] = 'parking_penalty'
    resolve_scratch(campaign)
    write(output, campaign)
    return output


def comparison_metrics(metrics, *, original, parking=False):
    """Match metrics plus the return with the changed reward term removed."""
    # Parking comparison: strip the parking penalty
    if parking:
        penalty = metrics.get('mean_parking_penalty_total', 0.) if original else metrics['mean_parking_penalty_total']
        # Only the ablation may carry a (nonpositive) parking penalty; no approach reward
        if (original and penalty != 0.) or penalty > 0. or metrics['mean_approach_reward_total'] != 0.:
            raise ValueError('Unexpected reward components in parking comparison')
        return dict({key: metrics[key] for key in METRICS},
                    native_mean_return=metrics['mean_return'], mean_parking_penalty_total=penalty,
                    mean_return_without_parking=metrics['mean_return'] - penalty)
    bonus = metrics['mean_approach_reward_total']
    # The ablation must not earn any approach reward
    if not original and bonus != 0.:
        raise ValueError('The ablation logged a nonzero approach reward')
    return dict({key: metrics[key] for key in METRICS},
                native_mean_return=metrics['mean_return'], mean_approach_reward_total=bonus,
                mean_return_without_approach=metrics['mean_return'] - bonus)


def indexed(candidates, fields, expected):
    """Index candidates by key fields, requiring exactly the expected keys."""
    rows = {tuple(candidate[field] for field in fields): candidate for candidate in candidates}
    # No duplicates and no missing pairs
    if len(rows) != len(candidates) or rows.keys() != set(expected):
        raise ValueError('Incomplete or duplicate paired candidate coverage')
    return rows


def search_report(campaign, original, ablation, *, parking=False):
    """Per-recipe, per-seed metric deltas between the original and ablation searches."""
    match = campaign['match']
    keys = list(product((r['id'] for r in match['recipes']), match['search_seeds']))
    originals = indexed(original['candidates'], ('recipe_id', 'seed'), keys)
    ablations = indexed(ablation['candidates'], ('recipe_id', 'seed'), keys)
    recipes = []
    # Pair each recipe's runs seed by seed
    for recipe in match['recipes']:
        pairs = []
        for seed in match['search_seeds']:
            key = (recipe['id'], seed)
            left = comparison_metrics(originals[key]['metrics'], original=True, parking=parking)
            right = comparison_metrics(ablations[key]['metrics'], original=False, parking=parking)
            pairs.append(dict(seed=seed, original=left, ablation=right,
                              delta={metric: right[metric] - left[metric] for metric in left}))
        recipes.append(dict(recipe_id=recipe['id'], architecture=recipe['network']['hidden_sizes'],
                            pairs=pairs, mean_delta={
                                metric: mean(pair['delta'][metric] for pair in pairs)
                                for metric in pairs[0]['delta']}))
    return dict(recipes=recipes)


def heldout_arm(evaluation, seeds, *, original, parking=False):
    """Summarize one arm's held-out test: per-seed metrics, means and shot-type rates."""
    candidates = indexed(evaluation['candidates'], ('seed',), ((seed,) for seed in seeds))
    recipes = {candidate['recipe_id'] for candidate in candidates.values()}
    # All seeds must come from the single selected recipe
    if len(recipes) != 1:
        raise ValueError('Expected one selected recipe per campaign')
    rows = [candidates[(seed,)]['validation'] for seed in seeds]
    outcomes = [comparison_metrics(row, original=original, parking=parking) for row in rows]
    shot_types = ('direct', 'left_bank', 'right_bank')
    shot_summary = {}
    # Shot-weighted contact/score/concede rates per incoming shot type
    for kind in shot_types:
        prefix = f'incoming_{kind}_'
        count = sum(row.get(prefix + 'shots', 0) for row in rows)
        # Skip shot types never served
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
    """Write the ablation-vs-original report for the search or test stage."""
    baseline = campaign['reward_ablation']
    manifest = Path(baseline['baseline_manifest'])
    report = manifest.parent / stage / 'collected.json'
    # The original campaign's files must be unchanged since generation
    if checksum(manifest) != baseline['manifest_sha256'] or checksum(report) != baseline['stage_sha256'][stage]:
        raise ValueError('Frozen original campaign evidence changed')
    original = read(report)
    parking = baseline.get('reward_component') == 'parking_penalty'
    # Search compares every run; test compares the held-out arms
    if stage == 'match-search':
        comparison = search_report(campaign, original, result, parking=parking)
    else:
        left, right = (arm['test_evaluation'] for arm in (original, result))
        # Both arms must use the same held-out schedule
        if left['suite'] != right['suite']:
            raise ValueError('Held-out schedules differ between the two campaigns')
        seeds = campaign['confirmation_seeds']
        comparison = dict(original=heldout_arm(left, seeds, original=True, parking=parking),
                          ablation=heldout_arm(right, seeds, original=False, parking=parking))
    write(directory / REPORT_NAME, dict(stage=stage, baseline=baseline, **comparison))

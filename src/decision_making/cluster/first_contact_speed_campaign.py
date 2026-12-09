# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Paired PPO sweep for slow-feed first-contact return speed."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

import numpy as np

from .experiments import REPO, MODELS, checksum, code_fingerprint, initialization, read, source_config, write


WORKFLOW = 'first-contact-speed-sweep'
PARENT = MODELS / 'campaign_1/xy_first_contact_placement_seed103.pt'
PARENT_SHA256 = 'cdd182e70eafdfc293247035d081af79e464c985e421282a17283812e4fb1b2e'
CONDITIONS = ('placement', 'placement_plus_speed')
MIXTURE = dict(very_slow=.35, slow=.25, ordinary=.23, fast=.17)
SPEED_CURVE = [[0., 0.], [.5, .05], [1., .10], [1.5, .25], [2., .40]]
CONTACT_MIN = .95
STRONG_VY = 1.5
REGRESSION = dict(seed_start=91_030_000, episodes=600)
REGRESSION_REFERENCE = dict(contacts=579, opponentward_returns=364, projected_goal_mouth_hits=11)
TUNING_SEEDS = (201, 202)
CONFIRMATION_SEEDS = (401, 402, 403)
STEPS = {'pilot': 128, 'interception-search': 250_000, 'interception-confirm': 1_000_000}
SUITES = {'pilot': (92_090_000, 8), 'interception-search': (92_020_000, 160),
          'interception-confirm': (92_030_000, 300), 'test': (92_040_000, 600)}


def configuration(checkpoint=PARENT, *, smoke=False):
    """Build the speed-sweep campaign input from the default campaign template."""
    template = read(REPO / 'decision_making/cluster/campaign.json')
    slurm = dict(template['slurm'], concurrency=2 if smoke else 12)
    # Short time limit for smoke jobs
    if smoke:
        slurm['time'] = '00:15:00'
    stages = ['pilot', 'test'] if smoke else ['interception-search', 'interception-confirm', 'test']
    return dict(workflow=dict(type=WORKFLOW, stages=stages, smoke_only=smoke),
                source=initialization(checkpoint, reset_exploration=True),
                evaluation=template['evaluation'], device='cpu', slurm=slurm)


def recipes(original):
    """Draw once so both conditions use the same candidate settings."""
    rng = np.random.default_rng(45902)
    result = [dict(ppo=original['ppo'], initial_std=original['network'].get('initial_std'))]
    # Parent's own settings plus 23 random PPO recipes
    for _ in range(23):
        rollout = int(rng.choice([1024, 2048, 4096]))
        ppo = dict(original['ppo'], learning_rate=float(np.exp(rng.uniform(np.log(3e-5), np.log(5e-4)))),
                   gamma=float(rng.choice([.99, .995, .997])), gae_lambda=float(rng.uniform(.90, .99)),
                   clip_epsilon=float(rng.uniform(.10, .25)), rollout_steps=rollout,
                   batch_size=int(rng.choice([32, 64, 128])), update_epochs=int(rng.choice([3, 5, 10])))
        std = float(np.exp(rng.uniform(np.log(.08), np.log(.40))))
        result.append(dict(ppo=ppo, initial_std=std))
    return dict(zip((f'ppo-{index:02d}' for index in range(len(result))), result))


def resolve(campaign):
    """Build the slow-feed config and the Campaign 1 regression config from the seed 103 parent."""
    from .pool import validate_interface
    from decision_making.rl.train_ppo import _resolve_config

    parent = dict(campaign['source'])
    parent['source'] = str((REPO / Path(parent['source']).expanduser()).resolve())
    # Only the agreed Campaign 1 actor, with exploration reset
    if parent['source_sha256'] != PARENT_SHA256 or not parent['reset_exploration']:
        raise ValueError('Campaign 2 requires the final Campaign 1 seed 103 actor and fresh exploration')
    original = _resolve_config(source_config(parent), checkpoint=True)
    settings = original['environment_kwargs']
    # Parent must match the Campaign 1 environment exactly
    if ((original['environment'], original['interface_version'], original['network']['hidden_sizes'])
            != ('interception_2d', 3, [32, 32]) or settings['episode_seconds'] != 3.
            or settings['first_contact_shaping'] != dict(direction_bonus=.20, placement_bonus=.80)
            or set(settings['scenario_mixture']) != {'ordinary', 'fast'}):
        raise ValueError('Unexpected seed 103 policy or Campaign 1 environment contract')
    smoke = campaign['workflow']['smoke_only']
    mixed = deepcopy(original)
    mixed['environment_kwargs']['first_contact_shaping'] = dict(direction_bonus=0., placement_bonus=0.)
    common = deepcopy(mixed)
    common['environment_kwargs'].update(scenario_mixture=MIXTURE, slow_feed_seconds=5.)
    common['training'].update(evaluation_seed_start=92_010_000, evaluation_episodes=8 if smoke else 32)
    common['early_stopping']['enabled'] = False
    common = _resolve_config(common)
    validate_interface(original, common)
    validate_interface(original, mixed)
    return dict(campaign, source=parent, config=common, mixed_config=mixed, recipes=recipes(original),
                deployment_guardrail=CONTACT_MIN, strong_forward_m_s=STRONG_VY,
                code_fingerprint=code_fingerprint())


def training_task(campaign, stage, recipe_id, condition, seed):
    """Make one training task for a recipe, arm and seed."""
    config = deepcopy(campaign['config'])
    recipe = campaign['recipes'][recipe_id]
    config['seed'] = seed
    config['ppo'] = recipe['ppo']
    # Keep the parent's std unless the recipe sets one
    if recipe['initial_std'] is not None:
        config['network']['initial_std'] = recipe['initial_std']
    config['training']['total_steps'] = STEPS[stage]
    # Keep intermediate evaluation costs comparable when rollout lengths differ.
    config['training']['evaluate_every_updates'] = max(1, 50_000 // config['ppo']['rollout_steps'])
    shaping = dict(direction_bonus=.20, placement_bonus=.80)
    # The speed arm adds the forward-speed reward curve
    if condition == CONDITIONS[1]:
        shaping['forward_speed_curve'] = SPEED_CURVE
    config['environment_kwargs']['first_contact_shaping'] = shaping
    return dict(kind='train', config=config, evaluation_config=campaign['config'],
                initialization=dict(campaign['source'], critic_seed=seed, diagnostic_seed_start=92_015_000),
                condition=condition, recipe_id=recipe_id, seed=seed, pair_id=f'{recipe_id}:{seed}')


def build_tasks(campaign, root, stage):
    """Build paired training tasks for both arms, or test tasks for each policy and the parent."""
    from .campaign import stage_result

    smoke = campaign['workflow']['smoke_only']
    # Only this campaign's stages
    if stage not in campaign['workflow']['stages']:
        raise ValueError(f'Stage {stage} is outside this campaign')
    # Test: evaluate every trained policy and the frozen parent
    if stage == 'test':
        previous = stage_result(root, 'pilot' if smoke else 'interception-confirm')
        source = campaign['source']
        candidates = [*previous['candidates'], dict(id='frozen', condition='frozen',
                          checkpoint=source['source'], checkpoint_sha256=source['source_sha256'])]
        return [dict(kind='first-contact-speed-test', candidate=candidate) for candidate in candidates]
    # Pick recipes and seeds: pilot, full search, or the search winners
    if stage == 'pilot':
        recipe_ids, seeds = ['ppo-00'], [901]
    elif stage == 'interception-search':
        recipe_ids, seeds = campaign['recipes'], TUNING_SEEDS
    else:
        recipe_ids = stage_result(root, 'interception-search')['confirmation_recipes']
        seeds = CONFIRMATION_SEEDS
    return [training_task(campaign, stage, recipe, condition, seed)
            for recipe in recipe_ids for seed in seeds for condition in CONDITIONS]


def strong(row):
    """Whether a return left at least 1.5 m/s toward the opponent."""
    vy = row['outgoing_vy']
    return vy is not None and vy >= STRONG_VY


def band_metrics(records):
    """Contact, return, strong-return and outgoing-speed statistics for a set of feeds."""
    forward = [row for row in records if row['opponentward_hit']]
    n = len(records)
    def speed_quantiles(speeds):
        """Quartiles of the speeds, or None if there are none."""
        return dict(zip(('p25', 'median', 'p75'), np.quantile(speeds, [.25, .50, .75]).tolist())) if speeds else None

    return dict(feeds=n, contacts=sum(row['contacted'] for row in records),
                contact_rate=sum(row['contacted'] for row in records)/n,
                unmeasured_contacts=sum(row['contacted'] and row['outgoing_vy'] is None for row in records),
                contacts_after_three_seconds=sum((row['first_contact_seconds'] or 0.) > 3. + 1e-10 for row in records),
                timeouts=sum(row['timeout'] for row in records), opponentward_returns=len(forward),
                opponentward_return_rate=len(forward)/n, strong_returns=sum(map(strong, records)),
                strong_return_rate=sum(map(strong, records))/n,
                projected_goal_mouth_hits=sum(row['projected_goal_mouth_hit'] for row in records),
                outgoing_vy_m_s=speed_quantiles([row['outgoing_vy'] for row in forward]),
                outgoing_speed_m_s=speed_quantiles([np.hypot(row['outgoing_vx'], row['outgoing_vy']) for row in forward]))


def evaluate_candidate(campaign, stage, candidate, destination):
    """Evaluate a policy on the slow-feed suite and the Campaign 1 regression suite."""
    from .pool import evaluate_candidates

    smoke = campaign['workflow']['smoke_only']
    start, episodes = SUITES['pilot' if smoke else stage]
    regression = dict(seed_start=92_091_000, episodes=8) if smoke else REGRESSION
    suites = {'slow_curriculum': (campaign['config'], dict(seed_start=start, episodes=episodes)),
              'campaign_1_mixed': (campaign['mixed_config'], regression)}
    reports = {}
    # Overall and per-speed-band metrics for each suite
    for name, (config, suite) in suites.items():
        result = evaluate_candidates([candidate], config, suite, destination / name, device=campaign['device'],
                        bootstrap_samples=campaign['evaluation']['bootstrap_samples'], probes=False)
        evaluated = result['candidates'][0]
        records = read(evaluated['episode_records'])
        reports[name] = dict(suite_id=evaluated['evaluation_suite_id'], episode_records=evaluated['episode_records'],
            overall=band_metrics(records), by_speed_band={band: band_metrics(rows) for band in MIXTURE
                if (rows := [row for row in records if row['scenario'] == band])})
    return dict(candidate, speed_evaluation=reports)


def recipe_rank(candidates, condition):
    """Rank an arm's recipes: guardrail-eligible first, then very-slow strong returns and contact."""
    recipe_ids = dict.fromkeys(row['recipe_id'] for row in candidates)
    results = []
    # Summarize each recipe over its seeds
    for recipe_id in recipe_ids:
        rows = [row for row in candidates if row['recipe_id'] == recipe_id and row['condition'] == condition]
        mixed = [row['speed_evaluation']['campaign_1_mixed']['overall']['contact_rate'] for row in rows]
        slow = [row['speed_evaluation']['slow_curriculum']['by_speed_band']['very_slow'] for row in rows]
        results.append(dict(recipe_id=recipe_id, eligible=min(mixed) > CONTACT_MIN,
            worst_mixed_contact=min(mixed), very_slow_contact=float(np.mean([row['contact_rate'] for row in slow])),
            very_slow_strong_returns=float(np.mean([row['strong_return_rate'] for row in slow]))))
    return sorted(results, key=lambda row: (not row['eligible'], -row['very_slow_strong_returns'],
                                           -row['very_slow_contact'], row['recipe_id']))


def compare(candidate, reference, *, samples):
    """Paired very-slow contact and strong-return differences with bootstrap 95% intervals."""
    left_path = candidate['speed_evaluation']['slow_curriculum']['episode_records']
    right_path = reference['speed_evaluation']['slow_curriculum']['episode_records']
    left = [row for row in read(left_path) if row['scenario'] == 'very_slow']
    right = [row for row in read(right_path) if row['scenario'] == 'very_slow']
    # Both policies must have seen the same very-slow feeds
    if [r['seed'] for r in left] != [r['seed'] for r in right] or not left:
        raise ValueError('Paired metrics require the same very-slow feeds')
    rng = np.random.default_rng(45902)
    draws = rng.integers(len(left), size=(samples, len(left)))
    result = {}
    # Per-feed difference, then bootstrap its mean
    for name, value in [('contact', lambda row: row['contacted']), ('strong_return', strong)]:
        difference = np.asarray([int(value(a))-int(value(b)) for a, b in zip(left, right)])
        result[name] = dict(delta=float(difference.mean()),
                            paired_95_percent_interval=np.quantile(difference[draws].mean(axis=1), [.025, .975]).tolist())
    return result


def pace_success(candidates, comparisons, baseline):
    """Check each speed-arm recipe against the campaign's contact and strong-return targets."""
    baseline_contact = baseline['speed_evaluation']['slow_curriculum']['by_speed_band']['very_slow']['contact_rate']
    contact_target = (max(.95, baseline_contact-.01) if baseline_contact >= .95 else baseline_contact+.05)
    by_id = {row['id']: row for row in comparisons}
    result = {}
    # Average each speed-arm recipe's paired comparisons over its seeds
    for recipe in dict.fromkeys(row['recipe_id'] for row in candidates if row['condition'] == CONDITIONS[1]):
        group = [by_id[row['id']] for row in candidates
                 if row['condition'] == CONDITIONS[1] and row['recipe_id'] == recipe]
        versus_frozen = float(np.mean([row['versus_frozen']['strong_return']['delta'] for row in group]))
        versus_control = float(np.mean([row['versus_control']['strong_return']['delta'] for row in group]))
        contact = baseline_contact + float(np.mean([row['versus_frozen']['contact']['delta'] for row in group]))
        improved_pairs = sum(row['versus_control']['strong_return']['delta'] > 0. for row in group)
        mixed_pass = all(row['mixed_guardrail_met'] for row in group)
        result[recipe] = dict(mixed_guardrail_met=mixed_pass, very_slow_contact=contact,
            very_slow_contact_target=contact_target, strong_return_delta_vs_frozen=versus_frozen,
            strong_return_delta_vs_control=versus_control, pairs_improved=improved_pairs, pairs=len(group),
            target_met=(mixed_pass and contact + 1e-12 >= contact_target and versus_frozen + 1e-12 >= .10
                        and versus_control + 1e-12 >= .05 and improved_pairs >= 2))
    return result


def collect(campaign, root, stage, outputs):
    """Collect training with recipe rankings, or the test stage's paired comparisons."""
    from .campaign import stage_result, training_collection

    candidates = [row for output in outputs for row in output['candidates']]
    # Every candidate must have used the same two suites
    for suite in ('slow_curriculum', 'campaign_1_mixed'):
        if len({row['speed_evaluation'][suite]['suite_id'] for row in candidates}) != 1:
            raise ValueError('Campaign comparisons require identical evaluation suites')
    # Test: compare each policy with the parent and its paired control
    if stage == 'test':
        baseline = next(row for row in candidates if row['id'] == 'frozen')
        regression = baseline['speed_evaluation']['campaign_1_mixed']['overall']
        smoke = campaign['workflow']['smoke_only']
        replay = {key: regression[key] for key in REGRESSION_REFERENCE}
        controls = {row['pair_id']: row for row in candidates if row['condition'] == CONDITIONS[0]}
        comparisons = []
        samples = campaign['evaluation']['bootstrap_samples']
        # One comparison per trained policy
        for row in candidates:
            # Skip the parent itself
            if row['id'] == 'frozen':
                continue
            item = dict(id=row['id'], pair_id=row['pair_id'], condition=row['condition'],
                mixed_guardrail_met=None if smoke else (
                    row['speed_evaluation']['campaign_1_mixed']['overall']['contact_rate'] > CONTACT_MIN),
                versus_frozen=compare(row, baseline, samples=samples))
            # Speed-arm policies are also compared to their placement-only pair
            if row['condition'] == CONDITIONS[1]:
                item['versus_control'] = compare(row, controls[row['pair_id']], samples=samples)
            comparisons.append(item)
        winners = {} if smoke else stage_result(root, 'interception-confirm')['winners']
        return dict(format_version=1, stage=stage, candidates=candidates, comparisons=comparisons,
                    frozen_regression_replay=None if smoke else dict(campaign_1=REGRESSION_REFERENCE,
                        campaign_2=replay, matches=replay == REGRESSION_REFERENCE),
                    validation_winners=winners, pace_success={} if smoke else pace_success(candidates, comparisons, baseline))
    # Training runs must finish exactly their budget from step 0
    for row in candidates:
        if (row['starting_steps'] or row['final_steps'] != STEPS[stage]
                or checksum(row['checkpoint']) != row['checkpoint_sha256']):
            raise ValueError('Training did not produce the promised exact final checkpoint')
    result = training_collection(stage, candidates)
    # Rank recipes per arm; confirm the baseline plus each arm's winner
    if stage != 'pilot':
        rankings = {arm: recipe_rank(candidates, arm) for arm in CONDITIONS}
        winners = {arm: next((row['recipe_id'] for row in ranks if row['eligible']), None)
                   for arm, ranks in rankings.items()}
        result.update(rankings=rankings, winners=winners,
                      confirmation_recipes=list(dict.fromkeys(['ppo-00', *(r for r in winners.values() if r)])))
    return result


def main():
    """Write a speed-sweep campaign input file."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=PARENT)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    write(args.output, configuration(args.source, smoke=args.smoke))


# Run as a script
if __name__ == '__main__':
    main()

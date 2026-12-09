# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Staged first-contact placement fine-tuning from the frozen XY actor."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

from .experiments import (REPO, checksum, code_fingerprint, initialization,
                          read, source_config, write)


WORKFLOW = 'first-contact-placement'
SOURCE_SHA256 = '8c39d0617548eaaa4c15e368e8ca45e5ee476de15a45e51cb8866c778d82cc17'
MEASURES = ('contact_rate', 'opponentward_hit_rate', 'projected_goal_mouth_hit_rate')


def configuration(checkpoint, *, smoke=False):
    """Build the first-contact campaign input from the default campaign template."""
    template = read(REPO / 'decision_making/cluster/campaign.json')
    evaluation = template['evaluation']
    # Keep these episodes disjoint from the parent's 90,000,000 development suite.
    for index, stage in enumerate(('development', 'validation', 'test'), start=1):
        evaluation[stage]['seed_start'] = 91_000_000 + 10_000 * index
        # Smoke runs use their own tiny suites
        if smoke:
            evaluation[stage].update(seed_start=91_900_000 + 10_000 * index, episodes=6)
    stages = ['pilot' if smoke else 'interception-confirm', 'validation', 'test']
    slurm = dict(template['slurm'], concurrency=0)
    # Short time limit for smoke jobs
    if smoke:
        slurm['time'] = '00:15:00'
    return dict(workflow=dict(type=WORKFLOW, stages=stages, smoke_only=smoke),
                source=initialization(checkpoint, reset_exploration=True),
                confirmation_seeds=template['confirmation_seeds'][:1] if smoke else template['confirmation_seeds'],
                total_steps=128 if smoke else 1_000_000,
                evaluation=evaluation, device='cpu', slurm=slurm)


def resolve(campaign):
    """Build the shaped training config and the unshaped evaluation config from the frozen actor."""
    from decision_making.rl.train_ppo import _resolve_config
    from .pool import validate_interface

    parent = campaign['source']
    # Only the agreed XY actor, with exploration reset
    if parent['source_sha256'] != SOURCE_SHA256 or not parent['reset_exploration']:
        raise ValueError('The campaign requires the agreed XY actor and fresh exploration')
    original = _resolve_config(source_config(parent), checkpoint=True)
    # Parent must be the 32x32 interception policy on interface v3
    if (original['environment'], original['interface_version'], original['network']['hidden_sizes']) != (
            'interception_2d', 3, [32, 32]):
        raise ValueError('Unexpected checkpoint architecture or task interface')
    config = deepcopy(original)
    config['early_stopping']['enabled'] = False
    development = campaign['evaluation']['development']
    config['training'].update(total_steps=campaign['total_steps'],
                              evaluation_seed_start=development['seed_start'],
                              evaluation_episodes=development['episodes'])
    # Transfer diagnostics must not consume the held-out suites.
    parent['diagnostic_seed_start'] = development['seed_start'] + 1_000
    config['environment_kwargs']['first_contact_shaping'] = dict(direction_bonus=.20, placement_bonus=.80)
    config = _resolve_config(config)
    common = deepcopy(config)
    common['environment_kwargs']['first_contact_shaping'] = dict(direction_bonus=0., placement_bonus=0.)
    validate_interface(original, config)
    validate_interface(config, common)
    campaign.update(config=config, evaluation_config=common, code_fingerprint=code_fingerprint())
    return campaign


def build_tasks(campaign, root, stage):
    """Train one fine-tune per seed, then evaluate each candidate (plus the frozen parent) separately."""
    from .campaign import stage_result

    training, validation, test = campaign['workflow']['stages']
    # Training stage, or pick the candidates to evaluate
    if stage == training:
        return [dict(kind='train', config=dict(campaign['config'], seed=seed), seed=seed,
                     condition='first_contact_placement', initialization=campaign['source'],
                     evaluation_config=campaign['evaluation_config'])
                for seed in campaign['confirmation_seeds']]
    if stage == validation:
        candidates = stage_result(root, training)['candidates']
        parent = campaign['source']
        candidates = [*candidates, dict(id='frozen', condition='frozen',
                                       checkpoint=parent['source'], checkpoint_sha256=parent['source_sha256'])]
    elif stage == test:
        candidates = stage_result(root, validation)['candidates']
        # Preserve candidate identity while leaving validation results in their own report.
        candidates = [{k: v for k, v in row.items()
                       if k not in ('validation', 'episode_records', 'evaluation_suite_id')}
                      for row in candidates]
    else:
        raise ValueError(f'Unsupported first-contact campaign stage: {stage}')
    return [dict(kind='evaluate', candidates=[candidate], config=campaign['evaluation_config'],
                 suite=campaign['evaluation'][stage], probes=False)
            for candidate in candidates]


def collect(campaign, root, stage, outputs):
    """Collect training runs, or compare evaluated policies to the frozen parent per 100 shots."""
    from .campaign import training_collection

    # Training stage: every run must be complete and evaluated
    if stage == campaign['workflow']['stages'][0]:
        candidates = [row for output in outputs for row in output['candidates']]
        for row in candidates:
            if (row['final_steps'] != campaign['total_steps']
                    or row['starting_steps'] != 0
                    or checksum(row['checkpoint']) != row['checkpoint_sha256']
                    or not all(key in row['metrics'] for key in MEASURES)):
                raise ValueError('First-contact training did not produce a complete, evaluated checkpoint')
        return training_collection(stage, candidates)

    evaluations = [output['evaluation'] for output in outputs]
    suite = evaluations[0]['suite']
    candidates = [row for evaluation in evaluations for row in evaluation['candidates']]
    # All tasks must have used the same suite
    if (any(evaluation['suite'] != suite for evaluation in evaluations)
            or len({row['evaluation_suite_id'] for row in candidates}) != 1):
        raise ValueError('First-contact evaluation must share one suite')
    frozen = next(row['validation'] for row in candidates if row['id'] == 'frozen')
    comparisons = []
    # Compare each fine-tuned policy with the frozen parent
    for row in candidates:
        # Skip the parent itself
        if row['id'] == 'frozen':
            continue
        metrics = row['validation']
        comparisons.append(dict(
            id=row['id'], seed=row['seed'], contact_guardrail_met=metrics['contact_rate'] > .95,
            per_100={key: 100 * metrics[key] for key in MEASURES},
            change_per_100={key: 100 * (metrics[key] - frozen[key]) for key in MEASURES}))
    return dict(format_version=1, stage=stage, suite=suite, candidates=candidates,
                primary_metric='projected_goal_mouth_hit_rate', comparisons=comparisons)


def main():
    """Write a first-contact campaign input file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    write(args.output, configuration(args.source, smoke=args.smoke))


# Run as a script
if __name__ == '__main__':
    main()

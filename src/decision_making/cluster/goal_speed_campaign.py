# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Fine-tune Campaign 2 placement policies for better shots on goal."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from statistics import median

from .experiments import REPO, MODELS, checksum, code_fingerprint, initialization, read, source_config, write


WORKFLOW = 'goal-speed-fine-tune'
PARENT_PATHS = {401: MODELS / 'other_runs/campaign_2/xy_campaign2_ppo00_original_reward_seed401.pt',
                402: MODELS / 'campaign_2/xy_campaign2_ppo00_original_reward_seed402.pt'}
PARENT_HASHES = {
    401: 'f7c0618fdfddc075ff839d6bdd2cf68768efb59542c162bf2f4f023b655161cb',
    402: '6ec49d7df31579b2ac44e4f7bb140dd8ceb1ec3792fba9e3d370aef2473fd237',
}
PREVIOUS_SPEED_HASHES = {
    401: '54f6edec127a00a608bd897ad3b719d5723f1cca3b8d8756cd1414c29276c03a',
    402: 'aa9d92cb4196534ff131284f6a016b19a3765573e71c65dc6e1c624feb317f03',
}
SPEED_CURVE = [[0., 0.], [.5, .05], [1., .10], [1.5, .25],
               [2., .30], [2.5, .35], [3., .40]]
DEFENSE_Y_M = .100


def configuration(*, smoke=False, aim_focused=False, low_contact=False, previous_checkpoints=()):
    """Build the goal-speed campaign input for the chosen reward recipe."""
    stage = 'pilot' if smoke else 'interception-search'
    config = dict(
        workflow=dict(type=WORKFLOW, stages=[stage], smoke_only=smoke, aim_focused=aim_focused),
        device='cpu',
        slurm=dict(partition='compsci', cpus=2, mem_gb=8, concurrency=2,
                   time='00:15:00' if smoke else '1-00:00:00'),
    )
    # Low-contact runs also compare against the earlier speed checkpoints
    if low_contact:
        config['workflow']['low_contact'] = True
        config['previous_checkpoints'] = [str(path) for path in previous_checkpoints]
    return config


def resolve(campaign):
    """Build one fine-tune task per Campaign 2 parent with goal-aimed speed shaping."""
    from decision_making.rl.train_ppo import _resolve_config

    workflow = campaign['workflow']
    smoke = workflow['smoke_only']
    aim_focused = workflow.get('aim_focused', False)
    low_contact = workflow.get('low_contact', False)
    previous_paths = campaign.get('previous_checkpoints', ())
    # Low-contact needs both earlier checkpoints and excludes aim-focused
    if low_contact and (aim_focused or len(previous_paths) != len(PARENT_HASHES)):
        raise ValueError('Low-contact training requires both previous speed checkpoints in seed order')
    previous_by_seed = dict(zip(PARENT_HASHES, previous_paths))
    seeds = (401,) if aim_focused else PARENT_HASHES
    speed_curve = [[speed, bonus / 2.] for speed, bonus in SPEED_CURVE] if aim_focused else SPEED_CURVE
    tasks = []
    # One task per parent seed
    for seed in seeds:
        parent = initialization(PARENT_PATHS[seed])
        # Parent must be the agreed Campaign 2 checkpoint
        if parent['source_sha256'] != PARENT_HASHES[seed]:
            raise ValueError(f'Unexpected Campaign 2 checkpoint for seed {seed}')
        parent['diagnostic_seed_start'] = 92_055_000
        original = _resolve_config(source_config(parent), checkpoint=True)
        # ... and trained with this seed
        if original['seed'] != seed:
            raise ValueError(f'Unexpected training seed in checkpoint for seed {seed}')
        evaluation = deepcopy(original)
        evaluation['environment_kwargs']['defense_y'] = DEFENSE_Y_M
        target = deepcopy(evaluation)
        shaping = target['environment_kwargs']['first_contact_shaping']
        shaping.update(forward_speed_curve=deepcopy(speed_curve), weight_speed_by_goal_aim=True)
        # Aim-focused raises the placement bonus (speed curve is halved above)
        if aim_focused:
            shaping['placement_bonus'] = 1.20
        # Low-contact adds a base contact reward
        if low_contact:
            target['environment_kwargs']['contact_reward'] = .25
        target['training']['total_steps'] = 128 if smoke else 250_000
        # Smoke runs evaluate on 8 episodes
        if smoke:
            target['training']['evaluation_episodes'] = 8
            evaluation['training']['evaluation_episodes'] = 8
        task = dict(kind='train', seed=seed, config=_resolve_config(target),
                    evaluation_config=evaluation, initialization=parent)
        # Attach the verified earlier speed checkpoint for comparison
        if low_contact:
            previous = Path(previous_by_seed[seed]).expanduser().resolve()
            expected_hash = PREVIOUS_SPEED_HASHES[seed]
            if checksum(previous) != expected_hash:
                raise ValueError(f'Unexpected previous speed checkpoint for seed {seed}')
            task['previous_speed_candidate'] = dict(
                id='previous_speed', checkpoint=str(previous), checkpoint_sha256=expected_hash)
        tasks.append(task)
    suite = dict(seed_start=92_050_000, episodes=8 if smoke else 600)
    return dict(campaign, tasks=tasks, comparison_suite=suite, code_fingerprint=code_fingerprint())


def build_tasks(campaign, stage):
    """Return the tasks frozen at resolve time."""
    # Only this campaign's single stage
    if stage not in campaign['workflow']['stages']:
        raise ValueError(f'Stage {stage} is outside this campaign')
    return campaign['tasks']


def shot_metrics(records):
    """Contact rate, on-target shots and their outgoing speed for a set of feeds."""
    on_target = [row['outgoing_vy'] for row in records if row['projected_goal_mouth_hit']]
    return dict(
        feeds=len(records),
        contact_rate=sum(row['contacted'] for row in records) / len(records),
        projected_goal_mouth_hits=len(on_target),
        projected_goal_mouth_hit_rate=len(on_target) / len(records),
        median_outward_speed_on_target_m_s=median(on_target) if on_target else None,
        on_target_above_2_m_s=sum(speed > 2. for speed in on_target),
    )


def evaluate_comparison(campaign, task, trained, destination):
    """Evaluate parent, fine-tuned (and earlier speed) policies on one suite and compare shots."""
    from .pool import evaluate_candidates

    parent = task['initialization']
    candidates = [
        dict(id='parent', checkpoint=parent['source'], checkpoint_sha256=parent['source_sha256']),
        dict(id='fine_tuned', checkpoint=trained['checkpoint'],
             checkpoint_sha256=trained['checkpoint_sha256']),
    ]
    # Include the earlier speed checkpoint when there is one
    if 'previous_speed_candidate' in task:
        candidates.append(task['previous_speed_candidate'])
    report = evaluate_candidates(candidates, task['evaluation_config'], campaign['comparison_suite'],
                                 destination, device=campaign['device'], probes=False)
    comparison = {}
    # Shot metrics overall and on very slow feeds
    for candidate in report['candidates']:
        records = read(candidate['episode_records'])
        very_slow = [row for row in records if row['scenario'] == 'very_slow']
        comparison[candidate['id']] = dict(checkpoint=candidate['checkpoint'],
                                           very_slow=shot_metrics(very_slow),
                                           **shot_metrics(records))
    write(destination / 'comparison.json', comparison)
    return comparison


def main():
    """Parse the recipe flags and write a goal-speed campaign input file."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--smoke', action='store_true')
    recipe = parser.add_mutually_exclusive_group()
    recipe.add_argument('--aim-focused', action='store_true',
                        help='train seed 401 with a 1.20 placement bonus and 0.20 speed cap')
    recipe.add_argument('--low-contact', action='store_true',
                        help='train both seeds with a 0.25 base contact reward')
    parser.add_argument('--previous-checkpoints', type=Path, nargs=2, metavar=('SEED401', 'SEED402'),
                        help='paths to the earlier speed-trained checkpoints for --low-contact comparisons')
    args = parser.parse_args()
    # --low-contact and --previous-checkpoints go together
    if args.low_contact != bool(args.previous_checkpoints):
        parser.error('--low-contact and --previous-checkpoints must be used together')
    write(args.output, configuration(smoke=args.smoke, aim_focused=args.aim_focused,
                                     low_contact=args.low_contact,
                                     previous_checkpoints=args.previous_checkpoints or ()))


# Run as a script
if __name__ == '__main__':
    main()

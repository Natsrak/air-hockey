"""Fine-tune Campaign 2 placement policies for better shots on goal."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from statistics import median

from .experiments import REPO, code_fingerprint, initialization, read, source_config, write


WORKFLOW = 'goal-speed-fine-tune'
PARENT_DIRECTORY = REPO / 'decision_making/hardware/models/good_pt'
PARENT_TEMPLATE = 'xy_campaign2_ppo00_original_reward_seed{seed}.pt'
PARENT_HASHES = {
    401: 'f7c0618fdfddc075ff839d6bdd2cf68768efb59542c162bf2f4f023b655161cb',
    402: '6ec49d7df31579b2ac44e4f7bb140dd8ceb1ec3792fba9e3d370aef2473fd237',
}
SPEED_CURVE = [[0., 0.], [.5, .05], [1., .10], [1.5, .25],
               [2., .30], [2.5, .35], [3., .40]]
DEFENSE_Y_M = .100


def configuration(*, smoke=False, aim_focused=False):
    stage = 'pilot' if smoke else 'interception-search'
    return dict(
        workflow=dict(type=WORKFLOW, stages=[stage], smoke_only=smoke, aim_focused=aim_focused),
        device='cpu',
        slurm=dict(partition='compsci', cpus=2, mem_gb=8, concurrency=2,
                   time='00:15:00' if smoke else '1-00:00:00'),
    )


def resolve(campaign):
    from decision_making.rl.train_ppo import _resolve_config

    workflow = campaign['workflow']
    smoke = workflow['smoke_only']
    aim_focused = workflow.get('aim_focused', False)
    seeds = (401,) if aim_focused else PARENT_HASHES
    speed_curve = [[speed, bonus / 2.] for speed, bonus in SPEED_CURVE] if aim_focused else SPEED_CURVE
    tasks = []
    for seed in seeds:
        parent = initialization(PARENT_DIRECTORY / PARENT_TEMPLATE.format(seed=seed))
        if parent['source_sha256'] != PARENT_HASHES[seed]:
            raise ValueError(f'Unexpected Campaign 2 checkpoint for seed {seed}')
        parent['diagnostic_seed_start'] = 92_055_000
        original = _resolve_config(source_config(parent), checkpoint=True)
        if original['seed'] != seed:
            raise ValueError(f'Unexpected training seed in checkpoint for seed {seed}')
        evaluation = deepcopy(original)
        evaluation['environment_kwargs']['defense_y'] = DEFENSE_Y_M
        target = deepcopy(evaluation)
        shaping = target['environment_kwargs']['first_contact_shaping']
        shaping.update(forward_speed_curve=deepcopy(speed_curve), weight_speed_by_goal_aim=True)
        if aim_focused:
            shaping['placement_bonus'] = 1.20
        target['training']['total_steps'] = 128 if smoke else 250_000
        if smoke:
            target['training']['evaluation_episodes'] = 8
            evaluation['training']['evaluation_episodes'] = 8
        tasks.append(dict(kind='train', seed=seed, config=_resolve_config(target),
                          evaluation_config=evaluation, initialization=parent))
    suite = dict(seed_start=92_050_000, episodes=8 if smoke else 600)
    return dict(campaign, tasks=tasks, comparison_suite=suite, code_fingerprint=code_fingerprint())


def build_tasks(campaign, stage):
    if stage not in campaign['workflow']['stages']:
        raise ValueError(f'Stage {stage} is outside this campaign')
    return campaign['tasks']


def shot_metrics(records):
    on_target = [row['outgoing_vy'] for row in records if row['projected_goal_mouth_hit']]
    return dict(
        feeds=len(records),
        contact_rate=sum(row['contacted'] for row in records) / len(records),
        projected_goal_mouth_hits=len(on_target),
        projected_goal_mouth_hit_rate=len(on_target) / len(records),
        median_outward_speed_on_target_m_s=median(on_target) if on_target else None,
        on_target_above_2_m_s=sum(speed > 2. for speed in on_target),
    )


def evaluate_pair(campaign, task, trained, destination):
    from .pool import evaluate_candidates

    parent = task['initialization']
    candidates = [
        dict(id='parent', checkpoint=parent['source'], checkpoint_sha256=parent['source_sha256']),
        dict(id='fine_tuned', checkpoint=trained['checkpoint'],
             checkpoint_sha256=trained['checkpoint_sha256']),
    ]
    report = evaluate_candidates(candidates, task['evaluation_config'], campaign['comparison_suite'],
                                 destination, device=campaign['device'], probes=False)
    comparison = {}
    for candidate in report['candidates']:
        records = read(candidate['episode_records'])
        very_slow = [row for row in records if row['scenario'] == 'very_slow']
        comparison[candidate['id']] = dict(checkpoint=candidate['checkpoint'],
                                           very_slow=shot_metrics(very_slow),
                                           **shot_metrics(records))
    write(destination / 'comparison.json', comparison)
    return comparison


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--aim-focused', action='store_true',
                        help='train seed 401 with a 1.20 placement bonus and 0.20 speed cap')
    args = parser.parse_args()
    write(args.output, configuration(smoke=args.smoke, aim_focused=args.aim_focused))


if __name__ == '__main__':
    main()

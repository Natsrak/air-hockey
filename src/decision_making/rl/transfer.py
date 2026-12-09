# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Initialize a new PPO experiment from a trusted actor checkpoint.

Adapters explicitly approve environment pairs and describe observation semantics.
Matching tensor sizes alone never authorize a transfer. No training runs here.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict, dataclass
import hashlib
import io
import json
from pathlib import Path
import random

import numpy as np
import torch

from .evaluate import evaluate
from decision_making.hardware.observations import GOAL_FIELDS
from .ppo_agent import PPOAgent
from .train_ppo import (_capture_rng_state, _resolve_config, _restore_rng_state,
                        load_config, make_env, save_checkpoint)


@dataclass(frozen=True)
class ObservationField:
    """One named physical quantity encoded as observation = scale * value + offset."""
    name: str
    scale: float = 1.
    offset: float = 0.


@dataclass(frozen=True)
class ActionField:
    name: str
    minimum: float
    maximum: float
    encoding: str = 'normalized_position_target'


def planned_xy_interface(config, env):
    """Sensor XY v3 and goal-aware return v4; continuous transfer unsupported."""
    expected_version = config['interface_version'] if config.get('interface_version') in (5, 6) else 4 if config['environment'] in ('return_2d', 'match_2d') else 3
    # Reject unexpected interface versions and continuous-action environments.
    if config['interface_version'] != expected_version or getattr(env, 'continuous', False):
        raise ValueError('This adapter requires non-continuous interception v3 or return v4')
    fields = [ObservationField(f'{body}_{axis}') for body in ('puck', 'mallet')
              for axis in ('x', 'y', 'vx', 'vy')]
    # Return and match tasks append the goal-state fields.
    if config['environment'] in ('return_2d', 'match_2d'):
        fields.extend(ObservationField(name) for name in GOAL_FIELDS)
    actions = [ActionField(f'mallet_{axis}_target', float(bounds[0]), float(bounds[1]))
               for axis, bounds in zip(('x', 'y'), env.bounds)]
    # Opponent-aware schema appends the opponent's position fields.
    if config.get('observation_schema') == 'opponent_position_v1':
        fields.extend(ObservationField(name) for name in ('opponent_x', 'opponent_y', 'opponent_position_valid', 'opponent_observation_age_s'))
    # v5 and v6 also command an arrival velocity per axis.
    if config['interface_version'] in (5, 6):
        actions += [ActionField('mallet_'+axis+'_arrival', -env.limits.max_speed,
                               env.limits.max_speed, 'corexy_scaled_velocity') for axis in ('vx', 'vy')]
    # v6 also commands the arrival time.
    if config['interface_version'] == 6:
        actions.append(ActionField('arrival_time_s', *env.arrival_time_range_s, 'normalized_duration_after_receipt'))
    # The declared interface must match the environment's spaces.
    if len(fields) != env.observation_space.shape[0] or len(actions) != env.action_space.shape[0]:
        raise ValueError('Environment interface changed; update the transfer adapter first')
    return fields, actions


def planned_xy_adapter(source_config, target_config, source_env, target_env):
    """Check matching control timing and limits, then return both interfaces."""
    # Control period, motion limits and workspace must be identical.
    if source_env.frame_skip != target_env.frame_skip or source_env.dt != target_env.dt:
        raise ValueError('Transfer requires matching control periods (frame_skip and timestep)')
    if source_env.limits != target_env.limits or not np.array_equal(source_env.bounds, target_env.bounds):
        raise ValueError('Transfer requires matching trajectory limits and workspace')
    return (planned_xy_interface(source_config, source_env),
            planned_xy_interface(target_config, target_env))


# Add future transitions only after implementing and testing their interfaces.
ADAPTERS = {
    ('interception_2d', 'patricks_env'): ('interception_to_patricks_xy_v3', planned_xy_adapter),
    ('interception_2d', 'return_2d'): ('sensor_xy_v3_to_goal_v4', planned_xy_adapter),
    ('interception_2d', 'interception_2d'): ('sensor_xy_v3', planned_xy_adapter),
    ('return_2d', 'return_2d'): ('goal_xy_v4', planned_xy_adapter),
    ('return_2d', 'match_2d'): ('return_to_match_v4', planned_xy_adapter),
    ('match_2d', 'match_2d'): ('match_xy_v4', planned_xy_adapter),
}


def select_adapter(source_config, target_config):
    """Return the registered adapter for a source-to-target environment pair."""
    pair = (source_config.get('environment'), target_config.get('environment'))
    # Only explicitly approved environment pairs may transfer.
    if pair not in ADAPTERS:
        raise ValueError(f'No verified transfer adapter for {pair[0]} -> {pair[1]}. '
                         '1D and self-play transfers are not implemented. '
                         'Define and test the target policy interface before registering an adapter.')
    return ADAPTERS[pair]


def copy_actor(source, target, source_fields, target_fields, source_actions,
               target_actions, *, reset_exploration=False):
    """Preserve actor outputs for equivalent physical inputs via an affine mapping.

    Critic and optimizer are untouched. Unknown target features initially have
    zero influence. Missing source features or changed action semantics fail.
    """
    # Validate actions, field names and scales before touching weights.
    if source_actions != target_actions:
        raise ValueError('Action names, order, bounds and encoding must match exactly')
    source_names = [f.name for f in source_fields]
    target_names = [f.name for f in target_fields]
    if len(set(source_names)) != len(source_names) or len(set(target_names)) != len(target_names):
        raise ValueError('Observation names must be unique')
    missing = set(source_names) - set(target_names)
    if missing:  # every source input needs a target slot
        raise ValueError(f'Target is missing source observation fields: {sorted(missing)}')
    # Each field's encoding must be invertible.
    for field in (*source_fields, *target_fields):
        if not np.isfinite([field.scale, field.offset]).all() or field.scale == 0:
            raise ValueError('Observation scales must be finite/nonzero and offsets finite')
    src = source.network.actor.state_dict()
    dst = target.network.actor.state_dict()
    # Only the input layer may differ between source and target actors.
    if src.keys() != dst.keys() or any(src[k].shape != dst[k].shape
                                      for k in src if k != '0.weight'):
        raise ValueError('Actor hidden layers and output architecture must match')
    # Input layer widths must match the declared observation fields.
    if (src['0.weight'].shape != (dst['0.weight'].shape[0], len(source_fields))
            or dst['0.weight'].shape[1] != len(target_fields)):
        raise ValueError('Actor dimensions do not match the declared observation interfaces')
    adapted = {k: value.clone() for k, value in src.items()}
    adapted['0.weight'] = torch.zeros_like(dst['0.weight'])
    mappings = []
    # Move each source input column to its target slot, folding rescaling into weight and bias.
    for index, field in enumerate(source_fields):
        target_index = target_names.index(field.name)
        target_field = target_fields[target_index]
        multiplier = field.scale / target_field.scale
        offset = field.offset - multiplier * target_field.offset
        adapted['0.weight'][:, target_index] = src['0.weight'][:, index] * multiplier
        adapted['0.bias'] += src['0.weight'][:, index] * offset
        mappings.append(dict(source=field.name, source_index=index, target=field.name,
                             target_index=target_index, multiplier=multiplier, offset=offset))
    target.network.actor.load_state_dict(adapted)
    # Keep the source's exploration noise unless asked to reset it.
    if not reset_exploration:
        with torch.no_grad():
            target.network.log_std.copy_(source.network.log_std)
    return dict(observation_mapping=mappings,
                zero_initialized_inputs=[name for name in target_names if name not in source_names],
                action_mapping=[asdict(action) for action in target_actions],
                copied_actor_parameters=[key for key in src if key not in ('0.weight', '0.bias')],
                adapted_actor_parameters=['0.weight', '0.bias'],
                exploration='reset to target default' if reset_exploration else 'copied log_std',
                critic='fresh target initialization', optimizer='fresh; no moments copied')


def transfer_checkpoint(source_path: Path, target_config: dict, output_dir: Path, *,
                        reset_exploration=False, evaluation_episodes=None, critic_seed=None,
                        diagnostic_seed_start=None) -> Path:
    """Write initialized.pt, config.json and transfer.json into a new directory.

    CPU initialization is reproducible from the target seed. The resulting
    checkpoint is portable to the training device. Source bytes are read once
    so provenance remains accurate even if training atomically replaces it.
    """
    source_path, output_dir = Path(source_path).expanduser().resolve(), Path(output_dir).expanduser().resolve()
    if output_dir.exists():  # never overwrite an earlier transfer
        raise FileExistsError(f'Output directory already exists: {output_dir}; choose a new directory')
    data = source_path.read_bytes()
    state = torch.load(io.BytesIO(data), map_location='cpu', weights_only=False)
    if state.get('format_version') != 1:  # unknown checkpoint layout
        raise ValueError('Unsupported checkpoint format')
    from .train_ppo import require_approved_initialization
    require_approved_initialization(state)
    adapter_name, adapter = select_adapter(state['config'], target_config)
    source_config, target_config = _resolve_config(state['config'], checkpoint=True), _resolve_config(target_config)
    if source_config['network']['hidden_sizes'] != target_config['network']['hidden_sizes']:  # same hidden layers
        raise ValueError('Actor hidden layers must match; use the source network.hidden_sizes')
    settings = target_config['training']
    count = settings['evaluation_episodes'] if evaluation_episodes is None else evaluation_episodes
    # Validate the episode count and optional seeds.
    if type(count) is not int or count < 1:
        raise ValueError('evaluation_episodes must be a positive integer')
    if critic_seed is not None and (type(critic_seed) is not int or not 0 <= critic_seed < 2**32):
        raise ValueError('Invalid critic seed')
    if diagnostic_seed_start is not None and (type(diagnostic_seed_start) is not int or not 0 <= diagnostic_seed_start < 2**32-count):
        raise ValueError('Invalid diagnostic seed range')
    # Keep baseline and subsequent best-checkpoint comparisons on the same seeds.
    settings['evaluation_episodes'] = count
    # Preserve the caller's RNG state; source training RNGs are never restored.
    caller_rng = _capture_rng_state()
    try:
        with ExitStack() as stack:
            source_env = make_env(source_config)
            stack.callback(source_env.close)
            target_env = make_env(target_config)
            stack.callback(target_env.close)
            source_interface, target_interface = adapter(source_config, target_config, source_env, target_env)
            source_agent = PPOAgent(source_env.observation_space.shape[0],
                                    source_env.action_space.shape[0], source_config)
            source_agent.network.load_state_dict(state['agent']['network'])
            # Reseed after source construction: target critic is independent of source size/state.
            seed = target_config['seed']
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            target_agent = PPOAgent(target_env.observation_space.shape[0],
                                    target_env.action_space.shape[0], target_config)
            # Optionally rebuild the critic from its own seed.
            if critic_seed is not None:
                # Construct the critic alone: actor head size must not affect its RNG.
                with torch.random.fork_rng():
                    torch.manual_seed(critic_seed)
                    critic = target_agent.network.build_mlp(target_env.observation_space.shape[0],
                        tuple(target_config['network']['hidden_sizes']), 1)
                target_agent.network.critic.load_state_dict(critic.state_dict())
            report = copy_actor(source_agent, target_agent, source_interface[0],
                                target_interface[0], source_interface[1], target_interface[1],
                                reset_exploration=reset_exploration)
            # Same-interface transfer must reproduce the source actor exactly.
            if target_config['environment'] == 'patricks_env':
                inputs = torch.linspace(-1., 1., 64).reshape(8, 8)
                with torch.no_grad():
                    torch.testing.assert_close(source_agent.network.actor(inputs),
                                               target_agent.network.actor(inputs), rtol=0., atol=0.)
            start = settings['evaluation_seed_start'] if diagnostic_seed_start is None else diagnostic_seed_start
            seeds = range(start, start + count)
            # Also evaluate a fresh actor with the same target seed as a comparison.
            training_rng = _capture_rng_state()
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            fresh_agent = PPOAgent(target_env.observation_space.shape[0],
                                   target_env.action_space.shape[0], target_config)
            fresh_metrics = evaluate(fresh_agent, target_env, seeds)
            transferred_metrics = evaluate(target_agent, target_env, seeds)
            _restore_rng_state(training_rng)
            report.update(
                format_version=1, critic_seed=critic_seed, adapter=adapter_name, source_checkpoint=str(source_path),
                source_sha256=hashlib.sha256(data).hexdigest(),
                source_environment_steps=state['environment_steps'],
                source_config=source_config, target_config=target_config,
                parent_transfer=state.get('transfer_provenance'),
                evaluation=dict(seed_start=seeds.start, episodes=count,
                                fresh_policy=fresh_metrics, transferred_policy=transferred_metrics),
                reset_state=['critic', 'optimizer', 'rollout_buffer', 'training_rng',
                             'environment_steps', 'update_count', 'early_stopping_streak'],
            )
            output_dir.mkdir(parents=True, exist_ok=False)
            (output_dir / 'config.json').write_text(json.dumps(target_config, indent=2) + '\n')
            (output_dir / 'transfer.json').write_text(json.dumps(report, indent=2) + '\n')
            checkpoint = output_dir / 'initialized.pt'
            save_checkpoint(checkpoint, target_agent, target_config, environment_steps=0,
                            update_count=0, best_success_rate=transferred_metrics['success_rate'],
                            best_score_difference=transferred_metrics.get('mean_score_difference', -float('inf')),
                            transfer_provenance=report)
            return checkpoint
    finally:
        _restore_rng_state(caller_rng)


def main(argv=None):
    """Parse the command line, write the transferred checkpoint and print next steps."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='trusted source .pt checkpoint')
    parser.add_argument('--target-config', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True, help='new directory; never overwritten')
    parser.add_argument('--learning-rate', type=float, help='override the target learning rate')
    parser.add_argument('--evaluation-episodes', type=int,
                        help='override baseline and subsequent training evaluation episode count')
    parser.add_argument('--reset-exploration', action='store_true', help='reset log_std instead of copying it')
    parser.add_argument('--critic-seed', type=int)
    parser.add_argument('--diagnostic-seed-start', type=int)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.target_config)
        if args.learning_rate is not None:  # optional learning-rate override
            config['ppo']['learning_rate'] = args.learning_rate
        checkpoint = transfer_checkpoint(args.source, config, args.output_dir,
                                         reset_exploration=args.reset_exploration,
                                         evaluation_episodes=args.evaluation_episodes, critic_seed=args.critic_seed,
                                         diagnostic_seed_start=args.diagnostic_seed_start)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.error(str(exc))
    report = json.loads((checkpoint.parent / 'transfer.json').read_text())
    print(f'Initialized checkpoint: {checkpoint}\nTransfer report: {checkpoint.parent / "transfer.json"}')
    print(json.dumps(report['evaluation'], indent=2))
    import shlex
    print('Start a fresh training run:\n' + shlex.join([
        'python', '-m', 'decision_making.rl.train_ppo', '--config', str(checkpoint.parent / 'config.json'),
        '--resume', str(checkpoint)]))


# Run as a script.
if __name__ == '__main__':
    main()

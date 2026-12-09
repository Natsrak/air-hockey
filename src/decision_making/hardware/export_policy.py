# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Export a trusted project checkpoint to a NumPy-only hardware artifact."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import numpy as np


def export(checkpoint_path, output_path):
    """Convert a PPO checkpoint's actor to a NumPy .npz and verify output parity."""
    import torch
    from decision_making.rl.networks import ActorCritic
    from decision_making.rl.train_ppo import make_env, _resolve_config
    from decision_making.hardware.policy import Policy, XY_GOAL_INTERFACES
    source = Path(checkpoint_path).read_bytes()
    checkpoint = torch.load(io.BytesIO(source), map_location='cpu', weights_only=False)
    from decision_making.rl.train_ppo import require_approved_initialization
    require_approved_initialization(checkpoint)
    config = _resolve_config(checkpoint['config'], checkpoint=True)
    kw = config['environment_kwargs']
    version = config['interface_version']
    environment = config['environment']
    xy_goal = (version == 4 and environment + '_v4' in XY_GOAL_INTERFACES
               and kw.get('action_mode', 'xy') == 'xy'
               and config.get('observation_schema', 'goal_v1') == 'goal_v1')
    patricks_xy = (environment == 'patricks_env' and version == 3
                   and kw['defense_mode'] == 'learned')
    supported = xy_goal or patricks_xy or (version in (3, 5, 6)
                            and environment in ('interception_1d', 'interception_2d', 'return_2d', 'match_2d'))
    # Only single-shot or goal-aware XY environments can be exported
    if (checkpoint.get('format_version') != 1 or not supported or kw.get('continuous', False)
            or any(kw.get('initial_recovery_seconds', [0, 0]))):
        raise ValueError('Unsupported checkpoint for single-shot policy export or goal-aware XY export')
    env = make_env(config)
    try:
        action_size = env.action_space.shape[0]
        observation_size = env.observation_space.shape[0]
        # Environment sizes must match a supported hardware schema
        if (observation_size not in (8, 12, 16) or env.action_space.shape != (action_size,)
                or (xy_goal and (observation_size, action_size) != (12, 2))
                or (patricks_xy and (observation_size, action_size) != (8, 2))):
            raise ValueError('Unexpected environment interface')
        suffix = {3: '_v3', 4: '_v4', 5: '_velocity_v5', 6: '_velocity_time_v6'}
        # Learned Patrick policies share the existing eight-sensor XY wire format.
        interface = 'interception_2d_v3' if patricks_xy else environment + suffix[version]
        meta = dict(format_version=1, interface=interface,
                    observation_size=observation_size, action_size=action_size,
                    observation_schema=config.get('observation_schema', 'goal_v1' if observation_size == 12 else 'sensor_v1'),
                    source_sha256=hashlib.sha256(source).hexdigest(),
                    source_checkpoint=str(checkpoint_path),
                    training_steps=checkpoint['environment_steps'],
                    best_success_rate=checkpoint['best_success_rate'],
                    hidden_sizes=config['network']['hidden_sizes'],
                    defense_y=getattr(env, 'defense_y', .207645), episode_seconds=env.episode_seconds,
                    control_period=env.dt*env.frame_skip, **vars(env.limits))
        if patricks_xy:  # record the original training environment
            meta.update(training_environment=environment, defense_mode=kw['defense_mode'])
        if checkpoint.get('transfer_provenance') is not None:  # fine-tuned from another policy
            meta['initialization_provenance'] = checkpoint['transfer_provenance']
        if config['interface_version'] == 6:  # timed actions need their range
            meta['arrival_time_range_s'] = env.arrival_time_range_s
        # 2D policies record the Y range and contact radius
        if action_size >= 2:
            meta.update(y_min=float(env.bounds[1, 0]), y_max=float(env.bounds[1, 1]),
                        contact_radius=float(getattr(env, 'contact_radius', .066)))
        observations = []
        network = ActorCritic(observation_size, action_size, tuple(meta['hidden_sizes']))
        network.load_state_dict(checkpoint['agent']['network'])
        network.eval()
        # Record parity-test observations from 10 seeded episodes
        for seed in range(10):
            obs, _ = env.reset(seed=seed)
            # Up to 150 policy steps per episode
            for _ in range(150):
                observations.append(obs)
                with torch.no_grad():
                    action = torch.tanh(network.actor(torch.tensor(obs))).numpy()
                obs, _, done, truncated, _ = env.step(action)
                if done or truncated:  # episode over
                    break
        arrays = {'metadata': np.array(json.dumps(meta))}
        # Linear layers sit at every other index (activations between)
        for i, layer in enumerate(network.actor[::2]):
            arrays['w'+str(i)] = layer.weight.detach().numpy()
            arrays['b'+str(i)] = layer.bias.detach().numpy()
        # Verify before writing the requested output; never silently replace it.
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)/'policy.npz'
            np.savez(str(temporary), **arrays)
            policy = Policy(temporary)
            with torch.no_grad():
                # Hardware and PPOAgent.predict process one observation at a
                # time. Batched GEMM can use different float32 accumulation and
                # spuriously fail parity for deeper actors near the tolerance.
                expected = np.array([torch.tanh(network.actor(torch.tensor(obs))).numpy()
                                     for obs in observations])
            import time
            inference_started = time.perf_counter()
            actual = np.array([policy.predict(obs) for obs in observations]).reshape(-1, action_size)
            mean_inference_ms = (time.perf_counter()-inference_started)*1000/len(observations)
            error = float(np.max(np.abs(actual-expected)))
            if error > 2e-6:  # NumPy must reproduce PyTorch's actions
                raise ValueError('NumPy/PyTorch mismatch: '+str(error))
            output = Path(output_path)
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open('xb') as stream:
                stream.write(temporary.read_bytes())
        return dict(output=str(output), observations_checked=len(observations),
                    maximum_action_error=error, mean_numpy_inference_ms=mean_inference_ms, **meta)
    finally:
        env.close()


def main():
    """Export a checkpoint from the command line and print the summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.checkpoint, args.output), indent=2))


if __name__ == '__main__':  # run as a script
    main()

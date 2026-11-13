"""Watch a saved PPO policy in the environment recorded in its checkpoint.

macOS: .venv/bin/mjpython -m decision_making.visualization.view_policy RUN_OR_PT
Use --list to discover runs; --headless checks playback without a window.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
import time

# Support both `-m decision_making.visualization.view_policy` and a script path.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from decision_making.rl.evaluate import load_agent
from decision_making.rl.train_ppo import RUNS_ROOT, make_env


def resolve_checkpoint(path: Path, selection: str = 'best') -> Path:
    """Accept a checkpoint, run directory, or its checkpoints directory."""
    path = path.expanduser().resolve()
    if path.is_file():
        return path
    folder = path / 'checkpoints' if (path / 'checkpoints').is_dir() else path
    selected = folder / f'{selection}.pt'
    if selected.is_file():
        return selected
    raise FileNotFoundError(f'No {selection}.pt at {folder}; pass an existing .pt file '
                            'or choose --checkpoint latest if best is not saved yet.')


def list_runs(root: Path) -> None:
    """Read configs only, without loading every policy or optimizer."""
    found = False
    for path in sorted(root.expanduser().glob('*/config.json')):
        try:
            config = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            print(f'Skipping {path}: {exc}', file=sys.stderr)
            continue
        found = True
        kwargs = config.get('environment_kwargs', {})
        checkpoints = path.parent / 'checkpoints'
        available = ', '.join(name for name in ('best', 'latest')
                              if (checkpoints / f'{name}.pt').is_file()) or 'no best/latest yet'
        print(f"{path.parent}\n  {config.get('environment')} | seed={config.get('seed')} | "
              f"continuous={kwargs.get('continuous', False)} | "
              f"shots={kwargs.get('shot_mixture') or 'direct'} | {available}")
    if not found:
        print(f'No runs found in {root}')


def status_text(environment, episode, seed, total, info, paused=False):
    lines = [f'{environment} | episode {episode} | seed {seed}',
             f"time {info['state']['time']:.2f}s | reward {total:+.2f}",
             f"shot {info.get('shot', {}).get('shot_type', '?')} | "
             f"mode {info.get('controller_mode', '?')} | outcome {info.get('outcome') or '-'}"]
    if 'successful_return' in info:
        lines.append(f"contact {info['contacted']} | return {info['successful_return']} | "
                     f"goals {info['goals_scored']} | conceded {info['goals_conceded']}")
    else:
        lines.append(f"shot counts {info.get('shot_counts', {})}")
    lines.append(('PAUSED | ' if paused else '') + 'P pause | N next | R replay seed | Q quit')
    return '\n'.join(lines)


def play(agent, env, environment, *, viewer=None, episodes=5, seed_start=10000,
         speed=1., hold_seconds=.75, commands=None):
    """Run identical deterministic policy steps with or without a viewer."""
    commands = commands if commands is not None else SimpleQueue()
    episode, seed = 1, seed_start
    obs, info = env.reset(seed=seed)
    total, paused, finished = 0., False, False
    hold_until = 0.
    summaries = []
    while viewer is None or viewer.is_running():
        started = time.monotonic()
        reset_kind = None
        try:
            while True:
                key = commands.get_nowait()
                if key == ord('Q'):
                    return summaries
                if key == ord('P'):
                    paused = not paused
                if key in (ord('N'), ord('R')):
                    reset_kind = key
        except Empty:
            pass
        if reset_kind is not None or (finished and not paused and started >= hold_until):
            if reset_kind != ord('R'):
                if episodes and episode >= episodes:
                    break
                episode, seed = episode + 1, seed + 1
            obs, info = env.reset(seed=seed)
            total, finished = 0., False
        sim_before = env.physics.data.time
        if not paused and not finished:
            obs, reward, terminated, truncated, info = env.step(agent.predict(obs))
            total += float(reward)
            finished = terminated or truncated
            if finished:
                summary = status_text(environment, episode, seed, total, info)
                print(summary.rsplit('\n', 1)[0], flush=True)
                summaries.append({'seed': seed, 'reward': total, 'info': info})
                hold_until = time.monotonic() + (hold_seconds if viewer else 0.)
        if viewer is not None:
            if hasattr(viewer, 'set_texts'):
                viewer.set_texts((None, None, status_text(
                    environment, episode, seed, total, info, paused), ''))
            viewer.sync()
            # Preserve the checkpoint's frame_skip and controller dynamics.
            duration = max(0., float(env.physics.data.time)-sim_before) / speed
            if paused or finished:
                duration = max(duration, 1/60)
            time.sleep(max(0., duration-(time.monotonic()-started)))
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', nargs='?', type=Path, help='checkpoint .pt, run, or checkpoints directory')
    parser.add_argument('--list', action='store_true', help='list available runs and saved configs')
    parser.add_argument('--runs-root', type=Path, default=RUNS_ROOT)
    parser.add_argument('--checkpoint', choices=('best', 'latest'), default='best')
    parser.add_argument('--device', default='cpu', help='inference device; CPU by default')
    parser.add_argument('--episodes', type=int, default=5, help='episodes to watch; 0 loops until closed')
    parser.add_argument('--seed-start', type=int, default=10000)
    parser.add_argument('--speed', type=float, default=1., help='playback speed, e.g. 0.25 or 2')
    parser.add_argument('--hold-seconds', type=float, default=.75, help='hold each final state before resetting')
    parser.add_argument('--headless', action='store_true', help='run without rendering or real-time delays')
    args = parser.parse_args(argv)
    if args.episodes < 0 or args.seed_start < 0:
        parser.error('episodes and seed-start must be nonnegative')
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error('speed must be finite and positive')
    if not math.isfinite(args.hold_seconds) or args.hold_seconds < 0:
        parser.error('hold-seconds must be finite and nonnegative')
    if args.list:
        list_runs(args.runs_root)
        if args.path is None:
            return
    if args.path is None:
        parser.error('provide a checkpoint/run path, or --list')
    if args.headless and args.episodes == 0:
        parser.error('headless playback requires a finite episode count')
    try:
        checkpoint = resolve_checkpoint(args.path, args.checkpoint)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    agent, config = load_agent(checkpoint, device=args.device)
    env = make_env(config)
    print(f"Loaded {checkpoint}\nEnvironment: {config['environment']} | "
          f"observations: {env.observation_space.shape[0]} | actions: {env.action_space.shape[0]}",
          flush=True)
    kwargs = dict(episodes=args.episodes, seed_start=args.seed_start, speed=args.speed,
                  hold_seconds=args.hold_seconds)
    try:
        if args.headless:
            play(agent, env, config['environment'], **kwargs)
        else:
            import mujoco.viewer
            commands = SimpleQueue()
            # macOS requires this entry point to be launched with mjpython.
            with mujoco.viewer.launch_passive(env.physics.model, env.physics.data,
                                              key_callback=commands.put) as viewer:
                with viewer.lock():
                    viewer.cam.lookat[:] = env.physics.model.geom('table').pos
                    viewer.cam.distance = 1.8
                    viewer.cam.azimuth = 90
                    viewer.cam.elevation = -90
                play(agent, env, config['environment'], viewer=viewer, commands=commands, **kwargs)
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == '__main__':
    main()

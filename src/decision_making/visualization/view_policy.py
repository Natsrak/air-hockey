# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Watch a saved PPO policy in the environment recorded in its checkpoint.

macOS: .venv/bin/mjpython -m decision_making.visualization.view_policy RUN_OR_PT
Use --list to discover runs; --headless checks playback without a window.
Use --interactive to grab and throw the puck in a continuous session.
Use --interactive_mallet, --self_play, or --self_play_opponent for a two-mallet table.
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


def shot_options(args, env, environment):
    """Resolve CLI shot controls into validated environment reset options."""
    explicit = args.puck_position is not None or args.puck_velocity is not None
    rail_parameters = any(value is not None for value in
                          (args.rail_gap, args.launch_y, args.shot_speed))
    custom = args.rail is not None or explicit or args.mallet_x is not None or rail_parameters
    if not custom:
        return None
    if environment != 'interception_1d' or env.continuous:
        raise ValueError('Custom shots require a single-shot interception_1d checkpoint')
    if args.rail and explicit:
        raise ValueError('--rail cannot be combined with --puck-position or --puck-velocity')
    if rail_parameters and not args.rail:
        raise ValueError('--rail-gap, --launch-y and --shot-speed require --rail')
    if explicit and (args.puck_position is None or args.puck_velocity is None):
        raise ValueError('Provide both --puck-position and --puck-velocity')
    options = {'mallet_x': args.mallet_x if args.mallet_x is not None else
               (env.limits.x_min + env.limits.x_max) / 2}
    if args.rail:
        gap = .005 if args.rail_gap is None else args.rail_gap
        launch_y = .65 if args.launch_y is None else args.launch_y
        speed = .5 if args.shot_speed is None else args.shot_speed
        if not math.isfinite(gap) or gap <= 0:
            raise ValueError('--rail-gap must be finite and positive')
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError('--shot-speed must be finite and positive')
        table = env.physics.model.geom('table')
        radius = float(env.physics.model.geom_size[env.puck_geom, 0])
        left, right = table.pos[0] - table.size[0], table.pos[0] + table.size[0]
        if gap >= (right - left) / 2 - radius:
            raise ValueError('--rail-gap must place the puck on the selected half of the table')
        x = left + radius + gap if args.rail == 'left' else right - radius - gap
        options.update(puck_position=(float(x), launch_y), puck_velocity=(0., -speed))
    elif explicit:
        options.update(puck_position=tuple(args.puck_position),
                       puck_velocity=tuple(args.puck_velocity))
    # Reuse the environment's position, velocity and motion-limit validation.
    env.reset(seed=args.seed_start, options=options)
    return options


def status_text(environment, episode, seed, total, info, paused=False, launch=None):
    lines = [f'{environment} | episode {episode} | seed {seed}',
             f"time {info['state']['time']:.2f}s | reward {total:+.2f}",
             f"shot {info.get('shot', {}).get('shot_type', '?')} | "
             f"mode {info.get('controller_mode', '?')} | outcome {info.get('outcome') or '-'}"]
    if 'elapsed_seconds' in info:
        lines.append(f"match {info['elapsed_seconds']:.2f}s | score {info['score']} | server {info['server']}")
    if 'successful_return' in info:
        lines.append(f"contact {info['contacted']} | return {info['successful_return']} | "
                     f"goals {info['goals_scored']} | conceded {info['goals_conceded']}")
    else:
        lines.append(f"shot counts {info.get('shot_counts', {})}")
    if launch is not None:
        lines.append(f"launch position {launch['puck_position']} m | "
                     f"velocity {launch['puck_velocity']} m/s | mallet x {launch['mallet_x']:.4f} m")
    lines.append(('PAUSED | ' if paused else '') + 'P pause | N next | R replay seed | Q quit')
    return '\n'.join(lines)


def play(agent, env, environment, *, viewer=None, episodes=5, seed_start=10000,
         speed=1., hold_seconds=.75, commands=None, reset_options=None, scripted=False):
    """Run identical deterministic policy steps with or without a viewer."""
    commands = commands if commands is not None else SimpleQueue()
    episode, seed = 1, seed_start
    def reset(seed):
        obs, info = env.reset(seed=seed, options=reset_options)
        launch = None
        if scripted:
            info = dict(info, state={'time': 0.}, shot={'shot_type': info['shot']},
                        controller_mode='scripted rally')
        elif reset_options is not None:
            state = info['state']
            launch = dict(puck_position=(state['puck_x'], state['puck_y']),
                          puck_velocity=(state['puck_vx'], state['puck_vy']),
                          mallet_x=state['mallet_x'])
        return obs, info, launch

    obs, info, launch = reset(seed)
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
            obs, info, launch = reset(seed)
            total, finished = 0., False
        sim_before = env.physics.data.time
        if not paused and not finished:
            obs, reward, terminated, truncated, step_info = env.step(agent.predict(obs))
            if scripted:
                info = dict(step_info, state={'time': float(env.physics.data.time)},
                            shot=info['shot'], controller_mode=env.script.mode)
            else:
                info = step_info
            total += float(reward)
            finished = terminated or truncated
            if finished:
                summary = status_text(environment, episode, seed, total, info, launch=launch)
                print(summary.rsplit('\n', 1)[0], flush=True)
                summaries.append({'seed': seed, 'reward': total, 'info': info})
                hold_until = time.monotonic() + (hold_seconds if viewer else 0.)
        if viewer is not None:
            if hasattr(viewer, 'set_texts'):
                viewer.set_texts((None, None, status_text(
                    environment, episode, seed, total, info, paused, launch), ''))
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
    display_mode = parser.add_mutually_exclusive_group()
    display_mode.add_argument('--headless', action='store_true', help='run without rendering or real-time delays')
    display_mode.add_argument('--interactive', action='store_true', help='grab and throw the puck with the pointer')
    display_mode.add_argument('--interactive_mallet', action='store_true',
                              help='grab and throw the opponent mallet or switch to the puck with M')
    display_mode.add_argument('--self_play', action='store_true',
                              help='play two frozen policies in continuous rallies')
    display_mode.add_argument('--self_play_opponent', type=Path, nargs=2,
                              metavar=('MODEL_A', 'MODEL_B'),
                              help='play two explicit checkpoints or runs against each other')
    parser.add_argument('--campaign5-feed', choices=('banks', 'defense'),
                        help='preview Campaign 5 fixed-feed starts, paused at launch')
    parser.add_argument('--campaign5-play-out', action='store_true',
                        help='continue Campaign 5 feeds after contact to see actual goals')
    parser.add_argument('--opponent', type=Path,
                        help='second checkpoint or run for --self_play (defaults to the first)')
    parser.add_argument('--self-play-rules', choices=('campaign3.2', 'campaign4', 'campaign5'),
                        help='rally rules (campaign3.2 for --self_play, campaign4 for --self_play_opponent)')
    parser.add_argument('--scripted-manifest', type=Path,
                        help='play against the scripted mallet using the campaign manifest')
    parser.add_argument('--human-opponent', action='store_true',
                        help='use the calibrated force-driven human-style opponent')
    parser.add_argument('--difficulty', type=int, choices=range(1, 5),
                        help='scripted difficulty level (default: 4)')
    parser.add_argument('--scripted-shot', choices=('direct', 'left_bank', 'right_bank'),
                        help='choose a specific opening shot')
    parser.add_argument('--rail', choices=('left', 'right'), help='straight shot beside a side rail')
    parser.add_argument('--rail-gap', type=float, help='puck-edge clearance in meters (default: .005)')
    parser.add_argument('--launch-y', type=float, help='rail shot starting y in meters (default: .65)')
    parser.add_argument('--shot-speed', type=float, help='rail shot speed in m/s (default: .5)')
    parser.add_argument('--puck-position', type=float, nargs=2, metavar=('X', 'Y'))
    parser.add_argument('--puck-velocity', type=float, nargs=2, metavar=('VX', 'VY'))
    parser.add_argument('--mallet-x', type=float, help='starting mallet x in meters')
    args = parser.parse_args(argv)
    if args.episodes < 0 or args.seed_start < 0:
        parser.error('episodes and seed-start must be nonnegative')
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error('speed must be finite and positive')
    if not math.isfinite(args.hold_seconds) or args.hold_seconds < 0:
        parser.error('hold-seconds must be finite and nonnegative')
    path, opponent_path = args.path, args.opponent
    explicit_match = args.self_play_opponent is not None
    if explicit_match:
        if path is not None or opponent_path is not None:
            parser.error('--self_play_opponent takes both model paths directly')
        path, opponent_path = args.self_play_opponent
    self_play = args.self_play or explicit_match
    if args.list:
        list_runs(args.runs_root)
        if path is None:
            return
    if path is None:
        parser.error('provide a checkpoint/run path, or --list')
    if args.headless and args.episodes == 0:
        parser.error('headless playback requires a finite episode count')
    if args.opponent is not None and not args.self_play:
        parser.error('--opponent requires --self_play')
    if args.self_play_rules is not None and not self_play:
        parser.error('--self-play-rules requires --self_play or --self_play_opponent')
    if args.campaign5_feed and (self_play or args.interactive or args.interactive_mallet):
        parser.error('--campaign5-feed already provides an interactive feed viewer')
    if args.campaign5_feed and args.scripted_manifest is not None:
        parser.error('--campaign5-feed and --scripted-manifest are separate viewers')
    if args.campaign5_play_out and not args.campaign5_feed:
        parser.error('--campaign5-play-out requires --campaign5-feed')
    rules = args.self_play_rules or ('campaign4' if explicit_match else 'campaign3.2')
    interactive = args.interactive or args.interactive_mallet or self_play
    if (interactive or args.campaign5_feed) and any(value is not None for value in (
            args.rail, args.rail_gap, args.launch_y, args.shot_speed,
            args.puck_position, args.puck_velocity, args.mallet_x)):
        parser.error('Interactive modes use pointer input and do not accept launch options')
    if args.scripted_manifest is None and (args.difficulty is not None or args.scripted_shot is not None
                                            or args.human_opponent):
        parser.error('Scripted-opponent options require --scripted-manifest')
    if args.scripted_manifest is not None and (interactive or any(value is not None for value in (
            args.rail, args.rail_gap, args.launch_y, args.shot_speed,
            args.puck_position, args.puck_velocity, args.mallet_x))):
        parser.error('--scripted-manifest uses calibrated two-mallet rallies')
    try:
        checkpoint = resolve_checkpoint(path, args.checkpoint)
        opponent_checkpoint = (resolve_checkpoint(opponent_path, args.checkpoint)
                               if opponent_path is not None else checkpoint)
        if rules == 'campaign4' and opponent_path is None:
            from decision_making.rl.train_self_play import parent_path
            opponent_checkpoint = parent_path(133)
        if rules == 'campaign5' and opponent_path is None:
            from decision_making.rl.train_campaign5 import STARTER
            opponent_checkpoint = STARTER
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    agent, config = load_agent(checkpoint, device=args.device)
    environment = config['environment']
    if args.campaign5_feed:
        from decision_making.rl.campaign5_env import Campaign5FeedEnv
        env = Campaign5FeedEnv(config, specialist=args.campaign5_feed == 'defense',
                               play_out=args.campaign5_play_out, show_contact_shaping=True)
    elif args.scripted_manifest:
        from decision_making.rl.scripted_curriculum import campaign_environment
        try:
            manifest = json.loads(args.scripted_manifest.read_text())
            opponent = manifest.get('spec', {}).get('opponent', 'gantry')
            if opponent == 'aggressive_human':
                catalog = manifest['catalogs']['held_out']
            elif args.human_opponent:
                opponent, catalog = 'human', manifest['human_catalog']
            else:
                catalog = manifest['catalogs']['held_out']
            phase = (args.difficulty or 4) - 1
            if args.scripted_shot is not None and args.scripted_shot not in catalog[phase]:
                parser.error('The selected shot is unavailable at this difficulty')
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            parser.error(f'Could not read scripted campaign catalog: {exc}')
        env = campaign_environment(agent, config, dict(manifest.get('spec', {}), opponent=opponent), catalog)
        env.set_phase(phase)
        environment = f'Scripted {opponent} opponent | difficulty {phase + 1}'
    else:
        env = make_env(config)
    print(f"Loaded {checkpoint}\nEnvironment: {environment} | "
          f"observations: {env.observation_space.shape[0]} | actions: {env.action_space.shape[0]}",
          flush=True)
    kwargs = dict(episodes=args.episodes, seed_start=args.seed_start, speed=args.speed,
                  hold_seconds=args.hold_seconds)
    opponent_env = None
    try:
        if args.campaign5_feed:
            if args.headless:
                play(agent, env, f'campaign5-{args.campaign5_feed}', reset_options={}, **kwargs)
            else:
                from decision_making.visualization.interactive_puck import run_interactive
                run_interactive(agent, env, seed=args.seed_start, speed=args.speed, campaign5_feed=True)
            return
        if interactive:
            from decision_making.visualization.interactive_puck import run_interactive
            opponent_agent = None
            if self_play:
                opponent_agent, opponent_config = agent, config
                if opponent_checkpoint != checkpoint:
                    opponent_agent, opponent_config = load_agent(opponent_checkpoint, device=args.device)
                opponent_env = make_env(opponent_config)
                print(f'Opponent: {opponent_checkpoint}', flush=True)
            try:
                run_interactive(agent, env, seed=args.seed_start, speed=args.speed,
                                interactive_mallet=args.interactive_mallet,
                                opponent_agent=opponent_agent, opponent_env=opponent_env,
                                campaign4=rules == 'campaign4', campaign5=rules == 'campaign5')
            except ValueError as exc:
                parser.error(str(exc))
            return
        try:
            if args.scripted_manifest:
                # A passive MuJoCo viewer binds one model/data pair when opened.
                kwargs.update(scripted=True, reset_options=dict(learner_far=False, shot=args.scripted_shot))
                env.reset(seed=args.seed_start, options=kwargs['reset_options'])
            else:
                kwargs['reset_options'] = shot_options(args, env, environment)
        except ValueError as exc:
            parser.error(str(exc))
        if args.headless:
            play(agent, env, environment, **kwargs)
        else:
            import mujoco.viewer
            commands = SimpleQueue()
            # macOS requires this entry point to be launched with mjpython.
            with mujoco.viewer.launch_passive(env.physics.model, env.physics.data,
                                              key_callback=commands.put) as viewer:
                from decision_making.visualization.theme import style_passive_viewer
                style_passive_viewer(viewer, env.physics.model)
                play(agent, env, environment, viewer=viewer, commands=commands, **kwargs)
    except KeyboardInterrupt:
        pass
    finally:
        if opponent_env is not None:
            opponent_env.close()
        env.close()


if __name__ == '__main__':
    main()

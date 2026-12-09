# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Check Duke runtime parity, planar separation, restitution and contact replay."""
import argparse
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
import platform

from decision_making.cluster.experiments import checksum, read, write
from decision_making.physics.air_hockey_physics import AirHockeyPhysics
from decision_making.rl.evaluate import load_agent
from decision_making.rl.train_ppo import make_env


def runtime():
    """Return the Python and key package versions of this runtime."""
    return dict(python=platform.python_version(), versions={
        package: version(package) for package in ('numpy', 'torch', 'gymnasium', 'mujoco')
    })


def collision_checks():
    """Check that puck-mallet contacts stay planar, separate, and bounce at about 0.4 restitution."""
    separation = []
    with closing(AirHockeyPhysics(two_mallets=True)) as physics:
        puck = physics.model.geom('puck_geom')
        # Test both the robot's mallet and the opponent's
        for name, y, direction in [('mallet', .20, 1.), ('opponent', 1.158, -1.)]:
            paddle = physics.model.geom(name + '_geom')
            radius = float(puck.size[0] + paddle.size[0])
            # Start the puck slightly overlapping the mallet by each amount
            for overlap in (.0005, .002, .005):
                physics.reset(puck_position=(.3282, y + direction * (radius - overlap)))
                normals = [abs(float(c.frame[2])) for c in physics.data.contact
                           if {c.geom1, c.geom2} == {puck.id, paddle.id} and c.dist < 0.]
                if not normals or max(normals) >= .05:  # contact normal must lie in the table plane
                    raise ValueError(f'Nonplanar contact for {name} at {overlap} m: {normals}')
                state = physics.step(n_steps=50)
                clearance = direction * (state['puck_y'] - state[name + '_y']) - radius
                if clearance <= 0:  # still overlapping after 50 steps
                    raise ValueError(f'Puck failed to separate from {name} at {overlap} m')
                separation.append(dict(paddle=name, overlap_m=overlap, clearance_m=clearance,
                                       max_absolute_normal_z=max(normals)))
    restitution = []
    with closing(AirHockeyPhysics()) as physics:
        radius = sum(float(physics.model.geom(name).size[0])
                     for name in ('puck_geom', 'mallet_geom'))
        # Fire the puck at the mallet at several speeds
        for speed in (.25, .5, 1., 2.):
            # Vary where within a timestep the impact happens
            for phase in (.07, .33, .74, .95):
                gap = speed * physics.model.opt.timestep * (10 + phase)
                physics.reset(puck_position=(.3282, .2 + radius + gap), puck_velocity=(0., -speed))
                # Step until the puck rebounds (moves away from the mallet)
                for _ in range(55):
                    state = physics.step()
                    relative_speed = state['puck_vy'] - state['mallet_vy']
                    if relative_speed > 0:
                        break
                ratio = relative_speed / speed
                if not .35 < ratio < .45:  # restitution must be near 0.4
                    raise ValueError(f'Out-of-range restitution {ratio} at {speed} m/s, phase {phase}')
                restitution.append(dict(speed_m_s=speed, phase=phase, ratio=ratio))
    return dict(separation=separation, restitution=restitution)


def replay(original_root, seeded_openings):
    """Replay the original test actor for 30 episodes and count long or vertical contacts."""
    test = read(original_root / 'test/collected.json')
    actor = next(c for c in test['candidates'] if c['id'] == 'return-confirm:21')
    checkpoint = Path(actor['checkpoint'])
    if checksum(checkpoint) != actor['checkpoint_sha256']:  # checkpoint must be unchanged
        raise ValueError(f'Original actor checksum mismatch for {checkpoint}')
    config = read(original_root / 'test/tasks.json')['tasks'][0]['config']
    agent, _ = load_agent(checkpoint)
    schedule = test['suite'][:30]
    # The first 30 suite entries must be the frozen diagnostic seeds
    if [row['seed'] for row in schedule] != list(range(94_020_000, 94_020_030)):
        raise ValueError('Unexpected frozen diagnostic seeds')
    episodes = []
    with closing(make_env(config)) as env:
        physics = env.physics
        puck_pair = {physics.model.geom(name).id for name in ('puck_geom', 'mallet_geom')}
        dt = float(physics.model.opt.timestep)
        step = physics.step

        def observe_step(*args, **kwargs):
            """Step physics while tracking contact streaks and near-vertical normals."""
            nonlocal streak, longest, vertical
            state = step(*args, **kwargs)
            contacts = [contact for contact in physics.data.contact
                        if {contact.geom1, contact.geom2} == puck_pair]
            # Extend the contact streak, or reset it when contact ends
            if contacts:
                streak += 1
                longest = max(longest, streak)
                vertical += int(any(abs(contact.frame[2]) >= .95 for contact in contacts))
            else:
                streak = 0
            return state

        # One episode per scheduled opening, with the step hook installed
        for opening in schedule:
            options = None if seeded_openings else {'shot_type': opening['shot_type']}
            observation, _ = env.reset(seed=opening['seed'], options=options)
            streak = longest = vertical = 0
            physics.step = observe_step
            # Run the policy until the episode ends
            while True:
                observation, _, terminated, truncated, _ = env.step(agent.predict(observation))
                if terminated or truncated:  # episode over
                    break
            physics.step = step
            episodes.append(dict(seed=opening['seed'], shot_type=env.shot_metadata['shot_type'],
                                 near_vertical_steps=vertical, max_contact_steps=longest,
                                 max_contact_seconds=longest * dt, outcome=env.outcome))
    return dict(checkpoint=str(checkpoint), checkpoint_sha256=actor['checkpoint_sha256'],
                xml_sha256=checksum(Path('decision_making/physics/air_hockey.xml')),
                threshold_absolute_normal_z=.95, timestep_seconds=dt,
                opening_schedule='seeded reset' if seeded_openings else 'frozen held-out feed types',
                near_vertical_steps=sum(row['near_vertical_steps'] for row in episodes),
                episodes_with_contact_100ms=sum(row['max_contact_seconds'] >= .1 for row in episodes),
                goals_scored=sum(row['outcome'] == 'goal_scored' for row in episodes),
                goals_conceded=sum(row['outcome'] == 'goal_conceded' for row in episodes),
                episodes=episodes)


def main():
    """Verify runtime parity with the original runs, then run checks or replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('checks', 'replay'))
    parser.add_argument('original_root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seeded-openings', action='store_true')
    args = parser.parse_args()
    current = runtime()
    original = list((args.original_root / 'return-confirm').glob(
        'task_*/attempt_*/training/runs/*/metadata.json'))
    # All 84 original runs must have used the same package versions
    if len(original) != 84 or any(
        {key: read(path)[key] for key in current} != current for path in original
    ):
        raise ValueError(f'Runtime mismatch against {len(original)} original runs: {current}')
    result = collision_checks() if args.mode == 'checks' else replay(args.original_root, args.seeded_openings)
    write(args.output, dict(runtime=current, original_runtime_records=len(original), **result))


if __name__ == '__main__':  # run as a script
    main()

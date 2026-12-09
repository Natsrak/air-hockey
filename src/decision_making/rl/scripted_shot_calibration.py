# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Calibrate physical strokes and build disjoint, physics-verified shot suites."""

from dataclasses import replace

import mujoco
import numpy as np

from .scripted_curriculum import Stroke, heading


# Controller limits are simulator inputs; measured puck speeds are outputs.
DIRECT_PROFILES = (
    Stroke(.35, 5., .05), Stroke(.7, 9., .10),
    Stroke(1.4, 16., .14), Stroke(4., 50., .20),
)
BANK_PROFILES = (
    Stroke(2.5, 25., .18), Stroke(4., 50., .20),
    Stroke(5.5, 75., .20), Stroke(7., 100., .20),
)
SPLITS = ('train', 'development', 'held_out')


def simulate_opening(env, rng, options, *, feed=None):
    """Forecast the opening with the same table and the defender collision disabled."""
    # A feed launches the puck directly instead of via a stroke.
    if feed is not None:
        options = dict(options, feed=feed)
    env.reset(seed=int(rng.integers(2**32)), options=dict(options, defender=False))
    physics, flight = env.physics, env.flight
    puck = physics.data.body('puck')
    dt = env.table.dt
    goal = 'robot' if env.script.side.opposite else 'opponent'
    launch = env.first_shot_speed
    hit = False
    shot = options['shot']
    rail_contacts = options.get('rail_contacts', 1)
    rail_target = options.get('rail_target', False)
    last_time = 0.
    # Simulate up to 6 s: the stroke, then the puck's flight.
    for tick in range(round(6. / dt)):
        # Before launch: run the stroke until the puck leaves the mallet.
        if launch is None:
            env.table.step(score_goal=False, **{env.action_name: np.zeros(2)})
            contact = any(
                pair.dist <= 0. and {pair.geom1, pair.geom2} == {env.puck_geom, env.script_geom}
                for pair in physics.data.contact
            )
            # Contact, then separation sets the launch; give up after 1.5 s.
            if contact:
                hit = True
            elif hit:
                launch = float(np.linalg.norm(puck.cvel[3:5]))
                last_time = tick * dt
            elif tick * dt > 1.5:
                break
        else:
            # Continue the commanded follow-through, then stop issuing commands.
            # The mallet remains collidable throughout a physical forecast.
            target = env.script.advance(dt) if feed is None else None
            if target is not None:  # Stroke still has follow-through.
                actor = 'mallet' if env.controller.side.opposite else 'opponent'
                for axis, value in zip(('x', 'y'), target):  # Set x and y actuator targets.
                    physics.data.actuator(f'{actor}_{axis}_target').ctrl[0] = value
            mujoco.mj_step(physics.model, physics.data)

        # No flight to track until the puck is launched.
        if launch is None:
            continue
        flight.step(puck.xpos[:2], puck.cvel[3:5])
        x, y = env.script.side.position(puck.xpos[:2])
        velocity = env.script.side.velocity(puck.cvel[3:5])
        matched = (len(flight.hits) == rail_contacts and
                   flight.matches(shot, rail_contacts=rail_contacts))
        reached_target = rail_target and matched and flight.arrival_speed is not None and (
            len(flight.rebound_speeds) >= rail_contacts)
        scored = physics.check_goal() == goal and flight.matches(shot, rail_contacts=rail_contacts)
        # Success: report launch, arrival and bounce measurements.
        if scored or reached_target:
            result = dict(launch_speed=launch, arrival_speed=flight.arrival_speed,
                          crossing_x=float(x), first_bounce_y=flight.hits[0][1] if flight.hits else None)
            # Add bounce details unless an early bank is required.
            if not flight.require_early_bank:
                result.update(first_bounce_speed=flight.rebound_speeds[0] if flight.rebound_speeds else None,
                              last_bounce_y=flight.hits[-1][1] if flight.hits else None,
                              rebound_speeds=list(flight.rebound_speeds), rails=list(flight.hits),
                              rail_target=rail_target)
            return result
        # Fail on wrong rails, puck coming back, or 4.5 s after launch.
        if ((flight.hits and not flight.matches(shot, rail_contacts=rail_contacts, complete=False))
                or velocity[1] <= 0. or tick * dt - last_time > 4.5):
            break
        # Puck went past the far end without scoring.
        if y > 2 * flight.midfield + .04:
            break
    return None


def target_window(env, far, region):
    """Return the goal-mouth x band for target region 0, 1 or 2."""
    physics = env.tables[far].physics
    left, right = physics.goal_puck_center_bounds('rail_end_pos' if far else 'rail_end_neg')
    width = right - left
    # Three overlapping bands cover varied targets while allowing finite simulation resolution.
    return left + width * (.25 * region), left + width * (.50 + .25 * region)


def physical_attempt(env, rng, far, shot, profile, region, *, opening=None, goal_x=None):
    """Find a stroke aim whose simulated shot scores inside the target band."""
    x, y = env.opening_position(rng, shot) if opening is None else opening
    low, high = target_window(env, far, region)
    goal_x = float(rng.uniform(low, high)) if goal_x is None else goal_x
    # Direct shots nudge the aim point; banks sweep the bank scale.
    if shot == 'direct':
        aims = ((goal_x + offset, 1.) for offset in (0., -.015, .015, -.035, .035))
    else:
        # Search feasible single-bank headings for this puck position before the rally.
        # A discrete sweep is used because rail contacts occur at physics ticks.
        scales = np.linspace(2.0, 5.6, 73)
        scales = scales[np.argsort(np.abs(scales - 3.6))]
        aims = ((goal_x, scale) for scale in scales)
    # Try aims in order until one lands in the band.
    for aim, scale in aims:
        stroke = replace(profile, bank_scale=float(scale))
        options = dict(learner_far=far, shot=shot, stroke=stroke, opening=(x, y), goal_x=aim)
        result = simulate_opening(env, rng, options)
        if result is not None and low <= result['crossing_x'] <= high:  # Scored in the band.
            return dict(opening=[x, y], goal_x=aim, stroke=stroke.as_dict(), **result)
    return None


def controlled_attempt(env, rng, far, shot, region, *, arrival_range=None, launch_range=None):
    """Find a directly fed puck launch that lands in the band at the wanted speed."""
    model = env.tables[far].physics.model
    width, length = 2 * model.geom('table').size[:2]
    radius = model.geom('puck_geom').size[0]
    low, high = target_window(env, far, region)
    # Random starting positions and speeds; more tries when arrival speed matters.
    for _ in range(72 if arrival_range else 24):
        x = rng.uniform(.10, .17)
        if shot == 'right_bank':  # Mirror the start for the right rail.
            x = width - x
        position = (float(x), float(rng.uniform(.25, .37)))
        speed = rng.uniform(*(launch_range or ((5.4, 7.6) if arrival_range else (3., 4.))))
        goal_x = rng.uniform(low, high)
        # Bank scales from the middle outward.
        for scale in (3.8, 3.4, 4.2, 3., 4.6, 2.6, 5., 5.4):
            velocity = speed * heading(position, goal_x, width, length, radius, shot, scale)
            options = dict(learner_far=far, shot=shot)
            result = simulate_opening(env, rng, options, feed=(position, velocity))
            # Accept if it lands in the band at the required arrival speed.
            if (result is not None and low <= result['crossing_x'] <= high
                    and (arrival_range is None or arrival_range[0] <= result['arrival_speed'] <= arrival_range[1])):
                return dict(shot=shot, learner_far=far, feed=[list(position), velocity.tolist()], **result)
    raise ValueError(f'Could not construct a verified {shot} feed for side {far}, region {region}')


def calibrate(env, phase, shot, rng, *, smoke=False):
    """Pick a profile that verifies on 80% of trials: fastest in phase 3, else slowest."""
    # Candidate stroke profiles depend on shot type and phase.
    if shot == 'direct' and phase == 3:
        profiles = (Stroke(2.5, 25., .18), Stroke(3., 30., .18), DIRECT_PROFILES[phase])
    elif shot == 'direct':
        profiles = (DIRECT_PROFILES[phase],)
    elif phase == 2:
        profiles = BANK_PROFILES[:2]
    else:
        profiles = BANK_PROFILES[::-1]
    attempts = 10 if smoke else 100
    seeds = rng.integers(2**32, size=attempts)
    search = []
    eligible = []
    # Test each profile on the same seeds, alternating sides and regions.
    for profile in profiles:
        rows = [physical_attempt(env, np.random.default_rng(seed), bool(i % 2), shot, profile, (i // 2) % 3)
                for i, seed in enumerate(seeds)]
        passed = [row for row in rows if row is not None]
        median = float(np.median([row['launch_speed'] for row in passed])) if passed else None
        stat = dict(profile=profile.as_dict(), attempted=attempts, passed=len(passed),
                    median_launch_speed=median,
                    median_arrival_speed=(float(np.median([row['arrival_speed'] for row in passed]))
                                          if passed else None))
        search.append(stat)
        if len(passed) >= .8 * attempts:  # Reliable enough to use.
            eligible.append((median, profile))
    # No profile was reliable enough.
    if not eligible:
        raise ValueError(f'No phase {phase} {shot} profile reached the required reliability: {search}')
    _, profile = (max(eligible, key=lambda row: row[0]) if phase == 3
                  else min(eligible, key=lambda row: row[0]))
    return profile, search


def physical_catalog(env, phase, shot, profile, rng, *, smoke=False):
    """Collect verified shots for each table side, cycling target regions."""
    accepted = {}
    # Build a shot list for the near and far sides.
    for far in (False, True):
        rows = accepted[str(int(far))] = []
        target = 3 if smoke else 24
        # Up to five tries per shot needed.
        for attempt in range(5 * target):
            row = physical_attempt(env, rng, far, shot, profile, len(rows) % 3)
            if row is not None:  # Keep verified shots.
                rows.append(row)
            if len(rows) == target:  # Enough shots for this side.
                break
        # Too many failed attempts.
        if len(rows) != target:
            raise ValueError(f'Insufficient phase {phase} {shot} shots for side {far}: {len(rows)}')
    return accepted

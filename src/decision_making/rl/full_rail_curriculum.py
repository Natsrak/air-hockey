# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Full-rail opening selection and calibration for the Task 533 campaign."""

from dataclasses import replace

import numpy as np

from .human_opponent_pilot import in_arrival_band, opening_options
from .offense_curriculum import OffenseCurriculumEnv
from .scripted_curriculum import SHOTS
from .scripted_shot_calibration import simulate_opening, target_window


OPPOSITE_BANK = {'left_bank': 'right_bank', 'right_bank': 'left_bank'}


class FullRailCurriculumEnv(OffenseCurriculumEnv):
    possession_starts = False

    def __init__(self, agent, config, catalog=None, *, training_steps=None,
                 forward_speed_cap=None, require_early_bank=False):
        """Store the early-bank requirement, then build the offense curriculum env."""
        self.require_early_bank = require_early_bank
        super().__init__(agent, config, catalog, training_steps=training_steps,
                         forward_speed_cap=forward_speed_cap)

    def spawn(self, serve_far, options):
        """Pick a cataloged full-rail opening, then spawn the rally from it."""
        options = dict(options)
        target_rail = None
        # Choose from the catalog unless the caller supplied a feed or stroke.
        if self.catalog is not None and 'feed' not in options and 'stroke' not in options:
            shot = options.get('shot')
            # Training uses a balanced, seeded schedule of shots and rail segments.
            if shot is None and self.training_steps is not None:
                # Each complete 32-episode block at each end contains eight
                # directs and three banks to each segment on each rail.
                block, index = divmod((self.episode_index - 1) // 2, 32)
                schedule_rng = np.random.default_rng([self.training_seed, self.phase, block])
                schedule = [(SHOTS[0], None)] * 8
                schedule.extend((bank, segment) for bank in SHOTS[1:] for segment in range(4)
                                for _ in range(3))
                shot, segment = schedule[schedule_rng.permutation(32)[index]]
                # Bank shots target one rail segment.
                if segment is not None:
                    options['segment'] = segment
            elif shot is None:
                shot = self.np_random.choice(SHOTS, p=self.mixtures[self.phase])
            far = self.controller.side.opposite
            pool = self.catalog[self.phase][shot][str(int(far))]
            # Restrict the pool to the requested rail segment.
            if 'segment' in options:
                pool = [row for row in pool if row['segment'] == options['segment']]
            row = pool[options['opening_index']] if 'opening_index' in options else (
                pool[int(self.np_random.integers(len(pool)))])
            target_rail = shot
            options.update(opening_options(row, far, row.get('strike_shot', shot)))
        super().spawn(serve_far, options)
        # Report the cataloged shot rather than the strike used.
        if target_rail is not None:
            self.shot = target_rail


def rail_edges(physics):
    """Return the Y boundaries of the four side-rail segments."""
    rail = physics.model.geom('rail_left_straight')
    return np.linspace(rail.pos[1] - rail.size[1], rail.pos[1] + rail.size[1], 5)


def qualifies(result, window, band, segment_bounds):
    """True if a simulated opening hits the target window, speed band and segment."""
    # The opening failed to simulate.
    if result is None:
        return False
    # Must cross inside the goal window unless it targets the rail.
    if not result.get('rail_target') and not window[0] <= result['crossing_x'] <= window[1]:
        return False
    # Arrival speed must lie in the band.
    if band is not None and not in_arrival_band(result['arrival_speed'], band):
        return False
    return segment_bounds is None or segment_bounds[0] <= result['last_bounce_y'] < segment_bounds[1]


def physical_bank(env, rng, far, shot, profile, band, bounds, region, *, rail_contacts=1,
                  rail_target=False):
    """Try a physical stroke across a bounded sample of legal starting positions."""
    model = env.tables[far].physics.model
    width, length = 2 * model.geom('table').size[:2]
    radius = float(model.geom('puck_geom').size[0])
    window = target_window(env, far, region)
    workspace = env.tables[far].robot.env.bounds
    start_cap = min(float(workspace[1, 1]) + .035, bounds[1] - .025)
    # Too little workspace depth to launch a stroke.
    if start_cap < .16:
        return None
    strike = shot if rail_contacts == 1 else OPPOSITE_BANK[shot]
    seeds = rng.integers(2**32, size=4)
    start_floor = .09 if rail_contacts == 2 else max(.09, start_cap - .22)
    # Try up to 32 sampled openings.
    for _ in range(32):
        aim_window = target_window(env, far, 1) if rail_target else window
        goal_x = float(rng.uniform(*aim_window))
        wall = radius if strike == 'left_bank' else width - radius
        # Late single banks favor bounce points near the segment's start.
        if rail_contacts == 1 and bounds[0] >= length / 2:
            bounce_y = float(bounds[0] + rng.beta(1., 2.) * (bounds[1] - bounds[0]))
        else:
            bounce_y = float(rng.uniform(*bounds))
        # Double banks start mid-table; single banks back-solve the start from the bounce.
        if rail_contacts == 2:
            y = float(rng.uniform(.14, min(start_cap, .55)))
            x = float(rng.uniform(.18, width - .18))
            lateral_before = abs(wall - x) + (width - 2 * radius) * rng.uniform(2.8, 5.0)
            slope = lateral_before / (bounce_y - y)
        else:
            slope = rng.uniform(2.8, 5.2) * abs(goal_x - wall) / (length + radius - bounce_y)
            low_y = max(.09, bounce_y - .49 / slope, start_floor - .09)
            high_y = min(start_cap, bounce_y - .055 / slope)
            # Skip samples with no legal starting depth.
            if high_y <= low_y:
                continue
            y = float(rng.uniform(low_y, high_y))
            x = float(wall + np.copysign(slope * (bounce_y - y), width / 2 - wall))
        desired_dx = np.copysign(slope * (length - y), wall - x)
        scale = (desired_dx - (wall - x)) / (wall - goal_x)
        # Skip geometry that needs a negative bank scale.
        if scale <= 0.:
            continue
        # Try the nominal bank scale, then slightly smaller and larger.
        for multiplier in (1., .85, 1.18):
            speed_factor = float(rng.uniform(.75, 1.9))
            max_speed, max_acceleration = (8.5, 145.) if bounds[0] >= length / 2 else (7., 100.)
            stroke = replace(profile, bank_scale=float(scale * multiplier),
                             speed=min(max_speed, profile.speed * speed_factor),
                             acceleration=min(max_acceleration, profile.acceleration * speed_factor ** 2))
            options = dict(learner_far=far, shot=strike, stroke=stroke, opening=(x, y),
                           goal_x=goal_x, rail_contacts=rail_contacts, rail_target=rail_target)
            results = []
            # The stroke must qualify on every seed.
            for seed in seeds:
                result = simulate_opening(env, np.random.default_rng(seed), options)
                # Abandon this stroke on the first failing seed.
                if not qualifies(result, window, band, bounds):
                    break
                results.append(result)
            # Accept a stroke that qualified on all seeds.
            if len(results) == len(seeds):
                return dict(method='physical', opening=[x, y], goal_x=goal_x,
                            strike_shot=strike, rail_contacts=rail_contacts,
                            stroke=stroke.as_dict(), **results[0])
    return None


def verified_feed(env, rng, far, shot, band, bounds):
    """Find a hand-placed feed that verifies in MuJoCo for this shot, segment and speed band."""
    physics = env.tables[far].physics
    width, length = 2 * physics.model.geom('table').size[:2]
    puck_radius = physics.model.geom('puck_geom').size[0]
    rail = physics.model.geom('rail_left_straight')
    wall = float(rail.pos[0] + rail.size[0] + puck_radius)
    window = physics.goal_puck_center_bounds('rail_end_pos' if far else 'rail_end_neg')
    options = dict(learner_far=far, shot=shot)
    target_speed = float(rng.uniform(band[0], band[1]))
    # Sample up to 1400 feeds until one verifies.
    for _ in range(1400):
        goal_x = float(rng.uniform(*window))
        # No segment: a direct shot from near the center.
        if bounds is None:
            x, y = rng.uniform((.22, .28), (.44, .36))
            velocity = np.array([goal_x - x, length - y])
            speed = target_speed
        else:
            bounce_y = float(rng.uniform(*bounds))
            # Approximate the two legs, then require the actual collision and goal
            # in MuJoCo. A range of restitution estimates covers contact angles.
            goal_distance = goal_x - wall if shot == 'left_bank' else width - wall - goal_x
            slope = rng.uniform(2.3, 6.) * goal_distance / (length - bounce_y)
            max_dx = min(width - 2 * wall - .02, (bounce_y - .055) * slope)
            # The latest banks may need a feed beyond midfield to reach the
            # rail and goal in a single bounce.
            latest_start = min(1.12, bounce_y - .035)
            min_dx = max(.022, (bounce_y - latest_start) * slope)
            # Skip a bounce point with no feasible feed distance.
            if max_dx <= min_dx:
                continue
            dx = float(rng.uniform(min_dx, max_dx))
            y = bounce_y - dx / slope
            x = wall + dx
            # Mirror to the right rail for right banks.
            if shot == 'right_bank':
                x = width - x
            velocity = np.array([-slope if shot == 'left_bank' else slope, 1.])
            # A late shot can reach the defensive line before hitting the rail.
            speed = target_speed
            if bounce_y < length - env.tables[far].robot.env.defense_y:
                speed *= np.linalg.norm(velocity) / np.linalg.norm([slope / 4., 1.])
        position = [float(x), float(y)]
        learner_home = [float(width / 2), float(length - env.tables[far].robot.env.defense_y)]
        # Do not start the puck on top of the learner's home position.
        if np.linalg.norm(np.subtract(position, learner_home)) < .09:
            continue
        direction = velocity / np.linalg.norm(velocity)
        feed = [position, (speed * direction).tolist()]
        result = simulate_opening(env, rng, options, feed=feed)
        # Rescale speed once to land in the arrival band.
        if result is not None and not in_arrival_band(result['arrival_speed'], band):
            # Skip feeds that never arrive.
            if result['arrival_speed'] is None or result['arrival_speed'] <= 0.:
                continue
            speed *= target_speed / result['arrival_speed']
            feed = [position, (speed * direction).tolist()]
            result = simulate_opening(env, rng, options, feed=feed)
        # Accept the first feed that qualifies.
        if qualifies(result, window, band, bounds):
            return dict(method='feed', feed=feed, **result)
    raise ValueError(f'No verified {shot} feed for far={far}, segment={bounds}, speed={band}')

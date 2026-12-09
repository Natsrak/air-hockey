# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Calibrate and verify goal-directed shooting for the human opponent sweep."""

from dataclasses import replace
from statistics import median

import mujoco
import numpy as np

from decision_making.physics.air_hockey_physics import AirHockeyPhysics
from .human_scripted_mallet import stroke_for
from .scripted_curriculum import Stroke
from .scripted_shot_calibration import simulate_opening, target_window


class AttackObserver:
    """Measure the same post-opening possessions and shot paths for each opponent."""

    def __init__(self, model_path):
        """Build a puck-only forecast model with the mallet's collisions disabled."""
        self.forecast = AirHockeyPhysics(model_path)
        mallet = self.forecast.model.geom('mallet_geom').id
        self.forecast.model.geom_contype[mallet] = self.forecast.model.geom_conaffinity[mallet] = 0

    def reset(self, side, dt):
        """Start counting for a new rally from this player's end."""
        self.side, self.dt = side, dt
        self.seconds = self.attempts = self.openings = 0

    def record(self, position, velocity, released, after_opening):
        """Accumulate possession time and count released shots that would score."""
        _, local_y = self.side.position(position)
        _, forward_speed = self.side.velocity(velocity)
        # Count possession time while the puck sits in this player's half after the opening.
        if after_opening and 0. <= local_y < self.side.center[1] and forward_speed >= -.18:
            self.seconds += self.dt
        # Only forward releases from this player's half can be shots.
        if not released or forward_speed <= 0. or local_y >= self.side.center[1]:
            return
        # Count shots the forecast says would score.
        if self.reaches_goal(position, velocity):
            # Separate post-opening attempts from opening shots.
            if after_opening:
                self.attempts += 1
            else:
                self.openings += 1

    def reaches_goal(self, position, velocity):
        """Forecast whether a puck with this state reaches the far goal untouched."""
        physics = self.forecast
        physics.reset(puck_position=position, puck_velocity=velocity)
        goal = 'robot' if self.side.opposite else 'opponent'
        puck = physics.data.body('puck')
        # Simulate up to 4.5 s of puck flight.
        for _ in range(round(4.5 / self.dt)):
            mujoco.mj_step(physics.model, physics.data)
            # It scored in the target goal.
            if physics.check_goal() == goal:
                return True
            # It turned back toward the shooter.
            if self.side.velocity(puck.cvel[3:5])[1] <= 0.:
                return False
        return False

    def close(self):
        """Release the forecast model."""
        self.forecast.close()


def opening_options(row, far, shot):
    """Build reset options for a cataloged opening."""
    return dict(learner_far=far, shot=shot, opening=row['opening'],
                goal_x=row['goal_x'], stroke=Stroke(**row['stroke']))


def tune_opening(env, rng, phase, shot, far, region, *, profile=None, arrival_band=None):
    """Search aims or bank scales for an opening that scores on every seed."""
    position = env.opening_position(rng, shot)
    low, high = target_window(env, far, region)
    goal_x = float(rng.uniform(low, high))
    profile = profile or stroke_for(phase, shot)
    seeds = rng.integers(2**32, size=4)
    # Directs nudge the aim; banks sweep the bank scale outward from 4.
    if shot == 'direct':
        aims = ((goal_x + offset, 1.) for offset in (0., -.01, .01, -.025, .025))
    else:
        scales = sorted(np.linspace(3.15, 5.4, 46), key=lambda x: abs(x - 4.))
        aims = ((goal_x, scale) for scale in scales)
    # Try each aim until one passes on all seeds.
    for aim, scale in aims:
        stroke = replace(profile, bank_scale=float(scale))
        options = dict(learner_far=far, shot=shot, stroke=stroke, opening=position, goal_x=aim)
        valid = []
        # Simulate the stroke on each seed.
        for seed in seeds:
            result = simulate_opening(env, np.random.default_rng(seed), options)
            # Must cross inside the target window.
            if result is None or not low <= result['crossing_x'] <= high:
                break
            speed = result['arrival_speed']
            # Use the speed band if given; otherwise hardest-level banks must arrive at 3.5 m/s or more.
            if arrival_band is not None:
                eligible = in_arrival_band(speed, arrival_band)
            else:
                eligible = phase != 3 or shot == 'direct' or speed >= 3.5
            # Keep qualifying results; stop at the first miss.
            if eligible:
                valid.append(result)
            else:
                break
        # Accept an aim that qualified on all seeds.
        if len(valid) == len(seeds):
            return dict(opening=list(position), goal_x=aim, stroke=stroke.as_dict(),
                        launch_speed=median(row['launch_speed'] for row in valid),
                        arrival_speed=median(row['arrival_speed'] for row in valid))
    return None


def in_arrival_band(speed, band):
    """True if the arrival speed lies in [low, high), or [low, high] when include_upper."""
    low, high, include_upper = band
    return speed is not None and low <= speed and (speed < high or (include_upper and speed == high))


def catalog(env, rng, phase, shot, size, *, profile=None, arrival_band=None):
    """Calibrate size openings per end for one difficulty and shot."""
    result = {}
    env.set_phase(phase)
    # Calibrate each end separately.
    for far in (False, True):
        rows = result[str(int(far))] = []
        # Up to 12 tries per needed opening, cycling target regions.
        for _ in range(12 * size):
            calibrated = tune_opening(env, rng, phase, shot, far, len(rows) % 3,
                                      profile=profile, arrival_band=arrival_band)
            # Keep successful calibrations.
            if calibrated is not None:
                rows.append(calibrated)
            # Stop once this end is full.
            if len(rows) == size:
                break
        # Every end needs a full set.
        if len(rows) < size:
            raise ValueError(f'Difficulty {phase + 1} {shot}, far={far}: calibrated {len(rows)}/{size} openings')
    return result


def verify_bank(env, rng, rows, shot, attempts):
    """Check that hardest-level banks score and arrive fast enough."""
    env.set_phase(3)
    speeds = []
    goals = 0
    # Alternate ends and cycle through the cataloged openings.
    for i in range(attempts):
        far = bool(i % 2)
        entries = rows[str(int(far))]
        opening = entries[(i // 2) % len(entries)]
        forecast = simulate_opening(env, rng, opening_options(opening, far, shot))
        goals += forecast is not None
        # Record arrival speed whenever the puck arrived.
        if env.flight.arrival_speed is not None:
            speeds.append(env.flight.arrival_speed)
    speed = median(speeds) if speeds else None
    return dict(attempts=attempts, goals=goals, arrivals=len(speeds), median_arrival_speed=speed,
                passed=goals >= .70 * attempts and speed is not None and speed >= 3.5)

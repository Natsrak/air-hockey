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
        self.forecast = AirHockeyPhysics(model_path)
        mallet = self.forecast.model.geom('mallet_geom').id
        self.forecast.model.geom_contype[mallet] = self.forecast.model.geom_conaffinity[mallet] = 0

    def reset(self, side, dt):
        self.side, self.dt = side, dt
        self.seconds = self.attempts = self.openings = 0

    def record(self, position, velocity, released, after_opening):
        _, local_y = self.side.position(position)
        _, forward_speed = self.side.velocity(velocity)
        if after_opening and 0. <= local_y < self.side.center[1] and forward_speed >= -.18:
            self.seconds += self.dt
        if not released or forward_speed <= 0. or local_y >= self.side.center[1]:
            return
        if self.reaches_goal(position, velocity):
            if after_opening:
                self.attempts += 1
            else:
                self.openings += 1

    def reaches_goal(self, position, velocity):
        physics = self.forecast
        physics.reset(puck_position=position, puck_velocity=velocity)
        goal = 'robot' if self.side.opposite else 'opponent'
        puck = physics.data.body('puck')
        for _ in range(round(4.5 / self.dt)):
            mujoco.mj_step(physics.model, physics.data)
            if physics.check_goal() == goal:
                return True
            if self.side.velocity(puck.cvel[3:5])[1] <= 0.:
                return False
        return False

    def close(self):
        self.forecast.close()


def opening_options(row, far, shot):
    return dict(learner_far=far, shot=shot, opening=row['opening'],
                goal_x=row['goal_x'], stroke=Stroke(**row['stroke']))


def tune_opening(env, rng, phase, shot, far, region, *, profile=None, arrival_band=None):
    position = env.opening_position(rng, shot)
    low, high = target_window(env, far, region)
    goal_x = float(rng.uniform(low, high))
    profile = profile or stroke_for(phase, shot)
    seeds = rng.integers(2**32, size=4)
    if shot == 'direct':
        aims = ((goal_x + offset, 1.) for offset in (0., -.01, .01, -.025, .025))
    else:
        scales = sorted(np.linspace(3.15, 5.4, 46), key=lambda x: abs(x - 4.))
        aims = ((goal_x, scale) for scale in scales)
    for aim, scale in aims:
        stroke = replace(profile, bank_scale=float(scale))
        options = dict(learner_far=far, shot=shot, stroke=stroke, opening=position, goal_x=aim)
        valid = []
        for seed in seeds:
            result = simulate_opening(env, np.random.default_rng(seed), options)
            if result is None or not low <= result['crossing_x'] <= high:
                break
            speed = result['arrival_speed']
            if arrival_band is not None:
                eligible = in_arrival_band(speed, arrival_band)
            else:
                eligible = phase != 3 or shot == 'direct' or speed >= 3.5
            if eligible:
                valid.append(result)
            else:
                break
        if len(valid) == len(seeds):
            return dict(opening=list(position), goal_x=aim, stroke=stroke.as_dict(),
                        launch_speed=median(row['launch_speed'] for row in valid),
                        arrival_speed=median(row['arrival_speed'] for row in valid))
    return None


def in_arrival_band(speed, band):
    low, high, include_upper = band
    return speed is not None and low <= speed and (speed < high or (include_upper and speed == high))


def catalog(env, rng, phase, shot, size, *, profile=None, arrival_band=None):
    result = {}
    env.set_phase(phase)
    for far in (False, True):
        rows = result[str(int(far))] = []
        for _ in range(12 * size):
            calibrated = tune_opening(env, rng, phase, shot, far, len(rows) % 3,
                                      profile=profile, arrival_band=arrival_band)
            if calibrated is not None:
                rows.append(calibrated)
            if len(rows) == size:
                break
        if len(rows) < size:
            raise ValueError(f'Difficulty {phase + 1} {shot}, far={far}: calibrated {len(rows)}/{size} openings')
    return result


def verify_bank(env, rng, rows, shot, attempts):
    env.set_phase(3)
    speeds = []
    goals = 0
    for i in range(attempts):
        far = bool(i % 2)
        entries = rows[str(int(far))]
        opening = entries[(i // 2) % len(entries)]
        forecast = simulate_opening(env, rng, opening_options(opening, far, shot))
        goals += forecast is not None
        if env.flight.arrival_speed is not None:
            speeds.append(env.flight.arrival_speed)
    speed = median(speeds) if speeds else None
    return dict(attempts=attempts, goals=goals, arrivals=len(speeds), median_arrival_speed=speed,
                passed=goals >= .70 * attempts and speed is not None and speed >= 3.5)

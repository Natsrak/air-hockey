# Attribution: the first version was hand-written by Karstan Bock, with guidance from AI assistants;
# later revisions were generated with AI coding assistance (OpenAI Codex). See ATTRIBUTION.md.
"""Exercise 4: training orchestration, analogous to your homework train().

Example invocation:
  python -m decision_making.rl.train_ppo --config <config.json> --device cpu

One invocation owns one experiment (configuration + seed + run directory).
Future sweep/Slurm launchers select configs and invoke this same entry point;
no scheduler logic or distributed training is needed inside the PPO agent.
No training occurs on import. Evaluation uses a separate seeded environment.
"""
from __future__ import annotations

import copy
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import tempfile
import time
from typing import Any
import uuid
import warnings

import numpy as np
import torch

from .rollout_buffer import Transition
from .ppo_agent import PPOAgent
from .match_2d_env import (INCOMING_REWARD_PROFILES, INCOMING_REWARD_TOTALS, INCOMING_SHOT_TYPES,
                           INCOMING_SHOT_GROUPS, INCOMING_SHOT_METRICS)


DEFAULT_CONFIG = Path(__file__).with_name('configs') / 'interception_1d.json'
RUNS_ROOT = Path(__file__).resolve().parents[1] / 'runs'
METRIC_FIELDS = (
    'environment_steps', 'update_count', 'win_rate', 'loss_rate', 'draw_rate', 'mean_score_difference', 'actor_loss', 'critic_loss',
    'approx_kl', 'clip_fraction', 'completed_episodes', 'mean_episode_return',
    'mean_episode_length', 'success_rate', 'mean_return', 'mean_length', 'scoreless_draw_rate',
    'timeout_rate', 'evaluated_shots', 'contact_rate', 'successful_return_rate',
    'goals_scored', 'goals_conceded', 'goal_scored_rate', 'goal_conceded_rate',
    'elapsed_seconds', 'steps_per_second', 'estimated_remaining_seconds', 'command_rejection_rate',
    'mean_path_length_m', 'mean_stationary_seconds', 'mean_contact_count',
    'mean_goal_reward_total', 'mean_task_reward_total', 'mean_rejection_penalty_total',
) + tuple(f'{kind}_{metric}' for kind in
          ('direct', 'left_bank', 'right_bank', 'multi_bank', 'corner', 'custom')
          for metric in ('success_rate', 'shots'))
DIAGNOSTIC_FIELDS = ('raw_std_min', 'raw_std_max',
                     'training_mean_task_reward_total', 'training_mean_rejection_penalty_total')
EPISODE_DIAGNOSTIC_FIELDS = ('task_reward_total', 'rejection_penalty_total',
    'command_count', 'rejected_commands', 'rejection_reasons', 'path_length_m',
    'stationary_seconds', 'contact_count', 'goal_reward_total', 'near_miss_reward_total') + INCOMING_REWARD_TOTALS
INCOMING_METRIC_FIELDS = tuple('mean_' + key for key in INCOMING_REWARD_TOTALS) + tuple(
    f'incoming_{group}_{metric}' for group in INCOMING_SHOT_GROUPS for metric in INCOMING_SHOT_METRICS)
TIMING_METRIC_FIELDS = tuple(label+'_duration_'+metric for label in ('requested', 'accepted')
                             for metric in ('count', 'min_s', 'p50_s', 'p95_s', 'max_s'))
SCENARIO_METRIC_FIELDS = tuple(f'{kind}_{metric}' for kind in ('possession', 'recovery')
                               for metric in ('success_rate', 'shots')) + tuple(
    f'{kind}_scenario_{metric}' for kind in ('ordinary', 'fast', 'possession', 'recovery')
    for metric in ('success_rate', 'mean_return', 'command_rejection_rate'))


def metric_fields(config):
    """Return the metrics CSV columns this configuration produces."""
    fields = METRIC_FIELDS
    settings = config['environment_kwargs']
    diagnostics = config['training'].get('diagnostics', False)
    # Each optional feature adds its own metric columns.
    if config['interface_version'] == 6:  # timed commands
        fields += TIMING_METRIC_FIELDS
    if settings.get('scenario_mixture'):  # scenario breakdowns
        fields += SCENARIO_METRIC_FIELDS
        if settings.get('slow_feed_seconds') is not None:  # slow-feed scenarios
            from .hardware_scenarios import SLOW_FEEDS
            fields += tuple(f'{kind}_scenario_{metric}' for kind in SLOW_FEEDS
                            for metric in ('success_rate', 'mean_return', 'command_rejection_rate'))
    if 'first_contact_shaping' in settings:  # first-contact shaping metrics
        from .interception_2d_env import FIRST_CONTACT_METRICS
        fields += FIRST_CONTACT_METRICS
    if diagnostics:  # policy-noise and training reward diagnostics
        fields += DIAGNOSTIC_FIELDS
    if settings.get('reward_profile') or settings.get('incoming_shots'):  # incoming-shot metrics
        fields += INCOMING_METRIC_FIELDS
    if diagnostics and settings.get('reward_profile'):  # training-side incoming reward totals
        fields += tuple('training_mean_' + key for key in INCOMING_REWARD_TOTALS)
    if 'aim_bonus' in settings:  # return aim metrics
        from .return_2d_env import AIM_METRIC_FIELDS
        fields += AIM_METRIC_FIELDS
    if 'refire' in settings:  # refire metrics
        from .return_2d_env import REFIRE_METRIC_FIELDS
        fields += REFIRE_METRIC_FIELDS
    if config['environment'] == 'patricks_env':  # curriculum curve metrics
        from .patricks_env import CURVE_FIELDS
        fields += (*CURVE_FIELDS, 'curriculum_phase')
    return fields


def load_config(path: Path) -> dict[str, Any]:
    """Read and validate an experiment without constructing a simulator."""
    with Path(path).open(encoding='utf-8') as stream:
        return _resolve_config(json.load(stream))


def _resolve_config(config: dict[str, Any], *, checkpoint=False) -> dict[str, Any]:
    """Validate an experiment configuration and return a copy with defaults filled in."""
    from decision_making.physics.gantry_motion import MotionLimits

    if not isinstance(config, dict):  # top level must be a JSON object
        raise ValueError('Configuration must be a JSON object')
    config = copy.deepcopy(config)
    # Saved checkpoints may predate per-axis acceleration limits.
    if checkpoint:
        # Old artifacts constrained only motor combinations. Axis caps equal to
        # the motor cap are redundant and preserve that exact feasible envelope.
        kwargs = config.setdefault('environment_kwargs', {})
        if not isinstance(kwargs, dict) or not isinstance(kwargs.get('limits', {}), dict):  # malformed limits
            raise ValueError('Invalid checkpoint motion configuration')
        limits = kwargs.setdefault('limits', {})
        motor = limits.setdefault('max_acceleration', 7.0)
        limits.setdefault('max_acceleration_x', motor)
        limits.setdefault('max_acceleration_y', motor)
    allowed = {'interface_version', 'environment', 'seed', 'environment_kwargs',
               'network', 'ppo', 'training', 'early_stopping', 'execution', 'curriculum', 'observation_schema'}
    if set(config) - allowed:  # reject unknown top-level keys
        raise ValueError(f'Unknown configuration keys: {set(config) - allowed}')
    from .opponent_observations import validate_schema
    validate_schema(config)
    action_mode = config.get('environment_kwargs', {}).get('action_mode', 'xy')
    # 1D interception only supports position targets.
    if action_mode not in ('xy', 'xy_velocity', 'xy_velocity_time') or (action_mode != 'xy' and config.get('environment') == 'interception_1d'):
        raise ValueError('Invalid action_mode for environment')
    # Only timed actions take an arrival-time range.
    if action_mode == 'xy_velocity_time':
        from decision_making.hardware.actions import validate_arrival_time_range
        kw = config['environment_kwargs']
        kw['arrival_time_range_s'] = validate_arrival_time_range(kw.get('arrival_time_range_s', [.02, 1.]))
    elif 'arrival_time_range_s' in config.get('environment_kwargs', {}):
        raise ValueError('arrival_time_range_s requires xy_velocity_time')
    velocity_mode = action_mode == 'xy_velocity'
    expected_version = 6 if action_mode == "xy_velocity_time" else 5 if velocity_mode else 4 if config.get('environment') in ('return_2d', 'match_2d') else 3
    # The interface version must match the observation/action contract, and the environment be known.
    if (type(config.get('interface_version')) is not int
            or config['interface_version'] != expected_version):
        raise ValueError(f'interface_version must be {expected_version}; observation contract changed. '
                         'Retrain legacy checkpoints.')
    if config.get('environment') not in ('interception_1d', 'interception_2d', 'return_2d', 'match_2d', 'patricks_env'):  # known environments only
        raise ValueError('Unsupported environment')

    def integer(value, label, minimum=1):
        """Require an integer of at least the minimum."""
        if type(value) is not int or value < minimum:  # bool and float are rejected
            raise ValueError(f'{label} must be an integer >= {minimum}')

    def number(value, label, minimum=0, maximum=None, strict=False):
        """Require a finite number within [minimum, maximum] (above minimum if strict)."""
        if (type(value) not in (int, float) or not math.isfinite(value)  # out of range or not a number
                or value < minimum or (strict and value == minimum)
                or (maximum is not None and value > maximum)):
            raise ValueError(f'Invalid numeric setting: {label}')

    # Worker counts for parallel rollouts and evaluation.
    if 'execution' in config:
        execution = config['execution']
        if not isinstance(execution, dict) or set(execution) - {'rollout_workers', 'evaluation_workers'}:  # unknown keys
            raise ValueError('Invalid execution settings')
        for key, value in execution.items():  # each count is a positive integer
            integer(value, 'execution.'+key)
    # Curricula must suit the environment's reset style.
    if 'curriculum' in config:
        from .curriculum import scoring_curriculum, validate
        validate(config['curriculum'], config['environment'])
        kwargs = config.get('environment_kwargs', {})
        # Scoring curricula need single-worker back-wall drills; others need scenario resets.
        if scoring_curriculum(config['curriculum']):
            if (kwargs.get('return_profile') != 'back_wall_v1' or kwargs.get('scenario_mixture') is not None  # incompatible drill settings
                    or any(kwargs.get('initial_recovery_seconds', (0., 0.))
                           ) or config.get('execution', {}).get('rollout_workers', 1) != 1):
                raise ValueError('Scoring curriculum requires single-worker back-wall drills with standard resets')
        elif config['environment'] not in ('match_2d', 'patricks_env') and (kwargs.get('continuous', False) or not kwargs.get('scenario_mixture')):
            raise ValueError('Curriculum requires non-continuous scenario environments')
    integer(config.get('seed'), 'seed', 0)
    if config['seed'] >= 2**32:  # NumPy seeds are 32-bit
        raise ValueError('seed must be below 2**32 for NumPy global seeding')
    required = {
        'network': {'hidden_sizes'},
        'ppo': {'learning_rate', 'gamma', 'gae_lambda', 'clip_epsilon',
                'rollout_steps', 'update_epochs', 'batch_size',
                'value_loss_coefficient', 'max_grad_norm'},
        'training': {'total_steps', 'evaluate_every_updates', 'evaluation_seed_start',
                     'evaluation_episodes', 'checkpoint_every_updates'},
    }
    # Each section must have exactly its required keys (plus listed optional ones).
    for section, keys in required.items():
        values = config.get(section)
        permitted = keys | ({'initial_std'} if section == 'network' else {'diagnostics'} if section == 'training' else set())
        if not isinstance(values, dict) or not keys <= set(values) or set(values) - permitted:  # missing or extra keys
            raise ValueError(f'{section} must contain exactly: {sorted(keys)}')
    if 'initial_std' in config['network']:  # optional starting exploration noise
        number(config['network']['initial_std'], 'network.initial_std', strict=True)
    sizes = config['network']['hidden_sizes']
    if not isinstance(sizes, list):  # one entry per hidden layer
        raise ValueError('network.hidden_sizes must be a list')
    # Range-check the network and PPO hyperparameters.
    for size in sizes:
        integer(size, 'hidden size')
    for key in ('rollout_steps', 'update_epochs', 'batch_size'):  # positive counts
        integer(config['ppo'][key], 'ppo.' + key)
    for key in ('gamma', 'gae_lambda'):  # discount factors in [0, 1]
        number(config['ppo'][key], 'ppo.' + key, maximum=1)
    number(config['ppo']['clip_epsilon'], 'clip_epsilon', maximum=1, strict=True)
    for key in ('learning_rate', 'max_grad_norm'):  # strictly positive
        number(config['ppo'][key], key, strict=True)
    number(config['ppo']['value_loss_coefficient'], 'value_loss_coefficient')
    for key in required['training']:  # training counts (seed start may be 0)
        integer(config['training'][key], 'training.' + key, 0 if key == 'evaluation_seed_start' else 1)
    if 'diagnostics' in config['training'] and type(config['training']['diagnostics']) is not bool:  # flag must be bool
        raise ValueError('training.diagnostics must be boolean')

    early_defaults = dict(enabled=False, target_success_rate=0.98,
                          consecutive_evaluations=5, minimum_steps=40000)
    early = config.get('early_stopping', {})
    # Merge early-stopping overrides into the defaults and range-check them.
    if not isinstance(early, dict) or set(early) - set(early_defaults):
        raise ValueError('Invalid early_stopping settings')
    early_defaults.update(early)
    if type(early_defaults['enabled']) is not bool:  # enabled must be a real bool
        raise ValueError('early_stopping.enabled must be a boolean')
    number(early_defaults['target_success_rate'], 'target_success_rate', maximum=1)
    integer(early_defaults['consecutive_evaluations'], 'consecutive_evaluations')
    integer(early_defaults['minimum_steps'], 'minimum_steps', 0)
    config['early_stopping'] = early_defaults

    # Two-mallet match environment: validate its own kwargs and return early.
    if config['environment'] == 'match_2d':
        defaults = dict(episode_seconds=30., frame_skip=10, limits=asdict(MotionLimits()),
                        opponent_speed=1.5, opponent_acceleration=7., render_mode=None)
        kwargs = config.get('environment_kwargs', {})
        allowed_match = {'workspace', 'vary_serves', 'action_mode', 'arrival_time_range_s',
                         'opponent_sensor', 'rejection_penalty_per_second', 'shaping',
                         'command_interval_ms', 'serve_curriculum', 'late_practice_probability',
                         'drill_schedule', 'practice_placement', 'defense_y', 'opponent_mode',
                         'opponent_position', 'incoming_shots', 'reward_profile', 'recorded_episodes'}
        if not isinstance(kwargs, dict) or set(kwargs) - (set(defaults) | allowed_match):  # unknown match kwargs
            raise ValueError('Invalid match environment_kwargs')
        # Copy interface keys first so they keep their place in the saved config.
        for key in ('workspace', 'vary_serves', 'action_mode', 'arrival_time_range_s'):
            if key in kwargs:  # only keys the config sets
                defaults[key] = kwargs[key]
        defaults.update(kwargs)
        if 'rejection_penalty_per_second' in defaults:  # optional penalty must be non-negative
            number(defaults['rejection_penalty_per_second'], 'rejection_penalty_per_second')
        defaults['limits'] = asdict(MotionLimits(**defaults['limits']))
        integer(defaults['frame_skip'], 'frame_skip')
        for key in ('episode_seconds', 'opponent_speed', 'opponent_acceleration'):  # strictly positive
            number(defaults[key], key, strict=True)
        if 'vary_serves' in defaults and type(defaults['vary_serves']) is not bool:  # flag must be bool
            raise ValueError('vary_serves must be a boolean')
        if defaults['render_mode'] is not None:  # no rendering during training
            raise ValueError('Training environments must be headless')
        # Serve drill schedule: phases of serve speeds within the serve curriculum.
        if 'drill_schedule' in defaults:
            schedule = defaults['drill_schedule']
            if (not defaults.get('serve_curriculum') or not isinstance(schedule, dict)  # malformed schedule
                    or set(schedule) != {'branch_step', 'phase_steps', 'speeds', 'start_probability'}
                    or not isinstance(schedule['speeds'], list) or not schedule['speeds']):
                raise ValueError('Invalid serve drill schedule')
            integer(schedule['branch_step'], 'branch_step', 0)
            integer(schedule['phase_steps'], 'phase_steps')
            number(schedule['start_probability'], 'start_probability', maximum=1.)
            for speed in schedule['speeds']:  # each speed is a fraction in [0, 1]
                number(speed, 'drill speed', maximum=1.)
        # Practice placement varies stationary-drill puck spots; needs parallel workers.
        if 'practice_placement' in defaults:
            spec = defaults['practice_placement']
            schedule = defaults.get('drill_schedule')
            if (not schedule or not isinstance(spec, dict)  # needs a stationary drill schedule
                    or set(spec) != {'varied', 'bearing_deg', 'max_gaps_m'}
                    or type(spec['varied']) is not bool
                    or not isinstance(spec['max_gaps_m'], list)
                    or len(spec['max_gaps_m']) != len(schedule['speeds'])
                    or any(schedule['speeds'])):
                raise ValueError('Practice placement requires a stationary drill schedule')
            number(spec['bearing_deg'], 'practice bearing', maximum=89.)
            for gap in spec['max_gaps_m']:  # at least 1 cm per phase
                number(gap, 'practice maximum gap', minimum=.01)
            if config.get('execution', {}).get('rollout_workers', 1) < 2:  # needs parallel workers
                raise ValueError('Practice placement requires parallel rollout workers')
        # Late practice and the serve curriculum need timed matches with varied serves.
        if 'late_practice_probability' in defaults:
            number(defaults['late_practice_probability'], 'late_practice_probability', maximum=1.)
            if not defaults.get('serve_curriculum'):  # only meaningful with serve practice
                raise ValueError('Late practice requires the serve curriculum')
        if 'serve_curriculum' in defaults and (type(defaults['serve_curriculum']) is not bool  # unsupported serve setup
                or not defaults.get('vary_serves')
                or action_mode != 'xy_velocity_time'):
            raise ValueError('Serve practice requires timed matches with varied serves')
        # Reward shaping for a single event, timed single-worker matches only.
        if 'shaping' in defaults:
            spec = defaults['shaping']
            if (action_mode != 'xy_velocity_time' or not isinstance(spec, dict)  # unsupported shaping setup
                    or set(spec) != {'event','weight','steps'} or spec['event'] not in ('contact','crossing','direct')
                    or config.get('execution', {}).get('rollout_workers', 1) != 1):
                raise ValueError('Invalid timed match shaping configuration')
            number(spec['weight'], 'shaping weight')
            integer(spec['steps'], 'shaping steps')
        if 'opponent_sensor' in defaults:  # normalize the simulated opponent sensor
            from .opponent_observations import sensor_config
            defaults['opponent_sensor'] = sensor_config(defaults['opponent_sensor'])
        opponent_mode = defaults.get('opponent_mode', 'scripted')
        # Opponent mode must be known; curricula and sensors need the scripted opponent.
        if opponent_mode not in ('scripted', 'stationary', 'none'):
            raise ValueError('Unknown opponent_mode')
        if opponent_mode != 'scripted' and ('curriculum' in config or defaults.get('serve_curriculum')  # needs scripted opponent
                or config.get('observation_schema') == 'opponent_position_v1'):
            raise ValueError('Opponent curricula and sensors require a scripted opponent')
        # A fixed opponent position applies only to the stationary opponent.
        if 'opponent_position' in defaults:
            position = defaults['opponent_position']
            if opponent_mode != 'stationary' or not isinstance(position, (list, tuple)) or len(position) != 2:  # need stationary XY
                raise ValueError('Expected stationary opponent XY')
            for coordinate in position:  # each coordinate non-negative
                number(coordinate, 'opponent_position')
            defaults['opponent_position'] = list(position)
        if 'defense_y' in defaults:  # optional defense line
            number(defaults['defense_y'], 'defense_y', strict=True)
        if 'reward_profile' in defaults and (defaults['reward_profile'] not in INCOMING_REWARD_PROFILES  # unknown or conflicting
                or defaults.get('shaping')):
            raise ValueError('Invalid match reward profile or conflicting shaping')
        # Recorded human shots replace the opponent and every other drill.
        if 'recorded_episodes' in defaults:
            paths = defaults['recorded_episodes']
            if (not isinstance(paths, list) or not paths  # need a non-empty list of paths
                    or any(type(path) is not str or not path for path in paths)):
                raise ValueError('recorded_episodes must list episode JSONL files')
            # Force short episodes with no opponent.
            for key, value in (('episode_seconds', 3.), ('opponent_mode', 'none')):
                if key in kwargs and kwargs[key] != value:  # conflicting explicit setting
                    raise ValueError(f'Recorded shots require {key}={value}')
                defaults[key] = value
            if (defaults.get('incoming_shots') is not None or defaults.get('shaping')  # conflicting drills
                    or defaults.get('serve_curriculum') or defaults.get('vary_serves')
                    or defaults.get('reward_profile') or defaults.get('opponent_sensor')
                    or 'curriculum' in config or config.get('observation_schema') == 'opponent_position_v1'):
                raise ValueError('Recorded shots cannot be combined with other drills or an opponent sensor')
        # Sampled incoming shots: a shot mixture with speed and launch ranges.
        if 'incoming_shots' in defaults:
            from .shot_sampler import interval
            spec = defaults['incoming_shots']
            if (not isinstance(spec, dict) or set(spec) != {'mixture', 'speed_range', 'launch_y_range', 'trace_seconds'}  # malformed or conflicting
                    or not isinstance(spec['mixture'], dict) or not spec['mixture']
                    or set(spec['mixture']) - set(INCOMING_SHOT_TYPES)
                    or defaults.get('serve_curriculum') or defaults.get('shaping')):
                raise ValueError('Invalid incoming-shot configuration')
            for weight in spec['mixture'].values():  # weights are non-negative
                number(weight, 'shot weight')
            if not sum(spec['mixture'].values()):  # all-zero mixture
                raise ValueError('At least one shot needs positive weight')
            for key in ('speed_range', 'launch_y_range'):  # ordered positive ranges
                spec[key] = list(interval(spec[key], key, positive=True))
            number(spec['trace_seconds'], 'trace_seconds', strict=True)
        config['environment_kwargs'] = defaults
        return config

    defaults = dict(frame_skip=10, episode_seconds=3.0, defense_y=0.207645,
                    render_mode=None, limits=asdict(MotionLimits()),
                    shot_mixture=None, shot_speed_range=[.35, .65],
                    launch_y_range=[.65, 1.15], shot_seconds=3.,
                    continuous=False, recovery_delay=[.1, .8], randomize_mallet=False,
                    initial_recovery_seconds=[0., 0.])
    if config['environment'] == 'patricks_env':  # Patrick's env: 10 s episodes on the hardware workspace
        from .patricks_env import WORKSPACE
        defaults.update(episode_seconds=10., workspace=copy.deepcopy(WORKSPACE),
                        defense_mode='learned', rejection_penalty_per_second=.5)
    # Return task: register each opt-in key with its off value after checking dependencies.
    if config['environment'] == 'return_2d':
        defaults['episode_seconds'] = 6.
        raw = config.get('environment_kwargs', {})
        if 'stop_at_first_refire' in raw:  # only valid with refire
            flag = raw['stop_at_first_refire']
            if type(flag) is not bool or (flag and raw.get('refire') is not True):  # needs refire
                raise ValueError('stop_at_first_refire requires refire')
            defaults['stop_at_first_refire'] = False
        # Opening bonuses only apply with refire.
        for key in ('opening_goal_bonus', 'opening_near_miss_bonus'):
            if key in raw:  # only keys the config sets
                number(raw[key], key)
                if raw[key] and raw.get('refire') is not True:  # needs refire
                    raise ValueError(f'{key} requires refire')
                defaults[key] = 0.
        # Opening focus needs sampled refire openings.
        if 'opening_focus' in config.get('environment_kwargs', {}):
            raw = config['environment_kwargs']
            if type(raw['opening_focus']) is not bool or (raw['opening_focus'] and (  # needs refire with sampled shots
                    raw.get('refire') is not True or not raw.get('shot_mixture')
                    or raw.get('scenario_mixture') is not None)):
                raise ValueError('Opening focus requires sampled refire openings')
            defaults['opening_focus'] = False
        # Refire (repeated shots) needs the back-wall drill and doubles the episode length.
        if 'refire' in config.get('environment_kwargs', {}):
            raw = config['environment_kwargs']
            if type(raw['refire']) is not bool or raw.get('return_profile') != 'back_wall_v1':  # needs back-wall drill
                raise ValueError('refire requires the back-wall return drill')
            defaults['refire'] = False
            if raw['refire']:  # longer episodes for repeated shots
                defaults['episode_seconds'] = 12.
        if 'return_profile' in config.get('environment_kwargs', {}):  # known return drills only
            if config['environment_kwargs']['return_profile'] not in ('legacy', 'back_wall_v1'):  # unknown drill
                raise ValueError('Invalid return_profile')
            defaults['return_profile'] = 'legacy'
        if 'return_bonus' in config.get('environment_kwargs', {}):  # optional return bonus
            number(config['environment_kwargs']['return_bonus'], 'return_bonus')
            defaults['return_bonus'] = .25
        # Aim and near-miss bonuses need the back-wall drill.
        if 'aim_bonus' in config.get('environment_kwargs', {}):
            raw = config['environment_kwargs']
            number(raw['aim_bonus'], 'aim_bonus')
            if raw.get('return_profile') != 'back_wall_v1':  # needs back-wall drill
                raise ValueError('aim_bonus requires back_wall_v1')
            defaults['aim_bonus'] = 0.
        if 'near_miss_bonus' in config.get('environment_kwargs', {}):  # optional near-miss bonus
            raw = config['environment_kwargs']
            number(raw['near_miss_bonus'], 'near_miss_bonus')
            if raw.get('return_profile') != 'back_wall_v1':  # needs back-wall drill
                raise ValueError('near_miss_bonus requires back_wall_v1')
            defaults['near_miss_bonus'] = 0.
    kwargs = config.get('environment_kwargs', {})
    # First-contact reward shaping for single-shot 2D interception.
    if isinstance(kwargs, dict) and 'first_contact_shaping' in kwargs and config['environment'] == 'interception_2d':
        shaping = kwargs['first_contact_shaping']
        required = {'direction_bonus', 'placement_bonus'}
        optional = {'forward_speed_curve', 'weight_speed_by_goal_aim', 'measure_wall_contacts'}
        if (not isinstance(shaping, dict) or not required <= set(shaping) <= required | optional  # malformed or continuous
                or kwargs.get('continuous', False)):
            raise ValueError('First-contact shaping requires both bonus amounts and a single-shot drill')
        for key in required:  # both bonuses non-negative
            number(shaping[key], 'first_contact_shaping.' + key)
        if type(shaping.get('weight_speed_by_goal_aim', False)) is not bool:  # flags must be bool
            raise ValueError('weight_speed_by_goal_aim must be a boolean')
        if type(shaping.get('measure_wall_contacts', False)) is not bool:  # flags must be bool
            raise ValueError('measure_wall_contacts must be a boolean')
        # The speed curve maps outgoing speed to bonus and must start at zero and not decrease.
        if 'forward_speed_curve' in shaping:
            curve = np.asarray(shaping['forward_speed_curve'], dtype=float)
            if (curve.ndim != 2 or curve.shape[0] < 2 or curve.shape[1] != 2  # malformed curve
                    or not np.isfinite(curve).all() or np.any(curve[0] != 0.)
                    or np.any(np.diff(curve[:, 0]) <= 0.) or np.any(np.diff(curve[:, 1]) < 0.)):
                raise ValueError('Forward speed curve must start at zero and increase to a finite cap')
        defaults['first_contact_shaping'] = shaping
    # Opt-in keys must not alter resolved legacy checkpoint configurations.
    if not isinstance(kwargs, dict):
        raise ValueError('Invalid environment_kwargs')
    for key in ('workspace', 'scenario_mixture', 'action_mode', 'arrival_time_range_s', 'possession_stationary_probability', 'rejection_penalty_per_second'):  # hardware opt-in keys
        if key in kwargs and config['environment'] in ('interception_2d', 'return_2d'):  # register opt-in key
            defaults[key] = None
    # 2D interception opt-ins: slow feeds, contact/miss rewards and feed timeouts.
    if 'slow_feed_seconds' in kwargs and config['environment'] == 'interception_2d':
        defaults['slow_feed_seconds'] = kwargs['slow_feed_seconds']
        number(defaults['slow_feed_seconds'], 'slow_feed_seconds', strict=True)
    if 'contact_reward' in kwargs and config['environment'] == 'interception_2d':  # non-negative contact reward
        number(kwargs['contact_reward'], 'contact_reward')
        defaults['contact_reward'] = kwargs['contact_reward']
    if 'miss_reward' in kwargs and config['environment'] == 'interception_2d':  # miss reward is a penalty or zero
        value = kwargs['miss_reward']
        if type(value) not in (int, float) or not math.isfinite(value) or value > 0.:  # must be <= 0
            raise ValueError('miss_reward must be a finite nonpositive number')
        defaults['miss_reward'] = value
    if 'honor_feed_timeout' in kwargs and config['environment'] == 'interception_2d':  # only with slow feeds
        value = kwargs['honor_feed_timeout']
        if type(value) is not bool or (value and 'slow_feed_seconds' not in defaults):  # needs slow feeds
            raise ValueError('honor_feed_timeout requires slow feeds')
        defaults['honor_feed_timeout'] = value
    if not isinstance(kwargs, dict) or set(kwargs) - set(defaults):  # reject unknown kwargs
        raise ValueError('Invalid environment_kwargs')
    # Normalize motion limits through MotionLimits.
    if 'limits' in kwargs:
        if not isinstance(kwargs['limits'], dict):  # limits is a JSON object
            raise ValueError('limits must be an object')
        defaults['limits'] = asdict(MotionLimits(**kwargs['limits']))
    defaults.update({key: value for key, value in kwargs.items() if key != 'limits'})
    # Patrick's env is fixed to single 10 s, 50 Hz episodes.
    if config['environment'] == 'patricks_env':
        if (defaults['defense_mode'] not in ('learned', 'enforced', 'goal_cover')  # any other setting is unsupported
                or defaults['episode_seconds'] != 10. or defaults['frame_skip'] != 10
                or defaults['rejection_penalty_per_second'] != .5
                or defaults['continuous'] or any(defaults['initial_recovery_seconds'])
                or defaults['shot_mixture'] is not None):
            raise ValueError('patricks_env requires single 10-second episodes at 50 Hz with a rejection rate of .5')
    if defaults.get('action_mode', 'xy') not in ('xy', 'xy_velocity', 'xy_velocity_time'):  # known action modes only
        raise ValueError('Invalid action_mode')
    # A hardware workspace narrows the X limits to its operating bounds.
    if defaults.get('workspace') is not None:
        from .hardware_scenarios import operating_bounds
        bounds = operating_bounds(defaults['workspace'])
        defaults['limits'].update(x_min=float(bounds[0, 0]), x_max=float(bounds[0, 1]))
    # Scenario mixtures must use scenarios this environment supports.
    if defaults.get('scenario_mixture') is not None:
        from .hardware_scenarios import SLOW_FEEDS, validate_mixture
        slow_feeds = 'slow_feed_seconds' in defaults
        validate_mixture(defaults['scenario_mixture'], slow_feeds=slow_feeds)
        interception_scenarios = {'ordinary', 'fast', 'possession'} | (SLOW_FEEDS.keys() if slow_feeds else set())
        if config['environment'] == 'interception_2d' and set(defaults['scenario_mixture']) - interception_scenarios:  # e.g. recovery
            raise ValueError('Interception scenarios support incoming shots and possession')
    if 'rejection_penalty_per_second' in defaults:  # optional penalty must be non-negative
        number(defaults['rejection_penalty_per_second'], 'rejection_penalty_per_second')
    integer(defaults['frame_skip'], 'frame_skip')
    number(defaults['episode_seconds'], 'episode_seconds', strict=True)
    number(defaults['defense_y'], 'defense_y')
    number(defaults['shot_seconds'], 'shot_seconds', strict=True)
    from .shot_sampler import interval, SHOT_TYPES
    # Shot and recovery ranges must be ordered and non-negative.
    for key in ('shot_speed_range', 'launch_y_range', 'recovery_delay', 'initial_recovery_seconds'):
        pair = interval(defaults[key], key, positive=key != 'initial_recovery_seconds')
        if pair[0] < 0:  # negative lower bound
            raise ValueError(f'{key} cannot be negative')
    for key in ('continuous', 'randomize_mallet'):  # boolean flags
        if type(defaults[key]) is not bool:  # reject non-bool values
            raise ValueError(f'{key} must be boolean')
    if config['environment'] == 'return_2d' and defaults['continuous']:  # return task is single-shot
        raise ValueError('return_2d requires continuous=false')
    mixture = defaults['shot_mixture']
    # Shot mixtures need known types and at least one positive weight.
    if mixture is not None:
        if not isinstance(mixture, dict) or not mixture or set(mixture)-set(SHOT_TYPES):  # unknown shot types
            raise ValueError('Invalid shot_mixture')
        for weight in mixture.values():  # weights are non-negative
            number(weight, 'shot mixture weight')
        if sum(mixture.values()) <= 0:  # all-zero mixture
            raise ValueError('Shot mixture must have a positive weight')
    if defaults['render_mode'] is not None:  # no rendering during training
        raise ValueError('Training environments must be headless: render_mode=null')
    config['environment_kwargs'] = defaults
    return config

def make_env(config: dict[str, Any]):
    """Construct a headless environment; the caller owns resetting and seeding."""
    from decision_making.physics.gantry_motion import MotionLimits
    from .interception_env import Interception1DEnv
    from .interception_2d_env import Interception2DEnv
    from .return_2d_env import Return2DEnv
    from .match_2d_env import Match2DEnv
    from .patricks_env import PatricksEnv

    config = _resolve_config(config)
    kwargs = copy.deepcopy(config['environment_kwargs'])
    kwargs['limits'] = MotionLimits(**kwargs['limits'])
    env_class = {'interception_1d': Interception1DEnv,
                 'interception_2d': Interception2DEnv,
                 'return_2d': Return2DEnv, 'match_2d': Match2DEnv,
                 'patricks_env': PatricksEnv}[config['environment']]
    if config['environment'] == 'match_2d':  # match env chooses its observation layout
        kwargs['observation_schema'] = config.get('observation_schema', 'goal_v1')
    env = env_class(**kwargs)
    env.training_config = config
    return env

def create_run_directory(config: dict[str, Any], *,
                         output_root: Path = RUNS_ROOT,
                         device: str = 'cpu',
                         resumed_from: Path | None = None) -> Path:
    """Create isolated artifacts; resuming never overwrites the source run."""
    config = _resolve_config(config)
    output_root = Path(output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run = output_root / (f"{timestamp}_{config['environment']}_seed{config['seed']}_"
                         f"{uuid.uuid4().hex}")
    run.mkdir(exist_ok=False)
    (run / 'checkpoints').mkdir()
    (run / 'config.json').write_text(json.dumps(config, indent=2) + '\n')

    repo = Path(__file__).resolve().parents[2]
    def git(*args):
        """Run a git command in the repo and return its output, or None if git fails."""
        try:
            result = subprocess.run(['git', *args], cwd=repo, capture_output=True,
                                    text=True, timeout=10, check=True)
            return result.stdout
        except (OSError, subprocess.SubprocessError):
            return None

    revision = git('rev-parse', 'HEAD')
    status = git('status', '--porcelain', '--', 'decision_making')
    patch = git('diff', '--binary', 'HEAD', '--', 'decision_making')
    if patch:  # keep uncommitted changes with the run
        (run / 'source.patch').write_text(patch)
    versions = {}
    # Record library versions for reproducibility.
    for package in ('numpy', 'torch', 'gymnasium', 'mujoco'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    # Snapshot source/XML as well: git diff does not capture untracked files.
    sources = {}
    # Copy and hash every Python and MJCF file the simulation depends on.
    for folder in ('rl', 'physics', 'hardware'):
        for source in sorted((repo / 'decision_making' / folder).rglob('*')):  # every file under the folder
            if source.is_relative_to(output_root):  # skip run outputs inside the tree
                continue
            if source.suffix not in ('.py', '.xml') or not source.is_file():  # only code and models
                continue
            relative = source.relative_to(repo)
            data = source.read_bytes()
            target = run / 'source' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            sources[str(relative)] = hashlib.sha256(data).hexdigest()
    observation_size = 12 if config['environment'] in ('return_2d', 'match_2d') else 8
    if config.get('observation_schema') == 'opponent_position_v1':  # adds four opponent fields
        observation_size = 16
    metadata = {
        'observation_schema': config.get('observation_schema', 'goal_v1' if observation_size == 12 else 'sensor_v1'),
        'created_utc': timestamp, 'device': str(device),
        'resumed_from': str(Path(resumed_from).resolve()) if resumed_from else None,
        'revision': revision.strip() if revision else None,
        'git_status': status, 'python': platform.python_version(),
        'platform': platform.platform(), 'versions': versions,
        'interface_version': config['interface_version'],
        'observation_size': observation_size,
        'action_size': 5 if config['interface_version'] == 6 else 4 if config['interface_version'] == 5 else 1 if config['environment'] == 'interception_1d' else 2,
        'observation_preprocessing': 'environment_only',
        'action_preprocessing': 'tanh_gaussian', 'source_sha256': sources,
        'resume_resets_episode': True,
    }
    (run / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    with (run / 'metrics.csv').open('w', newline='') as stream:
        fields = metric_fields(config)
        csv.writer(stream).writerow(fields)
    return run


def collect_rollout(agent, env, observation, episode_return: float,
                    episode_length: int, steps: int):
    """Collect exactly steps; return observation, episode totals, and completions.

    Carry the first three return values into the next call. Episode boundaries
    and rollout boundaries are independent. Bootstrap before resetting on timeout.
    """
    # The step count must be valid and fit in the rollout buffer.
    if type(steps) is not int or steps < 0:
        raise ValueError('steps must be a nonnegative integer')
    if steps > agent.buffer.capacity - len(agent.buffer):  # would overflow the buffer
        raise ValueError('Requested rollout exceeds remaining buffer capacity')
    completed = []
    # Step the policy, storing one transition per step.
    for _ in range(steps):
        # Some environments reuse observation storage during step/reset.
        stored_observation = np.asarray(observation).copy()
        sample = agent.action_select(stored_observation)
        next_obs, reward, terminated, truncated, info = env.step(sample.action)
        next_value = 0.0 if terminated else agent.value(next_obs)
        agent.store_transition(Transition(
            observation=stored_observation, raw_action=sample.raw_action,
            reward=float(reward), old_log_prob=sample.log_prob,
            old_value=sample.value, next_value=float(next_value),
            terminated=bool(terminated), truncated=bool(truncated),
        ))
        episode_return += float(reward)
        episode_length += 1
        # Episode over: record its summary and reset; otherwise continue.
        if terminated or truncated:
            completed.append({
                'return': episode_return, 'length': episode_length,
                'success': bool(info.get('is_success', False)),
                'outcome': info.get('outcome'),
                'terminated': bool(terminated), 'truncated': bool(truncated),
                'curriculum_phase': info.get('curriculum_phase'),
                'opponent_speed': info.get('opponent_speed'), 'opponent_acceleration': info.get('opponent_acceleration'),
                'contacted': bool(info.get('contacted', info.get('is_success', False))),
                'successful_return': bool(info.get('successful_return', False)),
            })
            completed[-1].update({key:info[key] for key in EPISODE_DIAGNOSTIC_FIELDS if key in info})
            if 'aimed_shot' in info:  # return-aim details
                from .return_2d_env import AIM_EPISODE_FIELDS
                completed[-1].update({key: info[key] for key in AIM_EPISODE_FIELDS})
            if 'easy_scoring_feed' in info:  # scoring-curriculum details
                completed[-1].update(easy_scoring_feed=info['easy_scoring_feed'],
                                     goals_scored=info['goals_scored'], goals_conceded=info['goals_conceded'])
            observation, _ = env.reset()
            episode_return, episode_length = 0.0, 0
        else:
            observation = next_obs
    return observation, episode_return, episode_length, completed


def save_checkpoint(path: Path, agent, config: dict[str, Any], *,
                    environment_steps: int, update_count: int,
                    best_success_rate: float, best_score_difference: float = -float('inf'), early_stopping_streak: int = 0,
                    transfer_provenance: dict | None = None,
                    evaluation_context: dict | None = None, self_play_state: dict | None = None) -> None:
    """Atomically save at an update boundary; simulator state is not included."""
    config = _resolve_config(config)
    if len(agent.buffer):  # only save between PPO updates
        raise ValueError('Checkpoint requires an empty rollout buffer')
    payload = {
        'format_version': 1, 'config': config, 'agent': agent.state_dict(),
        'environment_steps': environment_steps, 'update_count': update_count,
        'best_success_rate': best_success_rate,
        'best_score_difference': best_score_difference,
        'early_stopping_streak': early_stopping_streak,
        'rng': _capture_rng_state(),
    }
    # Attach optional provenance, evaluation and self-play state.
    if transfer_provenance is not None:
        payload['transfer_provenance'] = transfer_provenance
    if evaluation_context is not None:  # frozen evaluation suite
        payload['evaluation_context'] = evaluation_context
    if self_play_state is not None:  # sweep resume state
        payload['self_play_state'] = self_play_state
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.',
                                         suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:  # remove the temp file if the replace never happened
            temporary.unlink(missing_ok=True)


def require_approved_initialization(state):
    """Failed supervised artifacts are diagnostic, including through transfers."""
    item=state.get('transfer_provenance')
    # Walk the transfer chain back to the original initialization.
    while item is not None:
        if item.get('kind')=='supervised_actor_initialization' and not item.get('passed',False):  # failed supervised gate
            raise ValueError('Supervised closed-loop qualification failed; initialization is blocked')
        item=item.get('parent_transfer')


def load_checkpoint(path: Path, agent, config: dict[str, Any], *,
                    device: str = 'cpu') -> dict[str, Any]:
    """Restore a TRUSTED checkpoint after initialization; reset episodes separately.

    Loading uses pickle for Python/NumPy RNG states. Never load untrusted files.
    The total budget may increase. Early-stopping settings may change; doing so
    resets the success streak. Older checkpoints start with a zero streak.
    """
    config = _resolve_config(config)
    validate_device(device)
    # CPU staging keeps RNG tensors and optimizer scalar state portable to MPS.
    # load_state_dict copies parameters/moments onto the agent's device.
    state = torch.load(Path(path), map_location='cpu', weights_only=False)
    if state.get('format_version') != 1:  # unknown checkpoint layout
        raise ValueError('Unsupported checkpoint format')
    require_approved_initialization(state)
    saved = _resolve_config(state['config'], checkpoint=True)
    comparable = copy.deepcopy(config)
    if config['training']['total_steps'] < saved['training']['total_steps']:  # budget may only grow
        raise ValueError('Resume total_steps cannot decrease')
    comparable['training']['total_steps'] = saved['training']['total_steps']
    same_early_stopping = comparable['early_stopping'] == saved['early_stopping']
    comparable['early_stopping'] = saved['early_stopping']
    # Apart from budget and early stopping, the config must match exactly.
    if comparable != saved:
        raise ValueError('Checkpoint configuration is incompatible with this run')
    if state['environment_steps'] > config['training']['total_steps']:  # already past the budget
        raise ValueError('Checkpoint exceeds the requested total step budget')
    agent.load_state_dict(state['agent'])
    _restore_rng_state(state['rng'])
    result = {key: state[key] for key in
              ('environment_steps', 'update_count', 'best_success_rate')}
    if config['environment'] == 'match_2d':  # matches also rank by score difference
        result['best_score_difference'] = state.get('best_score_difference', -float('inf'))
    result['early_stopping_streak'] = (state.get('early_stopping_streak', 0)
                                       if same_early_stopping else 0)
    # Carry optional provenance and evaluation context forward.
    if 'transfer_provenance' in state:
        result['transfer_provenance'] = state['transfer_provenance']
    if 'evaluation_context' in state:  # frozen evaluation suite
        result['evaluation_context'] = state['evaluation_context']
    return result


def validate_device(device: str) -> torch.device:
    """Fail early rather than silently changing the requested backend."""
    selected = torch.device(device)
    if selected.type not in ('cpu', 'cuda', 'mps'):  # unsupported backend
        raise ValueError('Supported devices are cpu, cuda, and mps')
    # CUDA must be present and the index must exist.
    if selected.type == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('CUDA was requested but is unavailable')
        if selected.index is not None and selected.index >= torch.cuda.device_count():  # no such GPU
            raise ValueError(f'CUDA device index is unavailable: {selected.index}')
    # MPS must be present; only device 0 exists.
    if selected.type == 'mps':
        if not torch.backends.mps.is_available():
            raise ValueError('MPS was requested but is unavailable in this Python process')
        if selected.index not in (None, 0):  # only the default MPS device
            raise ValueError('Only the default MPS device is supported')
    return selected


def _capture_rng_state() -> dict[str, Any]:
    """Snapshot the Python, NumPy and torch RNG states."""
    return {
        'python': random.getstate(), 'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        'mps': torch.mps.get_rng_state() if torch.backends.mps.is_available() else None,
    }


def _restore_rng_state(state: dict[str, Any]) -> None:
    """Restore RNG states saved by _capture_rng_state, warning if a GPU state can't be applied."""
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    # GPU states restore only on a matching machine.
    if state.get('cuda'):
        if torch.cuda.is_available() and len(state['cuda']) == torch.cuda.device_count():  # same GPU count
            torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])
        else:
            warnings.warn('CUDA RNG state could not be restored on this machine', RuntimeWarning)
    if state.get('mps') is not None:  # Apple GPU state
        if torch.backends.mps.is_available():  # restore if MPS exists here
            torch.mps.set_rng_state(state['mps'].cpu())
        else:
            warnings.warn('MPS RNG state could not be restored on this machine', RuntimeWarning)


def train(config: dict[str, Any], resume: Path | None = None, *,
          output_root: Path = RUNS_ROOT, device: str = 'cpu',
          evaluation_config: dict | None = None, checkpoint_steps=()) -> Path:
    """Run one experiment and return its artifact directory.

    Resume restores learning state but starts a fresh environment episode.
    total_steps is the total budget, including steps from the checkpoint.
    Timing covers this invocation's training loop, evaluation, and checkpoint
    writes, excluding setup. Resuming starts a new timing window.
    """
    from .evaluate import evaluate, evaluation_context

    config = _resolve_config(config)
    context = None
    # An explicit evaluation config freezes a shared held-out suite.
    if evaluation_config is not None:
        evaluation_config = _resolve_config(evaluation_config)
        from decision_making.cluster.pool import validate_interface
        validate_interface(config, evaluation_config)
        context = evaluation_context(evaluation_config)
    device = str(validate_device(device))
    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Seed whichever GPU backends exist.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():  # Apple GPU
        torch.mps.manual_seed(seed)

    settings = config['training']
    early = config['early_stopping']
    early_stopping_streak = 0
    stop_reason = 'total_steps_reached'
    environment_steps, update_count = 0, 0
    best_success_rate = -float('inf')
    best_score_difference = -float('inf')
    episode_return, episode_length = 0.0, 0
    transfer_provenance = None
    phase_seconds = dict(rollout=0., optimization=0., evaluation=0.)
    startup_started = time.perf_counter()
    env = evaluation_env = workers = None
    try:
        torch.set_num_threads(1)
        env = make_env(config)
        evaluation_env = make_env(evaluation_config if context is not None else config)
        # Recorded human shots used for training must not reappear in evaluation.
        if context is not None and getattr(env, 'recorded_shots', None) and getattr(evaluation_env, 'recorded_shots', None):
            training_captures = {key.split('/', 1)[0] for key in env.recorded_shots}
            evaluation_captures = {key.split('/', 1)[0] for key in evaluation_env.recorded_shots}
            if training_captures & evaluation_captures:  # shared capture session
                raise ValueError('Recorded training and held-out evaluation captures must be disjoint')
        agent = PPOAgent(env.observation_space.shape[0], env.action_space.shape[0],
                         config, device=device)
        observation, _ = env.reset(seed=seed)
        env.action_space.seed(seed)
        # Resume learning state from a checkpoint; the evaluation suite must not change.
        if resume is not None:
            restored = load_checkpoint(resume, agent, config, device=device)
            environment_steps = restored['environment_steps']
            update_count = restored['update_count']
            best_success_rate = restored['best_success_rate']
            best_score_difference = restored.get('best_score_difference', -float('inf'))
            early_stopping_streak = restored['early_stopping_streak']
            transfer_provenance = restored.get('transfer_provenance')
            previous_context = restored.get('evaluation_context')
            if (previous_context is not None or environment_steps > 0 and context is not None) and previous_context != context:  # suite changed
                raise ValueError('Resume evaluation suite changed; transfer into a fresh run instead')
        # Fast-forward step-driven schedules to the resumed step count.
        if 'serve_curriculum' in config['environment_kwargs']:
            env.training_step = environment_steps
        if config['environment_kwargs'].get('shaping'):  # shaping decays with steps
            env.shaping_step = environment_steps
        if 'curriculum' in config:  # start in the right curriculum phase
            from .curriculum import apply
            apply(env, config['curriculum'], environment_steps)
            observation, _ = env.reset(seed=seed)
        if config.get('execution', {}).get('rollout_workers', 1) > 1:  # parallel rollout workers
            from .parallel import RolloutWorkers
            workers = RolloutWorkers(config, config['execution']['rollout_workers'], environment_steps)
        run = create_run_directory(config, output_root=output_root,
                                   device=device, resumed_from=resume)
        print(f'Run directory: {run}', flush=True)
        # Record the frozen evaluation suite and any transfer provenance with the run.
        if context is not None:
            (run/'evaluation_context.json').write_text(json.dumps(context,indent=2)+'\n')
            (run/'evaluation_config.json').write_text(json.dumps(evaluation_config,indent=2)+'\n')
        checkpoints = run / 'checkpoints'
        if transfer_provenance is not None:  # run started from a transferred actor
            (run / 'transfer.json').write_text(json.dumps(transfer_provenance, indent=2) + '\n')

        def save(name):
            """Save a named checkpoint with the current training counters."""
            save_checkpoint(checkpoints / name, agent, config,
                            environment_steps=environment_steps,
                            update_count=update_count,
                            best_success_rate=best_success_rate,
                            best_score_difference=best_score_difference,
                            early_stopping_streak=early_stopping_streak,
                            transfer_provenance=transfer_provenance, evaluation_context=context)

        # Preserve the evaluated initialization if fine-tuning never improves it.
        if transfer_provenance is not None and environment_steps == 0 and context is None:
            save('best.pt')

        evaluation_settings = evaluation_config['training'] if context is not None else settings
        evaluation_seeds = range(evaluation_settings['evaluation_seed_start'],
                                 evaluation_settings['evaluation_seed_start'] + evaluation_settings['evaluation_episodes'])
        evaluation_options = ([{k:v for k,v in item.items() if k!='seed'} for item in context['schedule']]
                              if context is not None else None)
        startup_seconds = time.perf_counter()-startup_started
        initial_evaluation = None
        # Score the untrained policy first when a baseline is needed.
        if environment_steps == 0 and (context is not None or ((config['environment'] == 'match_2d' or config['interface_version'] in (5, 6)) and transfer_provenance is None)):
            rng_state = _capture_rng_state()
            try:
                phase_start = time.perf_counter()
                initial_evaluation = evaluate(agent, evaluation_env, evaluation_seeds, **({'options_schedule':evaluation_options} if context is not None else {}))
            finally:
                _restore_rng_state(rng_state)
            phase_seconds['evaluation'] += time.perf_counter()-phase_start
            best_success_rate = initial_evaluation['success_rate']
            best_score_difference = initial_evaluation.get('mean_score_difference', -float('inf'))
            save('best.pt')
            (run / 'initial_evaluation.json').write_text(json.dumps(initial_evaluation, indent=2) + '\n')
        starting_steps = environment_steps
        started = time.perf_counter()

        def timing():
            """Return elapsed time, throughput and estimated time remaining."""
            elapsed = time.perf_counter() - started
            session_steps = environment_steps - starting_steps
            rate = session_steps / elapsed if elapsed > 0 else 0.0
            remaining = max(0, settings['total_steps'] - environment_steps)
            return dict(elapsed_seconds=elapsed, steps_per_second=rate,
                        estimated_remaining_seconds=(remaining / rate if rate > 0 else None))

        with (run / 'metrics.csv').open('a', newline='') as stream:
            fields = metric_fields(config)
            writer = csv.DictWriter(stream, fieldnames=fields)
            if initial_evaluation is not None:  # log the baseline as step 0
                writer.writerow(dict(environment_steps=0, update_count=0, **initial_evaluation))
                stream.flush()
            # Log a transferred actor's evaluation as step 0.
            if transfer_provenance is not None and environment_steps == 0 and context is None:
                # Supervised closed-loop reports retain diagnostic fields that
                # are not PPO CSV columns. Keep the full report in provenance;
                # project only the initialization row onto the CSV schema.
                baseline = dict(transfer_provenance['evaluation']['transferred_policy'])
                if 'rejection_rate' in baseline:  # supervised reports name it differently
                    baseline.setdefault('command_rejection_rate', baseline['rejection_rate'])
                writer.writerow(dict(environment_steps=0, update_count=0,
                                     **{key: value for key, value in baseline.items()
                                        if key in fields and key not in ('environment_steps', 'update_count')}))
                stream.flush()
            # Main PPO loop: collect a rollout, update, evaluate and checkpoint.
            while environment_steps < settings['total_steps']:
                # A resumed run may already satisfy early stopping.
                if (early['enabled'] and environment_steps >= early['minimum_steps']
                        and early_stopping_streak >= early['consecutive_evaluations']):
                    stop_reason = 'target_success_rate_reached'
                    break
                steps = min(config['ppo']['rollout_steps'],
                            settings['total_steps'] - environment_steps)
                curriculum_info = None
                # Advance the curriculum phase for this rollout.
                if 'curriculum' in config:
                    from .curriculum import apply
                    phase_index, phase_settings = apply(env, config['curriculum'], environment_steps)
                    if workers is not None:  # workers apply it themselves
                        workers.set_progress(environment_steps)
                    curriculum_info = dict(environment_steps=environment_steps, phase=phase_index, **phase_settings)
                phase_start = time.perf_counter()
                # Collect in parallel workers or in the local environment.
                if workers is not None:
                    completed = workers.collect(agent, steps)
                else:
                    observation, episode_return, episode_length, completed = collect_rollout(
                        agent, env, observation, episode_return, episode_length, steps)
                if curriculum_info is not None:  # log this phase's episodes
                    curriculum_info['episodes'] = completed
                    with (run/'curriculum.jsonl').open('a') as phase_log:
                        phase_log.write(json.dumps(curriculum_info)+'\n')
                phase_seconds['rollout'] += time.perf_counter()-phase_start
                phase_start = time.perf_counter()
                metrics = agent.update()
                phase_seconds['optimization'] += time.perf_counter()-phase_start
                environment_steps += steps
                update_count += 1
                row = dict(environment_steps=environment_steps, update_count=update_count,
                           completed_episodes=len(completed), **metrics)
                if curriculum_info is not None and config['environment'] == 'patricks_env':  # 1-based phase column
                    row['curriculum_phase'] = phase_index + 1
                # Optional diagnostics: policy noise, training reward totals and raw episodes.
                if settings.get('diagnostics',False):
                    std = agent.network.log_std.detach().exp()
                    row.update(raw_std_min=float(std.min()),raw_std_max=float(std.max()))
                    for key in ('task_reward_total', 'rejection_penalty_total', *INCOMING_REWARD_TOTALS):  # mean of each reward term
                        values = [e[key] for e in completed if key in e]
                        if values:  # term present this rollout
                            row['training_mean_'+key] = float(np.mean(values))
                    if completed:  # append raw episodes to the log
                        with (run/'training_episodes.jsonl').open('a') as episode_log:
                            episode_log.write(json.dumps(dict(environment_steps=environment_steps,
                                update_count=update_count, episodes=completed))+'\n')
                if completed:  # training episode averages
                    row['mean_episode_return'] = float(np.mean([e['return'] for e in completed]))
                    row['mean_episode_length'] = float(np.mean([e['length'] for e in completed]))
                # Evaluate the final model even when the last update is off cadence.
                if (update_count % settings['evaluate_every_updates'] == 0
                        or environment_steps == settings['total_steps']):
                    rng_state = _capture_rng_state()
                    try:
                        phase_start = time.perf_counter()
                        evaluation = evaluate(agent, evaluation_env, evaluation_seeds, **({'options_schedule':evaluation_options} if context is not None else {}))
                    finally:
                        _restore_rng_state(rng_state)
                    phase_seconds['evaluation'] += time.perf_counter()-phase_start
                    row.update(evaluation)
                    # Count only evaluations at/after the minimum training budget.
                    if (early['enabled'] and environment_steps >= early['minimum_steps']
                            and evaluation['success_rate'] >= early['target_success_rate']):
                        early_stopping_streak += 1
                    else:
                        early_stopping_streak = 0
                    score_difference = evaluation.get('mean_score_difference', -float('inf'))
                    improved = evaluation['success_rate'] > best_success_rate
                    if config['environment'] == 'match_2d':  # break success ties on score difference
                        improved = (evaluation['success_rate'], score_difference) > (best_success_rate, best_score_difference)
                    if improved:  # new best checkpoint
                        best_success_rate = evaluation['success_rate']
                        best_score_difference = score_difference
                        save('best.pt')
                if update_count % settings['checkpoint_every_updates'] == 0:  # periodic checkpoints
                    save('latest.pt')
                    save(f'step_{environment_steps:09d}.pt')
                if any(environment_steps - steps < target <= environment_steps for target in checkpoint_steps):  # requested snapshot step crossed
                    save(f'step_{environment_steps:09d}.pt')
                row.update(timing())
                writer.writerow(row)
                stream.flush()
                eta = row['estimated_remaining_seconds']
                eta_text = f'{eta / 60:.1f}min' if eta is not None else 'unavailable'
                print(f"Update {update_count}: steps={environment_steps}/{settings['total_steps']} "
                      f"actor_loss={metrics['actor_loss']:.4g} "
                      f"critic_loss={metrics['critic_loss']:.4g} "
                      f"success_rate={row.get('success_rate', 'not evaluated')} "
                      f"elapsed={row['elapsed_seconds'] / 60:.1f}min "
                      f"steps/s={row['steps_per_second']:.1f} "
                      f"eta={eta_text}", flush=True)
                # Stop once enough consecutive evaluations hit the target.
                if (early['enabled']
                        and early_stopping_streak >= early['consecutive_evaluations']):
                    stop_reason = 'target_success_rate_reached'
                    break
        save('latest.pt')
        final_timing = timing()
        summary = dict(phase_seconds=phase_seconds, startup_seconds=startup_seconds, stop_reason=stop_reason, environment_steps=environment_steps,
                       elapsed_seconds=final_timing['elapsed_seconds'],
                       steps_per_second=final_timing['steps_per_second'],
                       session_environment_steps=environment_steps - starting_steps,
                       update_count=update_count, early_stopping_streak=early_stopping_streak,
                       best_success_rate=(best_success_rate if math.isfinite(best_success_rate) else None))
        # Add serve-practice episode counts to the summary.
        if 'serve_curriculum' in config['environment_kwargs']:
            summary['episode_modes'] = workers.mode_counts if workers is not None else env.mode_counts
        if workers is not None and 'practice_placement' in config['environment_kwargs']:  # placement counts
            summary['practice_placement'] = workers.placement_counts
        if workers is not None and 'late_practice_probability' in config['environment_kwargs']:  # late-practice counts
            summary['late_episode_modes'] = workers.late_counts
        (run / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(f"Training stopped: {stop_reason}; "
              f"elapsed={final_timing['elapsed_seconds'] / 60:.1f}min; latest checkpoint saved.",
              flush=True)
        return run
    finally:
        # Close whatever was created, even after an error.
        if workers is not None:
            workers.close()
        if evaluation_env is not None:  # held-out evaluation table
            evaluation_env.close()
        if env is not None:  # training table
            env.close()


def main() -> None:
    """Parse the command line and run one training experiment."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG,
                        help='JSON experiment configuration, including seed')
    parser.add_argument('--resume', type=Path,
                        help='Trusted checkpoint; continue in a new run directory')
    parser.add_argument('--output-root', type=Path, default=RUNS_ROOT,
                        help='Parent directory for isolated experiment runs')
    parser.add_argument('--evaluation-config', type=Path, help='Explicit shared evaluation config; frozen in checkpoints')
    parser.add_argument('--device', default='cpu',
                        help='PyTorch device: cpu, mps, or cuda:0')
    args = parser.parse_args()
    train(load_config(args.config), resume=args.resume,
          output_root=args.output_root, device=args.device,
          evaluation_config=load_config(args.evaluation_config) if args.evaluation_config else None)


# Run as a script.
if __name__ == '__main__':
    main()

# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Opt-in hardware curriculum. Speeds are launch speeds, not arrival speeds."""
import numpy as np
from decision_making.hardware.observations import PositionHistory

SCENARIOS = {'ordinary', 'fast', 'possession', 'recovery'}
SLOW_FEEDS = {
    'very_slow': ((.12, .30), (.34, .68)),
    'slow': ((.30, .60), (.48, .75)),
}
FAST_BANDS = ((1.4, 2.933333333333333), (2.933333333333333, 4.466666666666667),
              (4.466666666666667, 6.0))


def scenario_schedule(mixture, count, shot_mixture=None):
    """Largest-remainder allocation, nested to preserve scenario proportions."""
    def allocate(weights, n):
        """Split n episodes by weight, giving leftovers to the largest remainders."""
        w = np.asarray(weights, dtype=float)
        raw = w/w.sum()*n
        counts = np.floor(raw).astype(int)
        # Hand out the remaining episodes by largest fractional part.
        for i in np.argsort(-(raw-counts), kind='stable')[:n-int(counts.sum())]:
            counts[i] += 1
        return counts
    validate_mixture(mixture, slow_feeds=True)
    shots = shot_mixture or {'direct': .4, 'left_bank': .3, 'right_bank': .3}
    result = []
    # Expand each scenario's share into schedule entries.
    for kind, n in zip(mixture, allocate(list(mixture.values()), count)):
        # Possession and recovery need no shot type.
        if kind in ('possession', 'recovery'):
            result.extend([dict(scenario=kind) for _ in range(n)])
            continue
        # Slow feeds are always direct shots.
        if kind in SLOW_FEEDS:
            result.extend([dict(scenario=kind, shot_type='direct') for _ in range(n)])
            continue
        bands = allocate([1, 1, 1], n) if kind == 'fast' else [n]
        # Fast feeds split evenly over three speed bands, then by shot type.
        for band, band_count in enumerate(bands):
            # Split each band across shot types.
            for shot, shot_count in zip(shots, allocate(list(shots.values()), band_count)):
                # One entry per episode.
                for _ in range(shot_count):
                    entry = dict(scenario=kind, shot_type=shot)
                    # Tag fast entries with their speed band.
                    if kind == 'fast':
                        entry['fast_band'] = band
                    result.append(entry)
    np.random.default_rng(0).shuffle(result)
    return result


def validate_mixture(mixture, *, slow_feeds=False):
    """Raise ValueError unless the scenario weights are valid."""
    allowed = SCENARIOS | SLOW_FEEDS.keys() if slow_feeds else SCENARIOS
    # Known scenarios, finite nonnegative weights, positive total.
    if (not isinstance(mixture, dict) or not mixture or set(mixture) - allowed
            or not all(np.isfinite(v) and v >= 0 for v in mixture.values())
            or sum(mixture.values()) <= 0):
        raise ValueError('Invalid scenario_mixture')


def operating_bounds(workspace):
    """Shrink the workspace bounds by the safety margin."""
    # Require explicit bounds and margin.
    if not isinstance(workspace, dict) or set(workspace) != {'bounds_m', 'margin_m'}:
        raise ValueError('workspace requires explicit bounds_m and margin_m')
    bounds = np.asarray(workspace['bounds_m'], dtype=float)
    margin = workspace['margin_m']
    # Bounds must be finite 2x2 and the margin nonnegative.
    if (bounds.shape != (2, 2) or not np.isfinite(bounds).all()
            or not np.isscalar(margin) or not np.isfinite(margin) or margin < 0):
        raise ValueError('Invalid workspace bounds or margin')
    result = bounds + np.array([margin, -margin])
    # The margin must leave some area.
    if np.any(result[:, 0] >= result[:, 1]):
        raise ValueError('Workspace margin leaves no operating area')
    return result


def sample_slow_feed(env, rng, kind, mallet, speed):
    """Sample a slow direct feed the gantry can reach in time from the mallet's start."""
    speed_range, launch_y = SLOW_FEEDS[kind]
    speed = rng.uniform(*speed_range) if speed is None else float(speed)
    # The speed must lie in the feed's band.
    if not speed_range[0] <= speed < speed_range[1]:
        raise ValueError('Launch speed must fit the slow feed band')
    sampler = env.shot_sampler
    lead_time = env.frame_skip * env.dt
    # Retry proposals up to the sampler's attempt limit.
    for rejected in range(sampler.max_attempts):
        position = np.array([rng.uniform(sampler.radius+.01, sampler.width-sampler.radius-.01),
                             rng.uniform(*launch_y)])
        target = rng.uniform(*env.bounds[0])
        direction = np.array([target-position[0], env.defense_y-position[1]])
        velocity = speed * direction / np.linalg.norm(direction)
        # Arrival must allow at least 0.5 s and finish within the feed window.
        if not .5 <= (env.defense_y-position[1]) / velocity[1] <= env.slow_feed_seconds - 1.:
            continue
        trace = sampler.trace(position, velocity, defense_y=env.defense_y,
                              seconds=env.slow_feed_seconds - 1.)
        # Require a direct shot crossing inside the mallet's X range.
        if (trace is None or trace['shot_type'] != 'direct' or trace['arrival_seconds'] < .5
                or not env.bounds[0, 0] <= trace['crossing_x'] <= env.bounds[0, 1]):
            continue
        env.xy_motion.reset(mallet)
        # Accept if the gantry reaches the crossing before the puck.
        if (env.xy_motion.command((trace['crossing_x'], env.defense_y))
                and env.xy_motion.duration + lead_time <= trace['arrival_seconds']):
            return position, velocity, speed, dict(trace, proposal_rejections=rejected,
                gantry_travel_seconds=env.xy_motion.duration, episode_seconds=env.slow_feed_seconds)
    raise ValueError(f'Could not sample a playable {kind} shot at {speed:.3f} m/s')


def reset_scenario(env, seed, options):
    """Initialize a physical drill without the legacy incoming-only reset checks."""
    import gymnasium as gym
    gym.Env.reset(env, seed=seed)
    options = dict(options or {})
    # Reject unknown reset options.
    if set(options) - {'scenario', 'shot_type', 'fast_band', 'launch_speed', 'possession_mode'}:
        raise ValueError('Scenario resets accept scenario, shot_type, fast_band and launch_speed only')
    rng = env.np_random
    kinds = list(env.scenario_mixture)
    weights = np.array(list(env.scenario_mixture.values()), dtype=float)
    kind = options.get('scenario') or rng.choice(kinds, p=weights/weights.sum())
    slow = kind in SLOW_FEEDS and env.slow_feed_seconds is not None
    # Reject unknown scenarios.
    if kind not in SCENARIOS and not slow:
        raise ValueError('Unknown scenario')
    # Possession needs env support.
    if kind == 'possession' and not getattr(env, 'supports_possession', False):
        raise ValueError('Possession requires a supported 2D environment')
    # Recovery needs env support.
    if kind == 'recovery' and not getattr(env, 'supports_recovery', False):
        raise ValueError('Recovery requires return_2d')
    possession_mode = options.get('possession_mode')
    # possession_mode only applies to possession.
    if possession_mode is not None and (kind != 'possession' or possession_mode not in ('stationary','drifting')):
        raise ValueError('Invalid possession_mode')
    env.scenario_stats = dict(contact_count=0, command_count=0, rejected_commands=0,
                              clearance_time=None, incoming_speed=None)
    env._contact_active = False
    env._preparing = True
    mallet = np.array([rng.uniform(*env.bounds[0]), env.defense_y])
    band = None
    metadata = {}
    # Place the puck by scenario: slow feed, launched shot, or possession/recovery.
    if slow:
        # Slow feeds are direct-only.
        if options.get('shot_type', 'direct') != 'direct' or 'fast_band' in options:
            raise ValueError('Slow feeds support direct shots only')
        position, velocity, speed, metadata = sample_slow_feed(
            env, rng, kind, mallet, options.get('launch_speed'))
        shot = 'direct'
        env.physics.reset(puck_position=position, puck_velocity=velocity, mallet_position=mallet)
        env.xy_motion.reset(mallet)
    elif kind in ('ordinary', 'fast'):
        band = int(options.get('fast_band', rng.integers(3))) if kind == 'fast' else None
        # Fast band index must be 0 to 2.
        if band is not None and band not in range(3):
            raise ValueError('fast_band must be 0, 1 or 2')
        speed = rng.uniform(.6, 1.4) if band is None else rng.uniform(
            np.nextafter(FAST_BANDS[band][0], np.inf), FAST_BANDS[band][1])
        # An explicit launch speed must fit its band.
        if 'launch_speed' in options:
            speed = float(options['launch_speed'])
            lo, hi = (.6, 1.4) if band is None else FAST_BANDS[band]
            # Reject speeds outside the band.
            if not np.isfinite(speed) or not lo <= speed <= hi or (band is not None and speed <= lo):
                raise ValueError('launch_speed must fit the selected speed band')
        mixture = env.shot_sampler.mixture if env.shot_sampler else {'direct': .4, 'left_bank': .3, 'right_bank': .3}
        shot = options.get('shot_type') or rng.choice(list(mixture), p=np.array(list(mixture.values()))/sum(mixture.values()))
        # Only direct and single-bank shots.
        if shot not in ('direct', 'left_bank', 'right_bank'):
            raise ValueError('Hardware scenarios support direct/left_bank/right_bank')
        radius = float(env.physics.model.geom('puck_geom').size[0])
        width = float(2*env.physics.model.geom('table').size[0])
        position = np.array([rng.uniform(radius+.01, width-radius-.01), rng.uniform(*env.scenario_launch_y)])
        target = rng.uniform(radius, width-radius)
        # Banks aim at the target's mirror image across a side rail.
        if shot == 'left_bank':
            target = 2*radius-target
        elif shot == 'right_bank':
            target = 2*(width-radius)-target
        direction = np.array([target-position[0], env.defense_y-position[1]])
        velocity = speed*direction/np.linalg.norm(direction)
        # No reachability/arrival-time rejection: difficult placements stay in the suite.
        env.physics.reset(puck_position=position, puck_velocity=velocity, mallet_position=mallet)
        env.xy_motion.reset(mallet)
    else:
        # These scenarios take no incoming-shot options.
        if any(k in options for k in ('fast_band', 'shot_type', 'launch_speed')):
            raise ValueError('Possession/recovery do not accept incoming-shot options')
        shot = kind
        speed = 0.
        # Retry random placements until a legal one is found.
        for attempt in range(100):
            position = rng.uniform(env.bounds[:, 0], env.bounds[:, 1])
            mallet = rng.uniform(env.bounds[:, 0], env.bounds[:, 1])
            # Possession: puck at rest or drifting, away from the mallet.
            if kind == 'possession':
                # Resample if the puck starts on the mallet.
                if np.linalg.norm(position-mallet) <= env.contact_radius+.015:
                    continue
                stationary = (possession_mode == 'stationary' if possession_mode is not None
                              else rng.random() < getattr(env, 'possession_stationary_probability', .5))
                speed = 0. if stationary else rng.uniform(.02, .35)
                angle = rng.uniform(-np.pi, np.pi)
                velocity = speed*np.array([np.cos(angle), np.sin(angle)])
                env.physics.reset(puck_position=position, puck_velocity=velocity, mallet_position=mallet)
                env.xy_motion.reset(mallet)
                break
            # A short, low-energy physical strike, followed until separation.
            angle = rng.uniform(np.pi/4, 3*np.pi/4)
            direction = np.array([np.cos(angle), np.sin(angle)])
            mallet = position-direction*(env.contact_radius+.008)
            target = mallet+direction*.025
            # Both the strike start and end must be in the workspace.
            if np.any(mallet < env.bounds[:, 0]) or np.any(mallet > env.bounds[:, 1]) or np.any(target < env.bounds[:, 0]) or np.any(target > env.bounds[:, 1]):
                continue
            env.physics.reset(puck_position=position, puck_velocity=(0., 0.), mallet_position=mallet)
            env.xy_motion.reset(mallet)
            env.xy_motion.command(target)
            touched = False
            # Follow the strike for up to 1 s until the puck separates.
            for _ in range(int(1./env.dt)):
                env._advance()
                contact = env._contact()
                touched = touched or contact
                s = env.physics.get_state()
                # Stop once the puck has left the mallet inside the workspace.
                if touched and not contact:
                    puck = np.array([s['puck_x'], s['puck_y']])
                    # Only accept a separation inside the workspace.
                    if np.all(puck >= env.bounds[:, 0]) and np.all(puck <= env.bounds[:, 1]):
                        break
            else:
                continue
            # Accept a clean separation and record its speed.
            if touched and not contact and np.all(puck >= env.bounds[:, 0]) and np.all(puck <= env.bounds[:, 1]):
                speed = float(np.hypot(s['puck_vx'], s['puck_vy']))
                break
        else:
            raise ValueError('Workspace cannot produce requested possession/recovery scenario')
    env.physics.data.time = 0.
    env.puck_history = PositionHistory()
    env.mode, env.outcome, env._finished = 'intercept', None, False
    env.shot_started = env.next_shot_at = 0.
    env.shot_counts = {'contact': 0, 'miss': 0, 'timeout': 0}
    env.shot_results = []
    env.shot_metadata = dict(metadata, scenario=kind, shot_type=shot, launch_speed=float(speed), fast_band=band)
    # Record whether the possession puck was moving.
    if kind == 'possession':
        env.shot_metadata['possession_mode'] = 'stationary' if speed == 0 else 'drifting'
    # Record the curriculum phase when one is active.
    if hasattr(env, 'curriculum_phase'):
        env.scenario_stats['curriculum_phase'] = env.curriculum_phase
    env._preparing = False
    return env._observation(), env._info()

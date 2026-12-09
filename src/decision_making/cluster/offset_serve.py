# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Frozen matched serve geometry study. Coordinates and displacements are in metres."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from decision_making.hardware.actions import decode_timed_action
from decision_making.rl.evaluate import load_agent
from decision_making.rl.match_events import MatchEvents
from decision_making.rl.train_ppo import make_env
from .moving_defender import ARMS, PARENT, SEEDS, STEPS, shard as historical_shard
from .timed_reward_study import load, write

START = 903701000
GAPS = (1, 5, 10)
BEARINGS = (-30, 0, 30)
NAMES = ['fixed'] + [f'{arm}-{seed}' for arm in ('parent', *ARMS) for seed in SEEDS]


def digest(path):
    """SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases(env, start=START):
    """Build 900 matched serves: 50 seeds x 3 gaps x 3 bearings x 2 defender sides."""
    radius = sum(float(env.physics.model.geom(g).size[0]) for g in ('puck_geom', 'mallet_geom'))
    margin = (radius + max(GAPS)/100) * .5
    low, high = env.serve_x_bounds
    assert low + margin < high - margin
    rows = []
    # One mallet x and defender x per seed
    for i in range(50):
        seed = start + i
        rng = np.random.default_rng(seed)
        x = rng.uniform(low + margin, high - margin)
        left = rng.uniform(max(env.opponent_bounds[0, 0], 2*env.center_x-env.opponent_bounds[0, 1]), env.center_x)
        paddle = [x, env.park[1]]
        # Place the puck at each gap (cm) and bearing from the mallet
        for gap in GAPS:
            for bearing in BEARINGS:
                a = math.radians(bearing)
                puck = [x + (radius + gap/100)*math.sin(a), paddle[1] + (radius + gap/100)*math.cos(a)]
                assert np.all(env.bounds[:, 0] <= puck) and np.all(puck <= env.bounds[:, 1])
                # Defender on the left and mirrored to the right
                for side, dx in [('left', left), ('right', 2*env.center_x-left)]:
                    rows.append(dict(seed=seed, gap_cm=gap, bearing=bearing, side=side,
                                     paddle=paddle, puck=puck, defender=[dx, env.opponent_park[1]]))
    return rows


def fixed_action(env, x, timing):
    """Normalized timed action: straight forward to the far limit at the mallet's x."""
    return np.array([2*(x-env.bounds[0, 0])/np.ptp(env.bounds[0])-1, 1., 0., 0., timing])


def fixed_timing(env, starts):
    """Find the shortest arrival time the fixed stroke can use from every start."""
    # Search in normalized action coordinates using the same decoder as env.step.
    def feasible(t):
        """True if the planner accepts the stroke from every start."""
        for x, y in starts:
            env.motion.reset((x, y))
            action = fixed_action(env, x, t)
            target = decode_timed_action(action, env.bounds, env.limits.max_speed, env.arrival_time_range_s)
            # Any rejected start makes this timing infeasible
            if not env.motion.command(target):
                return False
        return True
    lo, hi = -1., 1.
    # Slowest must work; if fastest works use it
    if not feasible(hi):
        raise ValueError('Forward limit is unreachable within the actor arrival-time range')
    if feasible(lo):
        return lo
    # Bisect to the earliest feasible timing
    for _ in range(42):
        mid = (lo + hi)/2
        if feasible(mid):  # Feasible: try earlier; else later
            hi = mid
        else:
            lo = mid
    return hi


class Approach(MatchEvents):
    """Match events plus the mallet's lateral approach and the first shot's angle."""
    def __init__(self, env):
        """Collect the rail, corner, nub and opponent geoms that end a shot."""
        super().__init__(env)
        self.obstacles = {i for i in range(env.physics.model.ngeom)
                          if env.physics.model.geom(i).name.startswith(('rail_', 'corner_', 'nub_'))}
        self.obstacles.add(self.opponent)

    def reset(self, server):
        """Clear the per-serve approach and shot measurements."""
        super().reset(server)
        self.nearest = math.inf
        self.displacement = 0.
        self.first_touch_seen = self.shot_finished = False
        self.angle = None

    def tick(self, before, state, robot_touch, goal):
        """Track approach before the first touch, then the shot angle until the puck hits something."""
        events = super().tick(before, state, robot_touch, goal)
        # Before the first touch: mallet x offset at the closest approach
        if not self.first_touch_seen:
            # Seed the nearest distance from the first frame
            if math.isinf(self.nearest):
                self.nearest = math.hypot(before['mallet_x']-before['puck_x'], before['mallet_y']-before['puck_y'])
            distance = math.hypot(state['mallet_x']-state['puck_x'], state['mallet_y']-state['puck_y'])
            # New closest approach (or the touch itself)
            if distance < self.nearest or robot_touch:
                self.nearest = distance
                self.displacement = state['mallet_x'] - self.env.park[0]
            self.first_touch_seen = robot_touch
        # After the touch: follow the shot until the puck hits a rail or the opponent
        if self.first_touch_seen and not self.shot_finished:
            for c in self.env.physics.data.contact:
                # Puck touching an obstacle ends the shot
                if c.dist <= 0 and self.puck in (c.geom1, c.geom2) and self.obstacles.intersection((c.geom1, c.geom2)):
                    self.shot_finished = True
            # Record heading while moving; the shot ends when the mallet lets go
            if not self.shot_finished:
                vx, vy = state['puck_vx'], state['puck_vy']
                if math.hypot(vx, vy) > 1e-6:  # Angle only for a moving puck
                    self.angle = math.degrees(math.atan2(vx, vy))
                self.shot_finished = not self.env._robot_contact
        return events


def attempt(agent, env, case, timing):
    """Play one serve case with the actor (or the fixed stroke if agent is None)."""
    options = dict(serve_practice=True, practice_paddle_x=case['paddle'][0],
                   practice_defender_x=case['defender'][0], puck_position=case['puck'])
    obs, info = env.reset(seed=case['seed'], options=options)
    centers = [[info['state'][f'{obj}_{axis}'] for axis in 'xy'] for obj in ('mallet', 'puck', 'opponent')]
    np.testing.assert_allclose(centers, [case[k] for k in ('paddle', 'puck', 'defender')], rtol=0, atol=1e-12)
    action = fixed_action(env, case['paddle'][0], timing)
    # Step until the episode ends
    while True:
        obs, _, terminal, truncated, info = env.step(action if agent is None else agent.predict(obs))
        if terminal or truncated:  # Goal, timeout or truncation
            break
    return dict(**case, actual_centers=centers, contact=int(env.events.first_touch_seen),
                crossing=int(bool(env.events.count['opening_crossing'])), goal=int(info['goal']=='opponent'),
                approach_x=env.events.displacement, angle_deg=env.events.angle, rejected=info['rejected_commands'])


def shard(job):
    """Run a subset of cases in a worker process on the v6 20 ms interface."""
    path, fixed, timing, subset = job
    torch.set_num_threads(1)
    agent, cfg = load_agent(path)
    env = make_env(cfg)
    try:
        assert env.observation_space.shape == (16,) and env.action_space.shape == (5,)
        assert env.command_interval_ms == 20 and math.isclose(env.frame_skip*env.dt, .02)
        env.events = Approach(env)
        return [attempt(None if fixed else agent, env, case, timing) for case in subset]
    finally:
        env.close()


def prepare(source, output, pool):
    """Verify every actor, replay the parents, calibrate the fixed stroke and freeze the manifest."""
    assert (source/'report.md').is_file()
    hashes = load(output/'checkpoint_hashes.json')
    catalog = {}
    # Catalog the parent and both arms' final checkpoints for each seed
    for seed in SEEDS:
        folder = source/'parents'/str(seed)
        manifest = load(folder/'manifest.json')
        for arm in ('parent', *ARMS):
            # Parent from its manifest; arms from their final checkpoint
            if arm == 'parent':
                path = Path(manifest['parent'])
            else:
                path, = (source/arm/str(seed)).glob(f'*/checkpoints/step_{STEPS[-1]:09d}.pt')
            sha = digest(path)
            assert sha == hashes[f'{arm}-{seed}']
            ck = torch.load(path, map_location='cpu', weights_only=False)
            assert ck['config']['seed'] == seed and ck['environment_steps'] == (PARENT if arm=='parent' else STEPS[-1])
            # Parents must reproduce their recorded stationary drill results
            if arm == 'parent':
                assert sha == manifest['sha256']
                jobs = [(path, 'historical', 0., range(i, min(i+13, 100))) for i in range(0, 100, 13)]
                replay = [r for group in pool.map(historical_shard, jobs) for r in group]
                reference = load(folder/'historical_0.json')
                # Same starts and the same contact, crossing and goal counts
                for actual, expected in zip(replay, reference, strict=True):
                    assert (actual['seed'], actual['side']) == (expected['seed'], expected['side'])
                    np.testing.assert_allclose(actual['initial_positions'], expected['initial_positions'],
                                               rtol=0, atol=1e-12)
                    for event in ('opening_contact', 'opening_crossing', 'goals'):
                        assert actual['counts'].get(event, 0) == expected['counts'].get(event, 0), (
                            seed, actual['seed'], actual['side'], event)
                # Seed 602 also matches its known totals
                if seed == 602:
                    assert [sum(r['counts'].get(k, 0) for r in replay) for k in ('opening_contact','opening_crossing','goals')] == [100,100,11]
                write(output/f'replay-{seed}.json', replay)
            config = ck['config']['environment_kwargs'].copy()
            config.pop('drill_schedule', None)
            # All actors must share one environment config (ignoring drills)
            if catalog:
                assert config == common_config
            else:
                common_config = config
            catalog[f'{arm}-{seed}'] = dict(path=str(path.resolve()), sha256=sha)
    catalog['fixed'] = catalog['parent-602']
    path = catalog['fixed']['path']
    _, cfg = load_agent(path)
    env = make_env(cfg)
    try:
        rows = cases(env)
        timing = fixed_timing(env, [r['paddle'] for r in rows[::18]])
        env.events = Approach(env)
        far = next(r for r in rows if r['gap_cm']==10 and r['bearing']==0)
        assert attempt(None, env, far, timing)['contact'], 'Fixed stroke misses far centered puck'
        duration = decode_timed_action(fixed_action(env, far['paddle'][0], timing), env.bounds,
                                       env.limits.max_speed, env.arrival_time_range_s)[4]
    finally:
        env.close()
    # Serial and per-case parallel runs must give identical trials
    for fixed in (True, False):
        subset = rows[::301]
        serial = shard((path, fixed, timing, subset))
        parallel = [r for group in pool.map(shard, [(path, fixed, timing, [r]) for r in subset]) for r in group]
        assert serial == parallel, 'Worker count changed a trial'
    write(output/'manifest.json', dict(controllers=catalog, cases=rows, timing=timing, stroke_seconds=duration))


def evaluate(output, index, pool):
    """Run all 900 cases for one controller (the index picks from NAMES)."""
    manifest = load(output/'manifest.json')
    name = NAMES[index]
    actor = manifest['controllers'][name]
    assert digest(Path(actor['path'])) == actor['sha256']
    rows = manifest['cases']
    jobs = [(actor['path'], name=='fixed', manifest['timing'], rows[i:i+15]) for i in range(0, len(rows), 15)]
    results = [r for group in pool.map(shard, jobs) for r in group]
    assert len(results) == 900
    write(output/f'{name}.json', results)


# Run as a script
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare','evaluate','report'))
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('index', type=int, nargs='?', default=0)
    args = parser.parse_args()
    # Report runs locally; prepare and evaluate use 8 workers
    if args.stage == 'report':
        from .offset_serve_report import report
        report(args.output)
    else:
        with ProcessPoolExecutor(8, mp_context=mp.get_context('spawn')) as pool:
            if args.stage == 'prepare':  # Prepare once, then evaluate per controller
                prepare(args.source, args.output, pool)
            else:
                evaluate(args.output, args.index, pool)

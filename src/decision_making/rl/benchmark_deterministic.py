# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Run paired deterministic and exported RL controllers through one return drill."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from decision_making.hardware.policy import Policy
from decision_making.rl.return_2d_env import Return2DEnv
from refactor.air_hockey_control.planner import Planner, Play, Table


class BenchmarkEnv(Return2DEnv):
    """Pass physical MOVE requests to the existing return drill and motion model."""
    def step_move(self, target):
        """Step the drill with an explicit MOVE request instead of a policy action."""
        self.move = target
        return self.step(np.zeros(self.action_space.shape))

    def _action_target(self, action):
        """Use the stored MOVE request as the target."""
        return self.move

    def _command(self, target):
        """Send the MOVE, or skip commanding when there is none."""
        # No request this decision: leave the current move running.
        if target is None:
            self._capture_policy_request = False
            return True
        return super()._command(target)


def feeds(seeds):
    """Use the same explicit initial conditions for every contender."""
    # Jitter each feed per seed so contenders see identical starts.
    for seed in seeds:
        rng = np.random.default_rng(seed)
        # Straight, banked and stalled feeds.
        for name, x, y, vx, vy in (
            ('straight', .33, .85, 0., -.65),
            ('incoming_left_bank', .14, .90, -.48, -.58),
            ('incoming_right_bank', .5164, .90, .48, -.58),
            ('stalled_center', .33, .43, 0., 0.),
            ('stalled_left', .12, .43, 0., 0.),
            ('stalled_right', .5364, .43, 0., 0.),
        ):
            yield seed, name, (x + rng.uniform(-.015, .015), y + rng.uniform(-.03, .03)), (vx, vy)


def make_play(env, tick):
    """Build the deterministic planner for this table and gantry."""
    model = env.physics.model
    width, length = 2*model.geom('table').size[:2]
    # Independent simulator-side approximation of the MuJoCo contacts.
    table = Table(float(width), float(length), float(model.geom('puck_geom').size[0]),
                  float(model.geom('mallet_geom').size[0]),
                  env.physics.goal_puck_center_bounds('rail_end_pos'), .14, (.49, .49), .6, .08,
                  (.65, .95, 1.25))
    limit = env.limits
    return Play(Planner(table, env.bounds, limit.max_speed, (
        limit.max_acceleration, limit.max_acceleration_x, limit.max_acceleration_y), tick))


def episode(env, policy, feed, tick):
    """Run one feed with the deterministic planner (policy None) or a policy."""
    seed, kind, position, velocity = feed
    x = float(env.bounds[0].mean())
    # Reset accepts incoming feeds. Set an exact stationary state before any physics step.
    env.reset(seed=seed, options=dict(puck_position=position,
                                     puck_velocity=velocity if velocity[1] else (0., -1e-6),
                                     mallet_x=x))
    # Stalled feeds are reset with zero puck velocity.
    if velocity[1] == 0.:
        env.physics._set_velocity('puck_y', 0.)
    play = make_play(env, tick) if policy is None else None
    cadence = tick if play else policy.meta['control_period']
    next_decision = 0.
    selected = []
    # Step until the drill ends, deciding at the controller's cadence.
    while True:
        now = float(env.physics.data.time)
        puck, mallet = env._sensor_values()
        # Feed the planner the newest puck sighting.
        if play:
            play.observe(puck, now)
        request = decision = None
        # Time for a new decision.
        if now >= next_decision - 1e-8:
            next_decision += cadence
            # Deterministic planner: pick a shot and its next MOVE.
            if play:
                def settled(target):
                    """True once the mallet sits at target and is nearly still."""
                    return math.dist(mallet[:2], target) <= .0005 and math.hypot(*mallet[2:]) < .001

                decision = play.decide(puck, mallet, now, now, 0.,
                                       min(1.5, env.episode_seconds-now), settled)
                # Turn the chosen move into a timed MOVE request.
                if decision:
                    candidate, index, contact_at = decision
                    move = candidate.moves[index]
                    request = (*move.target, *move.velocity, move.duration)
            else:
                observation = policy.observation(puck, mallet, None, now,
                    (env.goal_scored, env.goal_conceded, env.goals_scored, env.goals_conceded))
                request = policy.target(policy.predict(observation))
                # 1-D policies only choose X at the defense line.
                if not policy.is_2d:
                    request = (request, env.defense_y)
        _, _, done, timeout, info = env.step_move(request)
        # Tell the planner whether its MOVE was accepted.
        if decision:
            # Log the shot family once its last move is sent.
            if info['command_accepted']:
                play.sent(candidate, index, contact_at, now, puck, now)
                # Record the shot's final move.
                if index == len(candidate.moves) - 1:
                    selected.append(candidate.family)
            else:
                play.rejected()
        # Report the drill's outcome metrics.
        if done or timeout:
            metrics = ('goals_scored', 'goals_conceded', 'contacted', 'successful_return',
                       'path_length_m', 'command_count', 'rejected_commands', 'outcome')
            return dict(seed=seed, feed=kind, position=position, velocity=velocity,
                        selected_shots=selected, **{key: info[key] for key in metrics})


def compare(paths, seeds, seconds=6., tick=.05, park=.207645):
    """Run every contender on the same feeds and total their metrics."""
    schedule = list(feeds(seeds))
    env = BenchmarkEnv(action_mode='xy_velocity_time', frame_skip=1, episode_seconds=seconds,
                       defense_y=park, return_profile='back_wall_v1')
    try:
        contenders = [('deterministic', None)]
        # Load each exported policy to compare.
        for path in paths:
            policy = Policy(path)
            # 16-input policies are not supported here.
            if policy.observation_size == 16:
                raise ValueError('Live comparison supports 8- and 12-input policies')
            contenders.append((str(path), policy))
        results = []
        # Play every feed with each contender.
        for name, policy in contenders:
            trials = [episode(env, policy, feed, tick) for feed in schedule]
            counts = {key: sum(t[key] for t in trials) for key in (
                'goals_scored', 'goals_conceded', 'contacted', 'successful_return',
                'path_length_m', 'command_count', 'rejected_commands')}
            results.append(dict(controller=name, totals=counts, trials=trials))
        return dict(episode_seconds=seconds, park_y_m=park, deterministic_period_s=tick,
                    bounds_m=env.bounds.tolist(), limits=vars(env.limits), results=results)
    finally:
        env.close()


def main():
    """Parse options, run the comparison and write the JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', action='append', type=Path, default=[])
    parser.add_argument('--seed', type=int, default=10000)
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--seconds', type=float, default=6.)
    parser.add_argument('--park-y', type=float, default=.207645)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    # Validate seeds and horizon.
    if args.seeds < 1 or args.seed < 0 or not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error('Provide a nonnegative seed, at least one seed, and a positive finite horizon')
    report = compare(args.model, range(args.seed, args.seed+args.seeds), args.seconds, park=args.park_y)
    payload = json.dumps(report, indent=2, allow_nan=False) + '\n'
    # Write to a new file, or print to stdout.
    if args.output:
        with args.output.open('x') as stream:
            stream.write(payload)
    else:
        print(payload, end='')


# Run as a script.
if __name__ == '__main__':
    main()

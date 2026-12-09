# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Continuous two-mallet physics with checkpoint controllers in their own frames."""

import numpy as np

from decision_making.hardware.observations import PositionHistory, encode_observation
from decision_making.physics.air_hockey_physics import AirHockeyPhysics
from .interception_2d_env import Interception2DEnv


def puck_spawn_position(physics, rng, serve_direction=None):
    """Sample a puck position clear of the rails and current mallet positions."""
    model, data = physics.model, physics.data
    table = model.geom('table')
    puck_radius = model.geom('puck_geom').size[0]
    half_span = table.size[:2] - puck_radius - .12
    center = table.pos[:2].copy()
    # A serve spawns in a thin band on the serving side of center.
    if serve_direction is not None:
        center[1] -= .28 * serve_direction
        half_span[1] = .06
    bodies = ('mallet', 'opponent') if physics.two_mallets else ('mallet',)
    clearance = [(data.body(body).xpos[:2], puck_radius + model.geom(f'{body}_geom').size[0] + .02)
                 for body in bodies]
    # Resample until the puck clears every mallet.
    while True:
        position = center + rng.uniform(-half_span, half_span)
        if all(np.linalg.norm(position - mallet) >= radius for mallet, radius in clearance):  # clear of mallets
            return position


def slow_serve(physics, rng, direction):
    """Drift from the serving half toward a point wide of the far goal."""
    position = puck_spawn_position(physics, rng, direction)
    table = physics.model.geom('table')
    lateral = -1. if position[0] < table.pos[0] else 1.
    aim = table.pos[:2] + table.size[:2] * (.5 * lateral, direction)
    heading = aim - position
    return position, .16 * heading / np.linalg.norm(heading)


class TableSide:
    """Convert between world XY and a policy's XY frame in either direction."""

    def __init__(self, center, *, opposite=False):
        """Store the table center; the opposite side is rotated 180 degrees about it."""
        self.center = np.asarray(center, dtype=float).copy()
        self.opposite = opposite

    def position(self, xy):
        """Map a position between world and this side's frame."""
        xy = np.asarray(xy)
        return 2 * self.center - xy if self.opposite else xy

    def velocity(self, xy):
        """Map a velocity between world and this side's frame."""
        xy = np.asarray(xy)
        return -xy if self.opposite else xy


class PolicyMallet:
    """Reuse one checkpoint's action decoder and planned-motion telemetry."""

    def __init__(self, agent, env, side):
        """Wrap a 2D interception policy and its motion planner on one table side."""
        # Only the eight-value interception observation is supported.
        if not isinstance(env, Interception2DEnv) or env.observation_space.shape != (8,):
            raise ValueError('Two-mallet modes require a 2D interception checkpoint with eight observations')
        self.agent, self.env, self.side = agent, env, side
        self.motion = env.xy_motion

    def reset(self):
        """Center the mallet, clear counters and return its world position."""
        self.puck_history = PositionHistory()
        self.commands = self.rejections = 0
        self.motion.reset(self.env._center())
        return self.side.position(self.motion.state()[0])

    def observation(self, puck, timestamp):
        """Build the policy observation in this side's frame from the puck position."""
        sample = self.puck_history.observe(timestamp, puck)
        local_puck = (*self.side.position(sample[:2]), *self.side.velocity(sample[2:]))
        position, velocity = self.motion.state()
        return encode_observation(local_puck, (*position, *velocity))

    def command(self, puck, timestamp, action=None):
        """Send the policy's (or a forced) target to the planner and count rejections."""
        # Ask the policy unless the caller supplied an action.
        if action is None:
            action = self.agent.predict(self.observation(puck, timestamp))
        accepted = self.motion.command(self.env._action_target(np.clip(action, -1., 1.)))
        self.commands += 1
        self.rejections += not accepted

    def advance(self, dt):
        """Advance the planned motion and return the mallet target in world XY."""
        position, _ = self.motion.advance(dt)
        return self.side.position(position)


class TwoMalletTable:
    """Run both controllers and resolve their contacts in one MuJoCo step."""

    def __init__(self, agent, env, *, opponent_agent=None, opponent_env=None,
                 near_controller=PolicyMallet, far_controller=PolicyMallet):
        """Build the two-mallet table and the controller for each side."""
        # The opponent needs both a policy and its own environment.
        if (opponent_agent is None) != (opponent_env is None):
            raise ValueError('Provide both the opponent policy and its environment')
        if opponent_env is env:  # shared env would share one planner
            raise ValueError('Each policy needs its own motion planner')
        self.physics = AirHockeyPhysics(env.physics.model_path, two_mallets=True)
        self.dt = float(self.physics.model.opt.timestep)
        self.center = self.physics.model.geom('table').pos[:2].copy()
        self.robot = near_controller(agent, env, TableSide(self.center))
        far_side = TableSide(self.center, opposite=True)
        self.opponent = (far_controller(opponent_agent, opponent_env, far_side)
                         if opponent_agent is not None else None)
        # The opponent's workspace, mirrored, must fit inside the far half.
        if self.opponent is not None:
            bounds = np.sort(far_side.position(opponent_env.bounds.T), axis=0).T
            legal = self.physics.opponent_bounds
            if np.any(bounds[:, 0] < legal[:, 0] - 1e-9) or np.any(bounds[:, 1] > legal[:, 1] + 1e-9):  # outside far half
                raise ValueError('The opponent checkpoint workspace does not fit the far half')
        self.controllers = [self.robot] if self.opponent is None else [self.robot, self.opponent]
        # Preserve the single-policy position servo dynamics on each policy's side.
        for body, controller in zip(('mallet', 'opponent'), self.controllers):
            for axis in ('x', 'y'):
                source = controller.env.physics.model.joint(f'mallet_{axis}').dofadr[0]
                target = self.physics.model.joint(f'{body}_{axis}').dofadr[0]
                self.physics.model.dof_damping[target] = controller.env.physics.model.dof_damping[source]
            # Force-driven controllers attach to their mallet body here.
            if hasattr(controller, 'bind_force_drive'):
                controller.bind_force_drive(self.physics, body)
        self.reset()

    def reset(self):
        """Reset both mallets, center the puck and clear the score."""
        robot = self.robot.reset()
        opponent = self.opponent.reset() if self.opponent is not None else 2 * self.center - robot
        self.physics.reset(puck_position=self.center, mallet_position=robot, opponent_position=opponent)
        self.steps = 0
        self.score = {'robot': 0, 'opponent': 0}
        self.last_scorer = None

    def set_puck(self, position, velocity=(0., 0.)):
        """Place the puck and clear each controller's puck history."""
        self.physics.set_puck_state(position, velocity)
        # Old samples would give a false puck velocity after the jump.
        for controller in self.controllers:
            controller.puck_history = PositionHistory()

    def step(self, *, score_goal=True, robot_action=None, opponent_action=None):
        """Advance one physics step, commanding each policy on its frame-skip tick."""
        physics = self.physics
        puck = physics.data.body('puck').xpos[:2].copy()
        # Each controller picks a new target only on its decision ticks.
        for controller, action in zip(self.controllers, (robot_action, opponent_action)):
            if self.steps % controller.env.frame_skip == 0:
                controller.command(puck, float(physics.data.time), action)

        before = physics.check_goal()
        targets = [controller.advance(self.dt) for controller in self.controllers]
        state = physics.step(mallet_target=targets[0],
                             opponent_target=targets[1] if self.opponent is not None else None)
        self.steps += 1
        self.last_scorer = None
        goal = physics.check_goal()
        # Credit a newly entered goal to the side that scored it.
        if score_goal and goal is not None and goal != before:
            self.last_scorer = 'robot' if goal == 'opponent' else 'opponent'
            self.score[self.last_scorer] += 1
        return state

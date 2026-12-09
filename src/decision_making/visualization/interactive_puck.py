# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Continuous checkpoint inference and direct mouse control of the MuJoCo table."""

from collections import deque
import math
import time

import mujoco
import numpy as np

from decision_making.hardware.observations import PositionHistory
from decision_making.rl.bank_goals import BANK_GOAL_REWARD
from decision_making.rl.match_2d_env import Match2DEnv
from decision_making.rl.return_2d_env import Return2DEnv
from decision_making.rl.corner_starts import START_TYPES
from decision_making.rl.self_play_env import AttackSelfPlayEnv, Campaign5SelfPlayEnv, CornerSelfPlayEnv
from decision_making.rl.two_mallet_table import TwoMalletTable, puck_spawn_position, slow_serve
from decision_making.visualization import theme


class LiveTable:
    """Run the checkpoint's controller without the training episode scheduler."""

    def __init__(self, agent, env, seed):
        """Place the puck at center and the mallets at their start, with scores cleared."""
        self.agent, self.env = agent, env
        self.physics = env.physics
        self.rng = np.random.default_rng(seed)
        self.is_match = isinstance(env, Match2DEnv)
        self.has_goal_features = self.is_match or isinstance(env, Return2DEnv)
        self.steps_until_decision = 0
        self.score = {'robot': 0, 'opponent': 0}
        env.puck_history = PositionHistory()
        # Goal-aware observations start with no fresh goal flags.
        if self.has_goal_features:
            env.goal_scored = env.goal_conceded = False

        table_center = self.physics.model.geom('table').pos[:2].copy()
        # Match envs also reset the opponent's sensing and motion.
        if self.is_match:
            env.elapsed = env.release_time = 0.
            env.score = self.score
            env._reset_opponent_sensor(seed)
            env._reset_opponent_motion(*env.pending_difficulty[1:])
            opponent = env.fixed_opponent_position or env.opponent_park
            env.opponent_motion.reset(opponent)
            env.motion.reset(env.park)
            self.physics.reset(puck_position=table_center, mallet_position=env.park,
                               opponent_position=opponent)
        else:
            # Goal-count features start from zero.
            if self.has_goal_features:
                env.goals_scored = env.goals_conceded = 0
            x = (env.limits.x_min + env.limits.x_max) / 2
            env._reset_motion(x)
            self.physics.reset(puck_position=table_center, mallet_position=(x, env.defense_y))

        self.puck = PuckDrag(self.physics)

    header_lines = 2

    def display(self):
        """Return the header's labels and score values."""
        return ('Robot (teal)\nOpponent (coral)',
                f"{self.score['robot']}\n{self.score['opponent']}")

    def step(self):
        """Advance one physics tick, querying the policy every frame_skip ticks."""
        env = self.env
        # Time for a new policy decision.
        if self.steps_until_decision == 0:
            action = self.agent.predict(env._observation())
            # Clear last decision's goal flags.
            if self.has_goal_features:
                env.goal_scored = env.goal_conceded = False
            # Matches command both mallets; single-robot envs only the robot.
            if self.is_match:
                env._command_robot(env._action_target(action))
                env._command_opponent()
            else:
                env._command(env._action_target(np.clip(action, -1., 1.)))
            self.steps_until_decision = env.frame_skip

        goal_before = self.physics.check_goal()
        # Advance the mallets in matches, or the robot alone otherwise.
        if self.is_match:
            env._advance_mallets()
            env.elapsed = float(self.physics.data.time)
        else:
            env._advance()
        self.steps_until_decision -= 1

        goal = self.physics.check_goal()
        # Score a newly crossed goal unless the puck is being dragged.
        if goal is not None and goal != goal_before and not self.puck.held:
            scorer = 'robot' if goal == 'opponent' else 'opponent'
            self.score[scorer] += 1
            # Feed the goal into goal-aware observations.
            if self.has_goal_features:
                env.goal_scored = scorer == 'robot'
                env.goal_conceded = scorer == 'opponent'
                # Non-match envs also track cumulative goal counts.
                if not self.is_match:
                    env.goals_scored = self.score['robot']
                    env.goals_conceded = self.score['opponent']
            self.physics.set_puck_state(puck_spawn_position(self.physics, self.rng))
            env.puck_history = PositionHistory()
        # A held puck stays still under the pointer.
        if self.puck.held:
            self.puck.stop()


class PuckDrag:
    """Translate a pointer gesture into held positions and a release velocity."""

    velocity_window = .080

    def __init__(self, physics, *, body_name='puck'):
        """Cache the body's joint indices, limits and goal-line drag bounds."""
        self.model, self.data = physics.model, physics.data
        body = self.model.body(body_name)
        self.body_id = body.id
        joints = [self.model.joint(f'{body_name}_{axis}') for axis in ('x', 'y')]
        self.position_indices = [int(joint.qposadr[0]) for joint in joints]
        self.velocity_indices = [int(joint.dofadr[0]) for joint in joints]
        self.limits = np.stack([joint.range for joint in joints])
        # A goal counts only when the puck crosses its line during a physics step. A
        # puck carried past the line and released there never scores, so the pointer
        # stops the puck's center on each goal line. Throw it in from there.
        table = self.model.geom('table')
        self.drag_limits = self.limits.copy()
        self.drag_limits[1] = np.clip(table.pos[1] + np.array([-1., 1.]) * table.size[1],
                                      *self.limits[1])
        self.geom_id = self.model.geom(f'{body_name}_geom').id
        self.radius = float(self.model.geom_size[self.geom_id, 0])
        self.probe = mujoco.MjData(self.model)
        self.offset = None
        self.last_pointer = None
        self.travel = np.zeros(2)
        self.samples = deque()

    @property
    def held(self):
        """True while the pointer holds the body."""
        return self.offset is not None

    @property
    def position(self):
        """Current XY of the body."""
        return self.data.xpos[self.body_id, :2].copy()

    def stop(self):
        """Zero any velocity so a held body stays put."""
        # Only touch the state if the body is moving.
        if np.any(self.data.qvel[self.velocity_indices]):
            self._set_state(self.position, (0., 0.))

    def _set_state(self, position, velocity):
        """Set the body's position and velocity and refresh derived state."""
        self.data.qpos[self.position_indices] = position
        self.data.qvel[self.velocity_indices] = velocity
        self.data.qacc_warmstart[self.velocity_indices] = 0.
        mujoco.mj_forward(self.model, self.data)

    def press(self, pointer, timestamp):
        """Grab the body if the pointer lands on it."""
        position = self.position
        # Ignore clicks outside the body.
        if np.linalg.norm(pointer - position) > self.radius:
            return
        self.offset = position - pointer
        self.last_pointer = pointer
        self.travel[:] = 0.
        self.samples.clear()
        self._set_state(position, (0., 0.))
        self._sample(timestamp)

    def _penetration(self, position):
        """Return the body's deepest contact penetration at a test position."""
        self.probe.qpos[self.position_indices] = position
        mujoco.mj_fwdPosition(self.model, self.probe)
        return max((max(0., -contact.dist) for contact in self.probe.contact
                    if self.geom_id in (contact.geom1, contact.geom2)), default=0.)

    def move(self, pointer, timestamp):
        """Drag the body toward the pointer without tunneling through obstacles."""
        # Ignore motion until the body is grabbed.
        if not self.held:
            return
        start = self.position
        target = np.clip(pointer + self.offset, self.drag_limits[:, 0], self.drag_limits[:, 1])
        distance = np.linalg.norm(target - start)
        # Only move for a real, new pointer position.
        if distance > 1e-7 and not np.array_equal(pointer, self.last_pointer):
            self.probe.qpos[:] = self.data.qpos
            self.probe.mocap_pos[:] = self.data.mocap_pos
            self.probe.mocap_quat[:] = self.data.mocap_quat
            permitted = max(self._penetration(start), 1e-6)
            # Sweep to the cursor so a fast drag cannot skip over a rail or mallet.
            count = math.ceil(distance / (self.radius / 3.))
            position = start
            # Step through intermediate points along the drag.
            for i in range(1, count + 1):
                candidate = start + (target - start) * (i / count)
                penetration = self._penetration(candidate)
                # Stop at the first point that digs deeper into a rail or mallet.
                if penetration > permitted + 1e-8:
                    # Approach the obstacle without leaving a cursor-speed-sized gap.
                    clear, blocked = position, candidate
                    for _ in range(6):
                        midpoint = (clear + blocked) / 2
                        # Keep the midpoint if it is no deeper than allowed.
                        if self._penetration(midpoint) <= permitted:
                            clear = midpoint
                        else:
                            blocked = midpoint
                    position = clear
                    break
                position = candidate
                permitted = min(permitted, max(penetration, 1e-6))
            self._set_state(position, (0., 0.))
            self.travel += position - start
        self.last_pointer = pointer
        self._sample(timestamp)

    def _sample(self, timestamp):
        """Record cumulative travel for the release-velocity window."""
        point = self.travel.copy()
        # Overwrite a sample taken at the same timestamp.
        if self.samples and timestamp == self.samples[-1][0]:
            self.samples[-1] = (timestamp, point)
        else:
            self.samples.append((timestamp, point))
        cutoff = timestamp - self.velocity_window
        # Drop samples older than the window, keeping one before it.
        while len(self.samples) > 1 and self.samples[1][0] <= cutoff:
            self.samples.popleft()

    def sample_if_held(self, timestamp):
        """Keep the velocity window current while the body is held."""
        # Sample only during a drag.
        if self.held:
            self._sample(timestamp)

    def release(self, pointer, timestamp):
        """Let go, throwing the body with the gesture's recent velocity."""
        # Ignore releases without a grab.
        if not self.held:
            return
        self.move(pointer, timestamp)
        start_time, start = self.samples[0]
        cutoff = timestamp - self.velocity_window
        # Interpolate the window start when the oldest sample predates it.
        if start_time < cutoff and len(self.samples) > 1:
            next_time, next_point = self.samples[1]
            start = start + (next_point - start) * ((cutoff - start_time) / (next_time - start_time))
            start_time = cutoff
        # GLFW can deliver several events in one poll. Avoid amplifying those
        # callbacks into an extreme velocity on a very short gesture.
        duration = max(timestamp - start_time, 1 / 60)
        self._finish((self.travel - start) / duration)

    def _finish(self, velocity):
        """Release the body with the given velocity."""
        self._set_state(self.position, velocity)
        self.offset = None
        self.samples.clear()

    def cancel(self):
        """Drop the body at rest, without a throw."""
        # Only an active drag needs cancelling.
        if self.held:
            self._finish((0., 0.))


class MalletDrag(PuckDrag):
    """Drive the far mallet through contacts while held and coast on release."""

    def __init__(self, physics, max_speed):
        """Take over the opponent mallet, disabling its position actuators."""
        super().__init__(physics, body_name='opponent')
        self.max_speed = max_speed
        # The pointer owns the mallet. A spring holding its old target would
        # pull against the gesture and cancel the release velocity.
        for axis in ('x', 'y'):
            actuator = self.model.actuator(f'opponent_{axis}_target').id
            self.model.actuator_gainprm[actuator, 0] = 0.
            self.model.actuator_biasprm[actuator, 1] = 0.
        self.model.dof_damping[self.velocity_indices] = .8

    def _target(self, pointer):
        """Clamp the pointer plus grab offset to the mallet's range."""
        return np.clip(pointer + self.offset, self.limits[:, 0], self.limits[:, 1])

    def move(self, pointer, timestamp):
        """Accumulate pointer travel; physics moves the mallet in drive()."""
        # Only track motion during a drag.
        if self.held:
            self.travel += self._target(pointer) - self._target(self.last_pointer)
            self.last_pointer = pointer
            self._sample(timestamp)

    def _bounded_velocity(self, velocity):
        """Scale a velocity down to the gantry's top speed."""
        speed = np.linalg.norm(velocity)
        return velocity * (self.max_speed / speed) if speed > self.max_speed else velocity

    def drive(self, dt):
        """Push the held mallet toward the pointer at bounded speed."""
        # Only drive while held.
        if self.held:
            # MuJoCo advances from the current pose, so the moving mallet can
            # transfer momentum to the puck even while the button is down.
            velocity = (self._target(self.last_pointer) - self.position) / dt
            self.data.qvel[self.velocity_indices] = self._bounded_velocity(velocity)

    def _finish(self, velocity):
        """Release with the throw velocity capped at top speed."""
        super()._finish(self._bounded_velocity(np.asarray(velocity)))


class LiveTwoMalletTable:
    """Pointer controls and rally serving on the shared two-controller table."""

    def __init__(self, agent, env, seed, *, opponent_agent=None, opponent_env=None):
        """Build the two-mallet table with a pointer-driven mallet or a second policy."""
        self.table = TwoMalletTable(agent, env, opponent_agent=opponent_agent,
                                    opponent_env=opponent_env)
        self.physics = self.table.physics
        self.dt = self.table.dt
        self.puck = PuckDrag(self.physics)
        self.score = self.table.score
        self.mallet = None
        self.rng = np.random.default_rng(seed)
        self.serve_direction = -1.
        self.still_seconds = 0.
        # With no opponent policy, the pointer drives the far mallet.
        if self.table.opponent is None:
            self.mallet = MalletDrag(self.physics, env.limits.max_speed)
        else:
            self.serve()
        self.drag = self.mallet if self.mallet is not None else self.puck

    header_lines = 2

    def display(self):
        """Return the header's labels and score values."""
        return ('Robot (teal)\nOpponent (coral)',
                f"{self.score['robot']}\n{self.score['opponent']}")

    def toggle_drag(self):
        """Switch the pointer between the puck and the mallet."""
        # Only possible when a draggable mallet exists.
        if self.mallet is not None:
            self.drag.cancel()
            self.drag = self.mallet if self.drag is self.puck else self.puck

    def serve(self):
        """Serve slowly toward alternating ends."""
        direction = self.serve_direction
        self.table.set_puck(*slow_serve(self.physics, self.rng, direction))
        self.serve_direction = -direction
        self.still_seconds = 0.

    def step(self):
        """Advance one tick, then handle goals and re-serve a stalled puck."""
        # Push the pointer-held mallet before stepping.
        if self.mallet is not None:
            self.mallet.drive(self.dt)
        state = self.table.step(score_goal=not self.puck.held)
        # A held puck stays still under the pointer.
        if self.puck.held:
            self.puck.stop()
        # After a goal, respawn or serve toward the conceding side.
        if self.table.last_scorer is not None:
            # Pointer play just respawns the puck.
            if self.table.opponent is None:
                self.table.set_puck(puck_spawn_position(self.physics, self.rng))
            else:
                self.serve_direction = 1. if self.table.last_scorer == 'opponent' else -1.
                self.serve()
            return
        # Stall re-serving applies only between two policies.
        if self.table.opponent is None:
            return
        # Reset the stall timer while the puck moves or is held.
        if self.puck.held or math.hypot(state['puck_vx'], state['puck_vy']) >= .025:
            self.still_seconds = 0.
        else:
            self.still_seconds += self.dt
        # Re-serve after 3 s of a stalled puck.
        if self.still_seconds >= 3.:
            self.serve()


class LiveTrainingTable:
    """Play frozen checkpoints through the selected sweep's rally rules."""

    learner_color = theme.ROBOT_COLOR
    opponent_color = theme.OPPONENT_COLOR

    def __init__(self, agent, env, seed, opponent_agent, opponent_env, *, campaign4=False,
                 campaign5=False):
        """Build the campaign's self-play env with themed tables and a drag per table."""
        env_class = (Campaign5SelfPlayEnv if campaign5 else
                     AttackSelfPlayEnv if campaign4 else CornerSelfPlayEnv)
        self.show_hit_rewards = campaign4 or campaign5
        options = {'varied_starts': True} if campaign5 else {}
        self.env = env_class(agent, env.training_config, opponent_agent,
                             opponent_env.training_config, **options)
        self.start_types = ('serve',) if campaign4 else START_TYPES
        self.header_lines = 6 if self.show_hit_rewards else 4
        self.drags = [PuckDrag(table.physics) for table in self.env.tables]
        # Color each table by which end the learner plays.
        for far, table in enumerate(self.env.tables):
            near_color, far_color = self.end_colors(far)
            theme.apply_theme(table.physics.model, near_color=near_color, far_color=far_color)
        self.score = dict(learner=0, opponent=0)
        self.previous = ''
        self.far = False
        self.reset(seed=seed)

    def reset(self, *, seed=None, start=None, learner_far=None):
        """Start a new rally, optionally choosing the start and learner's end."""
        options = {'start': start, 'learner_far': self.far if learner_far is None else learner_far}
        # Drop any drag in progress from the last rally.
        if hasattr(self, 'puck'):
            self.puck.cancel()
        _, info = self.env.reset(seed=seed, options=options)
        self.far, self.start = info['learner_far'], info['start']
        self.physics = self.env.physics
        self.puck = self.drags[self.far]
        self.reward = 0.

    def step(self):
        """Advance the rally and record its result when it ends."""
        # Freeze play while the puck is held.
        if self.puck.held:
            return
        reward, outcome = self.env.advance()
        self.reward += reward
        # Rally still in progress.
        if outcome is None:
            return
        # Count goals in the score.
        if outcome in ('scored', 'conceded'):
            self.score['learner' if outcome == 'scored' else 'opponent'] += 1
        name = {'stall': 'Learner stall', 'opponent_stall': 'Opponent stall',
                'scored': 'Goal scored', 'conceded': 'Goal conceded', 'timeout': 'Time limit'}[outcome]
        # Label goals off a rail as bank goals.
        if outcome == 'scored' and self.env.goal_reward == BANK_GOAL_REWARD:
            name = 'Bank goal'
        self.previous = f'{name} ({self.reward:+.2f})'
        # Campaigns 4 and 5 also show the rally's hit bonuses.
        if self.show_hit_rewards:
            self.previous += (f' | Goal {self.env.goal_reward:+.2f}'
                              f'  Aim {self.env.aim_reward:+.2f}  Speed {self.env.speed_reward:+.2f}')
        self.reset()

    def display(self):
        """Return header labels and values for the rally."""
        start = {'serve': 'Wide serve', 'side_rail': 'Side rail', 'end_rail': 'End rail',
                 'stationary_corner': 'Stationary corner'}[self.start]
        labels = 'Learner (teal)\nOpponent (coral)\nStart\nRally | Reward'
        values = (f"{self.score['learner']}\n{self.score['opponent']}\n{start}"
                  f"\n{self.physics.data.time:.1f}s | {self.reward:+.2f}")
        # Campaigns 4 and 5 add hit bonus lines.
        if self.show_hit_rewards:
            labels += '\nRally hit bonuses\nLast learner hit'
            values += f'\nAim {self.env.aim_reward:+.2f} | Speed {self.env.speed_reward:+.2f}'
            # Show the last learner hit, if any.
            if self.env.last_hit is None:
                values += '\n-'
            else:
                vy, aim, speed = self.env.last_hit
                values += f'\n{vy:+.2f} m/s forward | Aim {aim:+.2f} | Speed {speed:+.2f}'
        return labels, values

    def end_colors(self, far):
        """(near-end, far-end) mallet colors when the learner plays the given end."""
        return ((self.opponent_color, self.learner_color) if far else
                (self.learner_color, self.opponent_color))

    def paint_rink(self, scene):
        """Draw the backdrop and rink markings in the render scene only."""
        near, far = self.end_colors(self.far)
        theme.paint_rink(scene, self.physics.model, near_color=near, far_color=far)


class TableView:
    """Fit a top-down perspective camera and invert it on the puck's XY plane."""

    def __init__(self, model, puck):
        """Point a top-down camera at the center of the puck's range."""
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth = 90.
        self.camera.elevation = -90.
        self.camera.lookat[:2] = puck.limits.mean(axis=1)
        visual = model.geom('puck_visual')
        self.camera.lookat[2] = puck.data.geom_xpos[visual.id, 2] + visual.size[1]
        self.half_span = (puck.limits[:, 1] - puck.limits[:, 0]) / 2 + puck.radius + .04
        self.tan_half_fov = math.tan(math.radians(model.vis.global_.fovy) / 2)
        self.extent = None

    def fit(self, framebuffer):
        """Set the camera distance so the rink fills the viewport."""
        width, height = framebuffer
        # Skip a minimized window.
        if width <= 0 or height <= 0:
            return
        aspect = width / height
        half_height = max(self.half_span[1], self.half_span[0] / aspect)
        self.extent = np.array([half_height * aspect, half_height])
        self.camera.distance = half_height / self.tan_half_fov

    def pointer(self, cursor, window_size):
        """Map a viewport pixel to table XY on the puck plane."""
        width, height = window_size
        # No mapping before fitting or when minimized.
        if self.extent is None or width <= 0 or height <= 0:
            return None
        x, y = cursor
        relative = np.array([2 * x / width - 1, 1 - 2 * y / height])
        return self.camera.lookat[:2] + relative * self.extent


def self_play_viewports(framebuffer, window_size, *, show_hit_rewards=False, header_lines=None):
    """Split the window into rink, header and footer viewports."""
    # Self-play headers are taller when hit bonuses are shown.
    if header_lines is None:
        header_lines = 6 if show_hit_rewards else 4
    return theme.viewports(framebuffer, window_size, header_lines=header_lines)


def rink_pointer(view, cursor, window_size, framebuffer, viewport):
    """Map a window cursor to table XY inside the rink viewport."""
    # No mapping for a minimized window.
    if min(*window_size, *framebuffer) <= 0:
        return None
    x, y = np.asarray(cursor) * np.asarray(framebuffer) / window_size
    top = framebuffer[1] - viewport.bottom - viewport.height
    return view.pointer((x - viewport.left, y - top), (viewport.width, viewport.height))


class LiveCampaign5Feed:
    """Pause at the exact training reset and run the shared feed environment."""

    start_types = (None, 'left_bank', 'right_bank', 'direct')
    header_lines = 5

    def __init__(self, agent, env, seed):
        """Wrap the Campaign 5 feed env and pause at its first reset."""
        self.agent, self.env, self.seed = agent, env, seed
        self.physics = env.physics
        self.puck = PuckDrag(self.physics)
        self.kind = None
        self.step_seconds = env.dt * env.frame_skip
        self.reset()

    def reset(self, advance=False):
        """Reset the feed, optionally moving to the next seed."""
        self.puck.cancel()
        self.seed += int(advance)
        self.observation, self.info = self.env.reset(seed=self.seed, options={'shot_type': self.kind})
        self.start_depth = self.info['state']['mallet_y']
        self.paused, self.finished = True, False
        self.reward = 0.

    def step(self):
        """Run one policy decision unless paused, finished or dragging."""
        # Hold the frame while paused, ended or dragged.
        if self.paused or self.finished or self.puck.held:
            return
        self.observation, reward, ended, truncated, self.info = self.env.step(
            self.agent.predict(self.observation))
        self.reward += reward
        self.finished = ended or truncated

    def display(self):
        """Return header labels and values for the current shot."""
        shot = self.info['shot']
        state = self.info['state']
        state_label = self.info['outcome'] or ('Paused' if self.paused else 'Running')
        records = self.info['shot_results']
        labels = 'Shot | seed\nLaunch\nState'
        values = (f"{shot['shot_type']} | seed {self.seed}\n"
                  f"{shot['launch_speed']:.2f} m/s | {shot['launch_angle_deg']:+.0f} deg"
                  f" | start depth {self.start_depth:.3f} m\n"
                  f"{state_label} | {state['time']:.2f}s | reward {self.reward:+.2f}")
        # Show first-hit bonuses once the puck has been struck.
        if records and records[0].get('outgoing_vy') is not None:
            contact = records[0]
            speed_bonus = contact['forward_speed_bonus']
            aim_bonus = contact['first_contact_bonus'] - speed_bonus
            bonus_label = 'Bank bonuses (preview)' if self.env.specialist else 'Hit bonuses'
            labels += '\nFirst hit'
            values += (f"\nForward {contact['outgoing_vy']:+.2f} m/s"
                       f" | {bonus_label}: speed {speed_bonus:+.2f}, aim {aim_bonus:+.2f}")
            # Show the puck-only rollout result when one was simulated.
            if 'rollout_goal_reward' in contact:
                labels += '\nPuck rollout'
                result = ('Own goal' if contact['rollout_goal'] == 'robot' else
                          'No goal' if contact['rollout_goal'] is None else
                          'Bank goal' if contact['rollout_banked'] else 'Direct goal')
                values += f"\n{result} | {contact['rollout_goal_reward']:+.2f}"
        return labels, values


def run_interactive(agent, env, *, seed, speed, interactive_mallet=False,
                    opponent_agent=None, opponent_env=None, campaign4=False, campaign5=False,
                    campaign5_feed=False):
    """Own the GLFW window and advance physics at the saved simulation timestep."""
    import glfw

    self_play = opponent_agent is not None
    # Pick the live table for the requested mode.
    if self_play:
        live = LiveTrainingTable(agent, env, seed, opponent_agent, opponent_env,
                                 campaign4=campaign4, campaign5=campaign5)
    elif campaign5_feed:
        live = LiveCampaign5Feed(agent, env, seed)
    elif interactive_mallet:
        live = LiveTwoMalletTable(agent, env, seed)
    else:
        live = LiveTable(agent, env, seed)

    def active_drag():
        """Return whichever drag (puck or mallet) the pointer controls."""
        return live.drag if interactive_mallet else live.puck

    # Bail out if GLFW cannot start.
    if not glfw.init():
        # Release the self-play env's workers before failing.
        if self_play:
            live.env.close()
        raise RuntimeError('Could not initialize the interactive MuJoCo window')
    window = context = None
    try:
        width, height = 760, 900
        monitor = glfw.get_primary_monitor()
        # Shrink the window to the monitor's work area.
        if monitor:
            _, _, available_width, available_height = glfw.get_monitor_workarea(monitor)
            width = min(width, available_width)
            height = min(height, available_height - 36)
        title = ('Campaign 5 feed preview' if campaign5_feed else
                 'Self-play' if opponent_agent is not None else
                 'Interactive opponent mallet' if interactive_mallet else 'Interactive puck')
        window = glfw.create_window(width, height, f'MuJoCo | {title}', None, None)
        # Fail if the window could not be created.
        if not window:
            raise RuntimeError('Could not create the interactive MuJoCo window')
        glfw.set_window_size_limits(window, 420, 520, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        puck = live.puck
        model, data = live.physics.model, live.physics.data
        dt = live.step_seconds if campaign5_feed else float(model.opt.timestep)
        # Self-play tables are already themed.
        if not self_play:
            # Same palette as self-play; LiveTrainingTable themes its own tables.
            theme.apply_theme(model)
        view = TableView(model, puck)
        scene = mujoco.MjvScene(model, maxgeom=1000)
        options = mujoco.MjvOption()
        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150.value)

        def pointer(cursor):
            """Convert a cursor position to table XY for the current layout."""
            framebuffer = glfw.get_framebuffer_size(window)
            window_size = glfw.get_window_size(window)
            viewport, _, _ = self_play_viewports(framebuffer, window_size,
                                                  header_lines=live.header_lines)
            view.fit((viewport.width, viewport.height))
            return rink_pointer(view, cursor, window_size, framebuffer, viewport)

        def button(_window, button, action, _mods):
            """Press grabs, release throws; ignore other mouse buttons."""
            # Only the left button drags.
            if button != glfw.MOUSE_BUTTON_LEFT:
                return
            point = pointer(glfw.get_cursor_pos(window))
            drag = active_drag()
            # Off-rink clicks cancel the drag.
            if point is None:
                drag.cancel()
            elif action == glfw.PRESS:
                drag.press(point, time.monotonic())
            elif action == glfw.RELEASE:
                drag.release(point, time.monotonic())
                # Feed preview restarts the puck history after a throw.
                if campaign5_feed:
                    live.env.puck_history = PositionHistory()
                    live.observation = live.env._observation()

        def motion(_window, x, y):
            """Drag with the cursor."""
            point = pointer((x, y))
            # Ignore motion outside the rink.
            if point is not None:
                active_drag().move(point, time.monotonic())

        def framebuffer_size(_window, width, height):
            """Cancel the drag when the window resizes."""
            active_drag().cancel()

        def focus(_window, focused):
            """Cancel the drag when focus is lost."""
            # Only on losing focus.
            if not focused:
                active_drag().cancel()

        def key(_window, key, _scancode, action, _mods):
            """Handle keyboard shortcuts for the current mode."""
            # React only to key presses.
            if action != glfw.PRESS:
                return
            # M toggles puck and mallet dragging.
            if interactive_mallet and key == glfw.KEY_M:
                live.toggle_drag()
            # Feed preview keys: shot type, next seed, replay, pause, quit.
            if campaign5_feed:
                # Keys 0 to 3 choose the shot mix.
                if glfw.KEY_0 <= key <= glfw.KEY_3:
                    live.kind = live.start_types[key - glfw.KEY_0]
                    live.reset()
                elif key == glfw.KEY_N:
                    live.reset(advance=True)
                elif key == glfw.KEY_R:
                    live.reset()
                elif key in (glfw.KEY_SPACE, glfw.KEY_P):
                    live.paused = not live.paused
                elif key == glfw.KEY_Q:
                    glfw.set_window_should_close(window, True)
            # Self-play keys: start type, next rally, switch ends.
            if self_play:
                # Number keys pick a start type.
                if glfw.KEY_1 <= key < glfw.KEY_1 + len(live.start_types):
                    live.reset(start=live.start_types[key - glfw.KEY_1], learner_far=live.far)
                elif key == glfw.KEY_N:
                    live.reset()
                elif key == glfw.KEY_TAB:
                    live.reset(learner_far=not live.far)

        glfw.set_mouse_button_callback(window, button)
        glfw.set_cursor_pos_callback(window, motion)
        glfw.set_framebuffer_size_callback(window, framebuffer_size)
        glfw.set_window_focus_callback(window, focus)
        glfw.set_key_callback(window, key)

        previous = time.monotonic()
        remaining = 0.
        # Render loop: run physics in real time (scaled by speed), then draw.
        while not glfw.window_should_close(window):
            glfw.poll_events()
            now = time.monotonic()
            drag = active_drag()
            drag.sample_if_held(now)
            remaining += min((now - previous) * speed, .10)
            previous = now
            # Run every physics tick that is due.
            while remaining >= dt:
                live.step()
                remaining -= dt
            width, height = glfw.get_framebuffer_size(window)
            # Wait out a minimized window.
            if width <= 0 or height <= 0:
                time.sleep(1 / 60)
                continue

            mujoco.mjr_rectangle(mujoco.MjrRect(0, 0, width, height), *theme.WINDOW_RGB, 1.)
            viewport, header, footer = self_play_viewports(
                (width, height), glfw.get_window_size(window), header_lines=live.header_lines)
            view.fit((viewport.width, viewport.height))
            model, data = live.physics.model, live.physics.data
            mujoco.mjv_updateScene(model, data, options, None, view.camera,
                                   mujoco.mjtCatBit.mjCAT_ALL.value, scene)
            # Self-play paints each end in its player's color.
            if self_play:
                live.paint_rink(scene)
            else:
                theme.paint_rink(scene, model)
            mujoco.mjr_render(viewport, scene, context)
            mujoco.mjr_rectangle(header, *theme.HEADER_RGB, 1.)
            font, position = mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT
            mujoco.mjr_overlay(font, position, header, *live.display(), context)
            # Footer help text for the current mode.
            if self_play:
                previous_rally = f'Previous: {live.previous}' if live.previous else 'Drag and release the puck'
                starts = ('1 Wide serve' if campaign4 else
                          '1 Wide serve   2 Side rail   3 End rail   4 Stationary')
                controls = f'{previous_rally}\n{starts}\nN Next rally   Tab Switch ends'
            elif campaign5_feed:
                controls = ('0 Mix   1 Left bank   2 Right bank   3 Direct\n'
                            'Space Play/pause   N Next seed   R Replay\nDrag and release the puck')
            else:
                controls = ('Press and drag the puck\nRelease to throw' if not interactive_mallet or drag is puck else
                            'Press and drag the coral mallet to strike\nRelease to flick')
                # Mention the puck/mallet toggle.
                if interactive_mallet:
                    controls += '\nM switches between puck and mallet'
            mujoco.mjr_overlay(font, position, footer, controls, '', context)
            glfw.swap_buffers(window)
    finally:
        # Free GL resources and close the window.
        if context is not None:
            context.free()
        # Destroy the window if one was created.
        if window:
            glfw.destroy_window(window)
        glfw.terminate()
        # Shut down the self-play env's workers.
        if self_play:
            live.env.close()

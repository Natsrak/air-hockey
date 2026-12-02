"""Continuous checkpoint inference and direct mouse control of the MuJoCo puck."""

from collections import deque
import math
import time

import mujoco
import numpy as np

from decision_making.hardware.observations import PositionHistory
from decision_making.rl.match_2d_env import Match2DEnv
from decision_making.rl.return_2d_env import Return2DEnv


class LiveTable:
    """Run the checkpoint's controller without the training episode scheduler."""

    def __init__(self, agent, env, seed):
        self.agent, self.env = agent, env
        self.physics = env.physics
        self.is_match = isinstance(env, Match2DEnv)
        self.has_goal_features = self.is_match or isinstance(env, Return2DEnv)
        self.steps_until_decision = 0
        self.score = {'robot': 0, 'opponent': 0}
        env.puck_history = PositionHistory()
        if self.has_goal_features:
            env.goal_scored = env.goal_conceded = False

        table_center = self.physics.model.geom('table').pos[:2].copy()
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
            if self.has_goal_features:
                env.goals_scored = env.goals_conceded = 0
            x = (env.limits.x_min + env.limits.x_max) / 2
            env._reset_motion(x)
            self.physics.reset(puck_position=table_center, mallet_position=(x, env.defense_y))

        self.puck = PuckDrag(self.physics)

    def step(self):
        env = self.env
        if self.steps_until_decision == 0:
            action = self.agent.predict(env._observation())
            if self.has_goal_features:
                env.goal_scored = env.goal_conceded = False
            if self.is_match:
                env._command_robot(env._action_target(action))
                env._command_opponent()
            else:
                env._command(env._action_target(np.clip(action, -1., 1.)))
            self.steps_until_decision = env.frame_skip

        goal_before = self.physics.check_goal()
        if self.is_match:
            env._advance_mallets()
            env.elapsed = float(self.physics.data.time)
        else:
            env._advance()
        self.steps_until_decision -= 1

        goal = self.physics.check_goal()
        if goal is not None and goal != goal_before and not self.puck.held:
            scorer = 'robot' if goal == 'opponent' else 'opponent'
            self.score[scorer] += 1
            if self.has_goal_features:
                env.goal_scored = scorer == 'robot'
                env.goal_conceded = scorer == 'opponent'
                if not self.is_match:
                    env.goals_scored = self.score['robot']
                    env.goals_conceded = self.score['opponent']
        if self.puck.held:
            self.puck.stop()


class PuckDrag:
    """Translate a pointer gesture into held positions and a release velocity."""

    velocity_window = .080

    def __init__(self, physics):
        self.model, self.data = physics.model, physics.data
        body = self.model.body('puck')
        self.body_id = body.id
        joints = [self.model.joint(f'puck_{axis}') for axis in ('x', 'y')]
        self.position_indices = [int(joint.qposadr[0]) for joint in joints]
        self.velocity_indices = [int(joint.dofadr[0]) for joint in joints]
        self.limits = np.stack([joint.range for joint in joints])
        self.geom_id = self.model.geom('puck_geom').id
        self.radius = float(self.model.geom_size[self.geom_id, 0])
        self.probe = mujoco.MjData(self.model)
        self.offset = None
        self.last_pointer = None
        self.travel = np.zeros(2)
        self.samples = deque()

    @property
    def held(self):
        return self.offset is not None

    @property
    def position(self):
        return self.data.xpos[self.body_id, :2].copy()

    def stop(self):
        if np.any(self.data.qvel[self.velocity_indices]):
            self._set_state(self.position, (0., 0.))

    def _set_state(self, position, velocity):
        self.data.qpos[self.position_indices] = position
        self.data.qvel[self.velocity_indices] = velocity
        self.data.qacc_warmstart[self.velocity_indices] = 0.
        mujoco.mj_forward(self.model, self.data)

    def press(self, pointer, timestamp):
        position = self.position
        if np.linalg.norm(pointer - position) > self.radius:
            return
        self.offset = position - pointer
        self.last_pointer = pointer
        self.travel[:] = 0.
        self.samples.clear()
        self._set_state(position, (0., 0.))
        self._sample(timestamp)

    def _penetration(self, position):
        self.probe.qpos[self.position_indices] = position
        mujoco.mj_fwdPosition(self.model, self.probe)
        return max((max(0., -contact.dist) for contact in self.probe.contact
                    if self.geom_id in (contact.geom1, contact.geom2)), default=0.)

    def move(self, pointer, timestamp):
        if not self.held:
            return
        start = self.position
        target = np.clip(pointer + self.offset, self.limits[:, 0], self.limits[:, 1])
        distance = np.linalg.norm(target - start)
        if distance > 1e-7 and not np.array_equal(pointer, self.last_pointer):
            self.probe.qpos[:] = self.data.qpos
            self.probe.mocap_pos[:] = self.data.mocap_pos
            self.probe.mocap_quat[:] = self.data.mocap_quat
            permitted = max(self._penetration(start), 1e-6)
            # Sweep to the cursor so a fast drag cannot skip over a rail or mallet.
            count = math.ceil(distance / (self.radius / 3.))
            position = start
            for i in range(1, count + 1):
                candidate = start + (target - start) * (i / count)
                penetration = self._penetration(candidate)
                if penetration > permitted + 1e-8:
                    # Approach the obstacle without leaving a cursor-speed-sized gap.
                    clear, blocked = position, candidate
                    for _ in range(6):
                        midpoint = (clear + blocked) / 2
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
        point = self.travel.copy()
        if self.samples and timestamp == self.samples[-1][0]:
            self.samples[-1] = (timestamp, point)
        else:
            self.samples.append((timestamp, point))
        cutoff = timestamp - self.velocity_window
        while len(self.samples) > 1 and self.samples[1][0] <= cutoff:
            self.samples.popleft()

    def sample_if_held(self, timestamp):
        if self.held:
            self._sample(timestamp)

    def release(self, pointer, timestamp):
        if not self.held:
            return
        self.move(pointer, timestamp)
        start_time, start = self.samples[0]
        cutoff = timestamp - self.velocity_window
        if start_time < cutoff and len(self.samples) > 1:
            next_time, next_point = self.samples[1]
            start = start + (next_point - start) * ((cutoff - start_time) / (next_time - start_time))
            start_time = cutoff
        # GLFW can deliver several events in one poll. Avoid amplifying those
        # callbacks into an extreme velocity on a very short gesture.
        duration = max(timestamp - start_time, 1 / 60)
        self._finish((self.travel - start) / duration)

    def _finish(self, velocity):
        self._set_state(self.position, velocity)
        self.offset = None
        self.samples.clear()

    def cancel(self):
        if self.held:
            self._finish((0., 0.))


class TableView:
    """Fit a top-down perspective camera and invert it on the puck's XY plane."""

    def __init__(self, model, puck):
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
        width, height = framebuffer
        if width <= 0 or height <= 0:
            return
        aspect = width / height
        half_height = max(self.half_span[1], self.half_span[0] / aspect)
        self.extent = np.array([half_height * aspect, half_height])
        self.camera.distance = half_height / self.tan_half_fov

    def pointer(self, cursor, window_size):
        width, height = window_size
        if self.extent is None or width <= 0 or height <= 0:
            return None
        x, y = cursor
        relative = np.array([2 * x / width - 1, 1 - 2 * y / height])
        return self.camera.lookat[:2] + relative * self.extent


def run_interactive(agent, env, *, seed, speed):
    """Own the GLFW window and advance physics at the saved simulation timestep."""
    import glfw

    if not glfw.init():
        raise RuntimeError('Could not initialize the interactive MuJoCo window')
    window = context = None
    try:
        width, height = 760, 900
        monitor = glfw.get_primary_monitor()
        if monitor:
            _, _, available_width, available_height = glfw.get_monitor_workarea(monitor)
            width = min(width, available_width)
            height = min(height, available_height - 36)
        window = glfw.create_window(width, height, 'MuJoCo | Interactive puck', None, None)
        if not window:
            raise RuntimeError('Could not create the interactive MuJoCo window')
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        live = LiveTable(agent, env, seed)
        puck = live.puck
        model, data = env.physics.model, env.physics.data
        # Keep the puck visible against both the table and the dark goal runout.
        model.geom('puck_visual').rgba[:3] = (.96, .40, .06)
        view = TableView(model, puck)
        view.fit(glfw.get_framebuffer_size(window))
        scene = mujoco.MjvScene(model, maxgeom=1000)
        options = mujoco.MjvOption()
        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150.value)

        def pointer():
            view.fit(glfw.get_framebuffer_size(window))
            return view.pointer(glfw.get_cursor_pos(window), glfw.get_window_size(window))

        def button(_window, button, action, _mods):
            if button != glfw.MOUSE_BUTTON_LEFT:
                return
            point = pointer()
            if point is None:
                puck.cancel()
            elif action == glfw.PRESS:
                puck.press(point, time.monotonic())
            elif action == glfw.RELEASE:
                puck.release(point, time.monotonic())

        def motion(_window, x, y):
            point = view.pointer((x, y), glfw.get_window_size(window))
            if point is not None:
                puck.move(point, time.monotonic())

        def framebuffer_size(_window, width, height):
            puck.cancel()
            view.fit((width, height))

        def focus(_window, focused):
            if not focused:
                puck.cancel()

        glfw.set_mouse_button_callback(window, button)
        glfw.set_cursor_pos_callback(window, motion)
        glfw.set_framebuffer_size_callback(window, framebuffer_size)
        glfw.set_window_focus_callback(window, focus)

        previous = time.monotonic()
        remaining = 0.
        while not glfw.window_should_close(window):
            glfw.poll_events()
            now = time.monotonic()
            puck.sample_if_held(now)
            remaining += min((now - previous) * speed, .10)
            previous = now
            while remaining >= env.dt:
                live.step()
                remaining -= env.dt
            width, height = glfw.get_framebuffer_size(window)
            if width <= 0 or height <= 0:
                time.sleep(1 / 60)
                continue

            viewport = mujoco.MjrRect(0, 0, width, height)
            mujoco.mjv_updateScene(model, data, options, None, view.camera,
                                    mujoco.mjtCatBit.mjCAT_ALL.value, scene)
            mujoco.mjr_render(viewport, scene, context)
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL.value,
                               mujoco.mjtGridPos.mjGRID_TOPLEFT.value, viewport,
                               'Press and drag the puck\nRelease to throw',
                               f"Robot {live.score['robot']} | Opponent {live.score['opponent']}\n",
                               context)
            glfw.swap_buffers(window)
    finally:
        if context is not None:
            context.free()
        if window:
            glfw.destroy_window(window)
        glfw.terminate()

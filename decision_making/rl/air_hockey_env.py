
# air_hockey_env.py

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


MODEL_PATH = Path(__file__).parent.parent/"physics"/"air_hockey.xml"


class AirHockeyPhysics:
    """MuJoCo physics wrapper, independent of any RL policy."""

    DT = 0.002
    FRAME_SKIP = 10

    WIDTH = 0.6564
    LENGTH = 1.358
    GOAL_WIDTH = 0.144  # Clear gap between capsule end caps.
    PUCK_RADIUS = 0.0275

    def __init__(self, model_path=MODEL_PATH):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)

        self.model.opt.timestep = self.DT

        # Cache joint and actuator indices.
        self.puck_x_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "puck_x"
        )
        self.puck_y_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "puck_y"
        )
        self.mallet_x_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "mallet_x"
        )
        self.mallet_y_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "mallet_y"
        )

        self.mallet_x_act = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR,
            "mallet_x_target"
        )
        self.mallet_y_act = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR,
            "mallet_y_target"
        )

        # qpos and qvel addresses are not necessarily the joint IDs.
        self.qpos = {
            name: self.model.jnt_qposadr[jid]
            for name, jid in [
                ("puck_x", self.puck_x_id),
                ("puck_y", self.puck_y_id),
                ("mallet_x", self.mallet_x_id),
                ("mallet_y", self.mallet_y_id),
            ]
        }
        self.qvel = {
            name: self.model.jnt_dofadr[jid]
            for name, jid in [
                ("puck_x", self.puck_x_id),
                ("puck_y", self.puck_y_id),
                ("mallet_x", self.mallet_x_id),
                ("mallet_y", self.mallet_y_id),
            ]
        }

        self.score = {"robot": 0, "opponent": 0}
        self.reset()

    def reset(self, puck_position=(0.3282, 0.679),
              puck_velocity=(0.0, 0.0),
              mallet_position=(0.3282, 0.2)):
        """Reset the state and optionally specify initial conditions."""
        mujoco.mj_resetData(self.model, self.data)

        self.data.qpos[self.qpos["puck_x"]] = puck_position[0]
        self.data.qpos[self.qpos["puck_y"]] = puck_position[1]

        self.data.qvel[self.qvel["puck_x"]] = puck_velocity[0]
        self.data.qvel[self.qvel["puck_y"]] = puck_velocity[1]

        self.data.qpos[self.qpos["mallet_x"]] = mallet_position[0]
        self.data.qpos[self.qpos["mallet_y"]] = mallet_position[1]

        self.data.ctrl[self.mallet_x_act] = mallet_position[0]
        self.data.ctrl[self.mallet_y_act] = mallet_position[1]

        self.score = {"robot": 0, "opponent": 0}

        mujoco.mj_forward(self.model, self.data)
        return self.get_state()

    def set_mallet_target(self, x, y):
        """Command a target position in meters."""
        x = float(np.clip(x, *self.model.actuator_ctrlrange[self.mallet_x_act]))
        y = float(np.clip(y, *self.model.actuator_ctrlrange[self.mallet_y_act]))

        self.data.ctrl[self.mallet_x_act] = x
        self.data.ctrl[self.mallet_y_act] = y

    def step(self, n=FRAME_SKIP):
        """Advance n physics steps."""
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    def get_state(self):
        """Return positions and velocities in SI units."""
        q = self.qpos
        v = self.qvel

        return {
            "puck_x": float(self.data.qpos[q["puck_x"]]),
            "puck_y": float(self.data.qpos[q["puck_y"]]),
            "puck_vx": float(self.data.qvel[v["puck_x"]]),
            "puck_vy": float(self.data.qvel[v["puck_y"]]),
            "mallet_x": float(self.data.qpos[q["mallet_x"]]),
            "mallet_y": float(self.data.qpos[q["mallet_y"]]),
            "mallet_vx": float(self.data.qvel[v["mallet_x"]]),
            "mallet_vy": float(self.data.qvel[v["mallet_y"]]),
        }

    def check_goal(self):
        """Return 'robot', 'opponent', or None."""
        s = self.get_state()
        goal_limit = self.GOAL_WIDTH / 2 - self.PUCK_RADIUS

        if abs(s["puck_x"] - self.WIDTH / 2) >= goal_limit:
            return None

        if s["puck_y"] < 0:
            return "robot"

        if s["puck_y"] > self.LENGTH:
            return "opponent"

        return None


class AirHockeyEnv(gym.Env):
    """Minimal Gymnasium environment for PPO experiments."""

    metadata = {"render_modes": []}

    def __init__(self, max_episode_steps=2000):
        super().__init__()

        self.physics = AirHockeyPhysics()
        self.max_episode_steps = max_episode_steps
        self.steps = 0

        # Action = normalized desired mallet x and y.
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        # [puck x, y, vx, vy, mallet x, y, vx, vy]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(8,), dtype=np.float32
        )

        self.previous_puck_y = 0.0

    def _observation(self):
        s = self.physics.get_state()
        return np.array([
            s["puck_x"], s["puck_y"],
            s["puck_vx"], s["puck_vy"],
            s["mallet_x"], s["mallet_y"],
            s["mallet_vx"], s["mallet_vy"],
        ], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        options = options or {}
        puck_x = self.physics.WIDTH / 2 + self.np_random.uniform(-0.20, 0.20)
        puck_y = self.physics.LENGTH / 2 + self.np_random.uniform(-0.15, 0.15)
        puck_vx = self.np_random.uniform(-0.25, 0.25)
        puck_vy = self.np_random.uniform(-0.5, 0.5)

        if "puck_position" in options:
            puck_x, puck_y = options["puck_position"]
        if "puck_velocity" in options:
            puck_vx, puck_vy = options["puck_velocity"]

        self.physics.reset(
            puck_position=(puck_x, puck_y),
            puck_velocity=(puck_vx, puck_vy),
        )

        self.steps = 0
        self.previous_puck_y = puck_y

        return self._observation(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        # Convert normalized actions into physical coordinates.
        bounds = self.physics.model.actuator_ctrlrange[
            [self.physics.mallet_x_act, self.physics.mallet_y_act]
        ]
        target_x, target_y = bounds[:, 0] + (action + 1.0) * 0.5 * (bounds[:, 1] - bounds[:, 0])

        self.physics.set_mallet_target(target_x, target_y)
        self.physics.step()

        self.steps += 1
        s = self.physics.get_state()

        # Positive reward for moving the puck toward the opponent.
        reward = 2.0 * (s["puck_y"] - self.previous_puck_y)
        self.previous_puck_y = s["puck_y"]

        goal = self.physics.check_goal()
        terminated = goal is not None

        if goal == "opponent":
            reward += 10.0
            self.physics.score["robot"] += 1
        elif goal == "robot":
            reward -= 10.0
            self.physics.score["opponent"] += 1

        truncated = self.steps >= self.max_episode_steps

        return self._observation(), float(reward), (
            terminated
        ), truncated, {"goal": goal, "score": dict(self.physics.score)}

    def close(self):
        pass

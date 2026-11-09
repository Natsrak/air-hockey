"""Small MuJoCo physics wrapper for the 2-D air-hockey model.

All positions are in metres, velocities in metres/second, and time in seconds.
The origin is the robot-end bottom-left corner; +x spans width and +y points
toward the opponent. Joint positions and actuator targets use this same frame.
This module deliberately does not depend on Gymnasium or the RL code.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import mujoco
import numpy as np


DEFAULT_MODEL_PATH = Path(__file__).with_name("air_hockey.xml")


class AirHockeyPhysics:
    """Load, reset, step, and inspect the MuJoCo air-hockey simulation."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path).expanduser().resolve()
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)

        # Cache joint qpos/dof addresses so this remains robust if joint order changes.
        self._qpos = {
            name: int(self.model.jnt_qposadr[mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, name
            )])
            for name in ("puck_x", "puck_y", "mallet_x", "mallet_y")
        }
        self._dof = {
            name: int(self.model.jnt_dofadr[mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, name
            )])
            for name in ("puck_x", "puck_y", "mallet_x", "mallet_y")
        }
        self._actuator = {
            name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in ("mallet_x_target", "mallet_y_target")
        }
        self._puck_body = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "puck"
        )
        self._mallet_body = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "mallet"
        )
        if any(i < 0 for i in (*self._qpos.values(), *self._dof.values(),
                               *self._actuator.values(), self._puck_body,
                               self._mallet_body)):
            raise ValueError(f"Model is missing an expected joint/body/actuator: {self.model_path}")

        self.reset()

    def reset(
        self,
        puck_position: tuple[float, float] = (0.3282, 0.679),
        puck_velocity: tuple[float, float] = (0.0, 0.0),
        mallet_position: tuple[float, float] = (0.3282, 0.2),
        mallet_velocity: tuple[float, float] = (0.0, 0.0),
    ) -> dict[str, float]:
        """Reset the simulation to requested planar positions and velocities.

        MuJoCo's joint limits still apply. Positions are clamped to the model's
        configured ranges, and actuator targets are synchronized to the mallet.
        """
        mujoco.mj_resetData(self.model, self.data)
        self._set_joint("puck_x", puck_position[0])
        self._set_joint("puck_y", puck_position[1])
        self._set_joint("mallet_x", mallet_position[0])
        self._set_joint("mallet_y", mallet_position[1])
        self._set_velocity("puck_x", puck_velocity[0])
        self._set_velocity("puck_y", puck_velocity[1])
        self._set_velocity("mallet_x", mallet_velocity[0])
        self._set_velocity("mallet_y", mallet_velocity[1])
        self.data.ctrl[self._actuator["mallet_x_target"]] = self.data.qpos[self._qpos["mallet_x"]]
        self.data.ctrl[self._actuator["mallet_y_target"]] = self.data.qpos[self._qpos["mallet_y"]]
        mujoco.mj_forward(self.model, self.data)
        return self.get_state()

    def step(
        self,
        n_steps: int = 1,
        mallet_target: tuple[float, float] | None = None,
    ) -> dict[str, float]:
        """Advance by ``n_steps`` MuJoCo steps, optionally commanding the mallet.

        ``mallet_target`` is an (x, y) position in metres. The model's actuator
        control ranges constrain the target to the configured workspace.
        """
        if n_steps < 1:
            raise ValueError("n_steps must be at least 1")
        if mallet_target is not None:
            for axis, value in zip(("x", "y"), mallet_target):
                actuator = self._actuator[f"mallet_{axis}_target"]
                lo, hi = self.model.actuator_ctrlrange[actuator]
                self.data.ctrl[actuator] = np.clip(value, lo, hi)
        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)
        return self.get_state()

    def get_state(self) -> dict[str, float]:
        """Return planar positions, velocities, and simulation time."""
        state = {"time": float(self.data.time)}
        for body_name, body_id in (("puck", self._puck_body), ("mallet", self._mallet_body)):
            state[f"{body_name}_x"] = float(self.data.xpos[body_id, 0])
            state[f"{body_name}_y"] = float(self.data.xpos[body_id, 1])
            # Body planar velocity, expressed in world coordinates.
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(
                self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
                body_id, velocity, 0
            )
            state[f"{body_name}_vx"] = float(velocity[3])
            state[f"{body_name}_vy"] = float(velocity[4])
        return state

    def close(self) -> None:
        """Provided for symmetry with later simulation/environment wrappers."""
        # MjModel/MjData own no external viewer or file handles.
        return None

    def _set_joint(self, name: str, value: float) -> None:
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        lo, hi = self.model.jnt_range[joint_id]
        self.data.qpos[self._qpos[name]] = np.clip(value, lo, hi)

    def _set_velocity(self, name: str, value: float) -> None:
        self.data.qvel[self._dof[name]] = float(value)

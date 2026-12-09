# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Small MuJoCo physics wrapper for the 2-D air-hockey model.

All positions are in metres, velocities in metres/second, and time in seconds.
The origin is the robot-end bottom-left corner; +x spans width and +y points
toward the opponent. Joint positions and actuator targets use this same frame.
This module deliberately does not depend on Gymnasium or the RL code.
"""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


DEFAULT_MODEL_PATH = Path(__file__).with_name("air_hockey.xml")


class AirHockeyPhysics:
    """Load, reset, step, and inspect the MuJoCo air-hockey simulation."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, *, two_mallets=False,
                 opponent_mode='scripted'):
        """Load the model, trimming or hiding the opponent mallet as requested."""
        self.model_path = Path(model_path).expanduser().resolve()
        self.step_backend = None
        self.puck_probe = None
        self.accelerated_contacts = None
        self.two_mallets = two_mallets
        self.stationary_opponent = two_mallets and opponent_mode == 'stationary'
        # Two live mallets use the XML as-is; otherwise edit it first.
        if two_mallets and not self.stationary_opponent:
            self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        else:
            # Derive single-mallet models from the canonical XML, not the archive.
            # Remove the opponent completely, including its collision geometry.
            root = ET.parse(self.model_path).getroot()
            world = root.find('worldbody')
            opponent = world.find("body[@name='opponent']")
            # Strip or freeze the opponent only if the XML defines one.
            if opponent is not None:
                actuators = root.find('actuator')
                opponent_actuators = [a for a in actuators if a.get('joint', '').startswith('opponent_')]
                # Stationary opponent: keep its geometry as a fixed mocap body.
                if self.stationary_opponent:
                    by_name = {a.get('name'): a for a in opponent_actuators}
                    self.opponent_bounds = np.array([
                        [float(v) for v in by_name[f'opponent_{axis}_target'].get('ctrlrange').split()]
                        for axis in ('x', 'y')])
                    opponent.set('mocap', 'true')
                    # Drop its joints so it no longer moves.
                    for joint in opponent.findall('joint'):
                        opponent.remove(joint)
                else:
                    world.remove(opponent)
                # Remove the opponent's position actuators.
                for actuator in opponent_actuators:
                    actuators.remove(actuator)
                # Runtime reset establishes state; keyframes contain two-player vectors.
                keyframes = root.find('keyframe')
                if keyframes is not None:
                    root.remove(keyframes)
            self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        self.data = mujoco.MjData(self.model)
        # Read the movable opponent's target ranges from its actuators.
        if two_mallets and not self.stationary_opponent:
            self.opponent_bounds = np.array([
                self.model.actuator(f'opponent_{axis}_target').ctrlrange for axis in ('x', 'y')])
            # 'none' mode keeps the opponent but makes it invisible and non-colliding.
            if opponent_mode == 'none':
                geom = self.model.geom('opponent_geom').id
                self.model.geom_contype[geom] = self.model.geom_conaffinity[geom] = 0
                self.model.geom_rgba[geom, 3] = 0
        self._bodies = ('puck', 'mallet', 'opponent') if two_mallets else ('puck', 'mallet')
        self._qpos, self._dof, self._actuator = {}, {}, {}
        self._body_ids = {}
        # Cache joint, DOF and actuator indices for each body.
        for body in self._bodies:
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body)
            # Fail fast on a model missing an expected body.
            if body_id < 0:
                raise ValueError(f'Missing body: {body}')
            self._body_ids[body] = body_id
            # A stationary opponent is a mocap body with no joints.
            if body == 'opponent' and self.stationary_opponent:
                self._opponent_mocap = int(self.model.body_mocapid[body_id])
                continue
            # Each body has one slide joint per table axis.
            for axis in ('x', 'y'):
                name = f'{body}_{axis}'
                joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                # Fail fast on a missing joint.
                if joint < 0:
                    raise ValueError(f'Missing joint: {name}')
                self._qpos[name] = int(self.model.jnt_qposadr[joint])
                self._dof[name] = int(self.model.jnt_dofadr[joint])
                # Only mallets are actuated; the puck moves freely.
                if body != 'puck':
                    actuator = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name+'_target')
                    # Fail fast on a missing actuator.
                    if actuator < 0:
                        raise ValueError(f'Missing actuator: {name}_target')
                    self._actuator[name+'_target'] = actuator
        self._puck_body = self._body_ids['puck']
        self._mallet_body = self._body_ids['mallet']
        self.reset()

    def reset(
        self,
        puck_position: tuple[float, float] = (0.3282, 0.679),
        puck_velocity: tuple[float, float] = (0.0, 0.0),
        mallet_position: tuple[float, float] = (0.3282, 0.2),
        mallet_velocity: tuple[float, float] = (0.0, 0.0),
        opponent_position: tuple[float, float] = (0.3282, 1.158),
        opponent_velocity: tuple[float, float] = (0.0, 0.0),
    ) -> dict[str, float]:
        """Reset the simulation to requested planar positions and velocities.

        MuJoCo's joint limits still apply. Positions are clamped to the model's
        configured ranges, and actuator targets are synchronized to the mallet.
        """
        mujoco.mj_resetData(self.model, self.data)
        self.accelerated_contacts = None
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
        # Place the opponent: mocap pose, or joint state plus matching target.
        if self.stationary_opponent:
            self.data.mocap_pos[self._opponent_mocap, :2] = opponent_position
        elif self.two_mallets:
            # Set the opponent's joints and hold its actuator at the new position.
            for axis, position, velocity in zip(('x', 'y'), opponent_position, opponent_velocity):
                name = f'opponent_{axis}'
                self._set_joint(name, position)
                self._set_velocity(name, velocity)
                self.data.ctrl[self._actuator[name+'_target']] = self.data.qpos[self._qpos[name]]
        mujoco.mj_forward(self.model, self.data)
        return self.get_state()

    def step(
        self,
        n_steps: int = 1,
        mallet_target: tuple[float, float] | None = None,
        opponent_target: tuple[float, float] | None = None,
    ) -> dict[str, float]:
        """Advance by ``n_steps`` MuJoCo steps, optionally commanding the mallet.

        ``mallet_target`` is an (x, y) position in metres. The model's actuator
        control ranges constrain the target to the configured workspace.
        """
        # Need at least one physics step.
        if n_steps < 1:
            raise ValueError("n_steps must be at least 1")
        # Only a movable opponent accepts targets.
        if opponent_target is not None and (not self.two_mallets or self.stationary_opponent):
            raise ValueError('Opponent target requires a movable opponent')
        # Clip each mallet target into its actuator range.
        for body, target in (('mallet', mallet_target), ('opponent', opponent_target)):
            # Leave this mallet's previous target in place.
            if target is None:
                continue
            # Reject malformed or non-finite targets.
            if np.asarray(target).shape != (2,) or not np.isfinite(target).all():
                raise ValueError('Targets must be finite XY pairs')
            # Write one actuator target per axis.
            for axis, value in zip(('x', 'y'), target):
                actuator = self._actuator[f'{body}_{axis}_target']
                lo, hi = self.model.actuator_ctrlrange[actuator]
                self.data.ctrl[actuator] = np.clip(value, lo, hi)
        # Plain MuJoCo stepping unless an accelerated backend is attached.
        if self.step_backend is None:
            # Integrate the requested number of physics steps.
            for _ in range(n_steps):
                mujoco.mj_step(self.model, self.data)
            # Refresh derived positions/velocities after integration, before observation.
            mujoco.mj_forward(self.model, self.data)
        else:
            # Let the attached backend advance one step at a time.
            for _ in range(n_steps):
                self.step_backend(self)
        return self.get_state()

    def set_puck_state(self, position, velocity=(0., 0.)) -> None:
        """Place the puck without resetting the mallets or simulation clock."""
        # Reject malformed or non-finite puck state.
        if any(np.asarray(xy).shape != (2,) or not np.isfinite(xy).all()
               for xy in (position, velocity)):
            raise ValueError('Puck position and velocity must be finite XY pairs')
        # Write the puck's joint position and velocity per axis.
        for axis, coordinate, speed in zip(('x', 'y'), position, velocity):
            name = f'puck_{axis}'
            self._set_joint(name, coordinate)
            self._set_velocity(name, speed)
            self.data.qacc_warmstart[self._dof[name]] = 0.
        mujoco.mj_forward(self.model, self.data)
        self.accelerated_contacts = None

    @property
    def puck_contacts(self):
        """Contact records used by puck-based reward and termination logic."""
        # Prefer contacts reported by an accelerated backend.
        if self.accelerated_contacts is not None:
            return self.accelerated_contacts
        return self.data.contact

    def get_state(self) -> dict[str, float]:
        """Return planar positions, velocities, and simulation time."""
        state = {"time": float(self.data.time)}
        # Report position and velocity for every tracked body.
        for body_name, body_id in self._body_ids.items():
            state[f"{body_name}_x"] = float(self.data.xpos[body_id, 0])
            state[f"{body_name}_y"] = float(self.data.xpos[body_id, 1])
            # Body planar velocity, expressed in world coordinates.
            if self.accelerated_contacts is None:
                velocity = np.zeros(6)
                mujoco.mj_objectVelocity(
                    self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
                    body_id, velocity, 0
                )
                vx, vy = velocity[3:5]
            else:
                vx, vy = (self.data.qvel[self._dof[f'{body_name}_{axis}']] for axis in ('x', 'y'))
            state[f"{body_name}_vx"] = float(vx)
            state[f"{body_name}_vy"] = float(vy)
        return state

    def close(self) -> None:
        """Provided for symmetry with later simulation/environment wrappers."""
        # MjModel/MjData own no external viewer or file handles.
        return None

    def check_goal(self) -> str | None:
        """Return the conceded goal end, once the whole puck crosses its line.

        Read table and goal-mouth geometry from the model, in world coordinates.
        'robot' is the low-Y goal; this names the goal, not the scoring player.
        """
        puck_x, puck_y = self.data.xpos[self._puck_body, :2]
        radius = float(self.model.geom('puck_geom').size[0])
        table = self.model.geom('table')
        low_y, high_y = table.pos[1]-table.size[1], table.pos[1]+table.size[1]
        # Test each end's goal line for a full puck crossing.
        for side, prefix, crossed in (
            ('robot', 'rail_end_neg', puck_y + radius < low_y),
            ('opponent', 'rail_end_pos', puck_y - radius > high_y),
        ):
            # Skip ends the puck has not fully crossed.
            if not crossed:
                continue
            opening_min, opening_max = self.goal_puck_center_bounds(prefix)
            # Count it only if the puck went through the goal mouth.
            if opening_min <= puck_x <= opening_max:
                return side
        return None

    def goal_puck_center_bounds(self, rail_prefix: str) -> tuple[float, float]:
        """Goal opening in X, inset by the puck radius on both sides."""
        left = self.model.geom(f'{rail_prefix}_left')
        right = self.model.geom(f'{rail_prefix}_right')
        radius = float(self.model.geom('puck_geom').size[0])
        return (float(left.pos[0]+left.size[1]+left.size[0])+radius,
                float(right.pos[0]-right.size[1]-right.size[0])-radius)

    def _set_joint(self, name: str, value: float) -> None:
        """Set a joint position, clamped to its range."""
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        lo, hi = self.model.jnt_range[joint_id]
        self.data.qpos[self._qpos[name]] = np.clip(value, lo, hi)

    def _set_velocity(self, name: str, value: float) -> None:
        """Set a joint velocity."""
        self.data.qvel[self._dof[name]] = float(value)

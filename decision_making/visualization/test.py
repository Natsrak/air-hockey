from pathlib import Path
import sys

import time

import mujoco
import mujoco.viewer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from physics.air_hockey_physics import AirHockeyPhysics

physics = AirHockeyPhysics()
physics.reset(puck_position=(0.3282, 0.679), puck_velocity=(3.0, 0.0))

for i in range(150):
    state = physics.step()
    print(f"Step {i}: x = {state['puck_x']:.4f}, vx = {state['puck_vx']:.4f}")
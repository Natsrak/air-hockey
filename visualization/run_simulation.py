# run_simulation.py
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

def main():
    # Initialize your physics wrapper
    physics = AirHockeyPhysics()
    
    # Set an initial position and a high velocity toward the right wall
    physics.reset(puck_position=(0.0, 0.0), puck_velocity=(0.001, -0.1))
    # physics.reset(puck_position=(0.0, 0.0), puck_velocity=(10, 0.5))

    # Launch the passive interactive viewer
    with mujoco.viewer.launch_passive(physics.model, physics.data) as viewer:
        while viewer.is_running():
            step_start = time.time()

            # Step the simulation forward a few substeps per frame for smooth rendering
            physics.step(n_steps=100)
            
            # Sync the viewer with the latest MuJoCo data state
            viewer.sync()

            # Throttle loop to match real-time physics speed
            elapsed = time.time() - step_start
            expected_time = physics.model.opt.timestep * 5
            if elapsed < expected_time:
                time.sleep(expected_time - elapsed)

if __name__ == "__main__":
    main()

# run_simulation.py

import time

import mujoco.viewer

from air_hockey_env import AirHockeyPhysics


physics = AirHockeyPhysics()

# Launch the puck diagonally toward the opponent's end.
physics.reset(
    puck_position=(0.0, 0.0),
    puck_velocity=(0.30, -0.65),
    mallet_position=(0.0, 0.65),
)

with mujoco.viewer.launch_passive(
    physics.model, physics.data
) as viewer:

    while viewer.is_running():
        start = time.perf_counter()

        physics.step()

        # Keep the viewer synchronized with the simulation.
        viewer.sync()

        # Approximately real-time playback.
        elapsed = time.perf_counter() - start
        remaining = physics.DT * physics.FRAME_SKIP - elapsed

        if remaining > 0:
            time.sleep(remaining)

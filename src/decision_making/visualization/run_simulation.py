# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Watch the raw table physics (no policy) in the shared viewer theme.

Run from src/:
    python -m decision_making.visualization.run_simulation     (Windows / Linux)
    mjpython -m decision_making.visualization.run_simulation   (macOS)

AI attribution: rewritten by Claude Code (Dec 2026) to use the shared theme.
"""
import time

import mujoco.viewer

from decision_making.physics.air_hockey_physics import AirHockeyPhysics
from decision_making.visualization.theme import style_passive_viewer


def main():
    """Bounce a puck around the policy-free table in a themed viewer."""
    physics = AirHockeyPhysics()
    # Launch the puck toward the right rail so it banks around the table.
    physics.reset(puck_position=(0.3282, 0.679), puck_velocity=(1, 0.5))
    with mujoco.viewer.launch_passive(physics.model, physics.data) as viewer:
        style_passive_viewer(viewer, physics.model)
        frame = physics.model.opt.timestep * 5
        # Step five ticks per frame, paced to real time.
        while viewer.is_running():
            started = time.time()
            physics.step(n_steps=5)
            viewer.sync()
            time.sleep(max(0., frame - (time.time() - started)))


# Run as a script.
if __name__ == '__main__':
    main()

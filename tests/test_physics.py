"""Physics-only smoke tests; no Gymnasium or RL imports required."""
from pathlib import Path
import sys

import numpy as np

# Allows `python tests/test_physics.py` from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from physics.air_hockey_physics import AirHockeyPhysics


def test_model_loads():
    physics = AirHockeyPhysics()
    assert physics.model.nq == 4
    assert physics.model.nv == 4
    assert physics.model.nu == 2
    physics.close()


def test_reset_and_finite_state():
    physics = AirHockeyPhysics()
    state = physics.reset(puck_position=(0.1, -0.2), puck_velocity=(0.3, 0.1))
    assert np.isclose(state["puck_x"], 0.1, atol=1e-6)
    assert np.isclose(state["puck_y"], -0.2, atol=1e-6)
    for _ in range(100):
        state = physics.step()
    assert np.isfinite(list(state.values())).all()
    state = physics.reset()
    assert abs(state["puck_x"]) < 1e-6
    assert abs(state["puck_y"]) < 1e-6
    assert abs(state["time"]) < 1e-12
    physics.close()


def test_puck_bounces_off_side_wall():
    physics = AirHockeyPhysics()
    # Start near the right wall, moving toward it.
    physics.reset(puck_position=(0.27, 0.0), puck_velocity=(1.0, 0.0))
    for _ in range(150):
        physics.step()
    state = physics.get_state()
    # Collision should reverse the puck's x velocity; friction may reduce its speed.
    assert state["puck_vx"] < 0, state
    physics.close()


def test_mallet_can_be_commanded():
    physics = AirHockeyPhysics()
    physics.reset()
    state = physics.step(n_steps=100, mallet_target=(-0.12, 0.2))
    assert np.isfinite([state["mallet_x"], state["mallet_y"]]).all()
    # Position control is dynamic, so allow tolerance while checking motion occurred.
    assert state["mallet_x"] > -0.18
    assert state["mallet_y"] < 0.35
    physics.close()


if __name__ == "__main__":
    test_model_loads()
    test_reset_and_finite_state()
    test_puck_bounces_off_side_wall()
    test_mallet_can_be_commanded()
    print("Physics smoke tests passed.")

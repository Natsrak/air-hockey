
# test_physics.py

import gymnasium as gym
import numpy as np
import mujoco

from rl.air_hockey_env import AirHockeyPhysics, AirHockeyEnv
    # Run Gymnasium's API checker.
from gymnasium.utils.env_checker import check_env


def test_physics():
    physics = AirHockeyPhysics()

    # Verify that the model has loaded.
    assert physics.model.nq == 4
    assert physics.model.nv == 4
    assert physics.model.nu == 2

    # A puck moving toward a side wall should bounce.
    physics.reset(
        puck_position=(0.50, 0.0),
        puck_velocity=(1.0, 0.0),
    )

    for _ in range(100):
        physics.step(1)

    state = physics.get_state()
    assert np.isfinite(list(state.values())).all()

    # Verify that reset restores the initial state.
    physics.reset()
    state = physics.get_state()

    assert abs(state["puck_x"]) < 1e-6
    assert abs(state["puck_y"]) < 1e-6

    print("Physics smoke test passed.")


def test_gymnasium():
    env = AirHockeyEnv()

    check_env(env)

    obs, info = env.reset(seed=42)
    assert env.observation_space.contains(obs)

    for _ in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)

        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    print("Gymnasium smoke test passed.")


if __name__ == "__main__":
    test_physics()
    test_gymnasium()

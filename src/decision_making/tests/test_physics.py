# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Physics-only smoke tests; no Gymnasium or RL imports required."""
from pathlib import Path
import sys

import numpy as np
import pytest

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
    state = physics.reset(puck_position=(0.1, 0.479), puck_velocity=(0.3, 0.1))
    assert np.isclose(state["puck_x"], 0.1, atol=1e-6)
    assert np.isclose(state["puck_y"], 0.479, atol=1e-6)
    for _ in range(100):
        state = physics.step()
    assert np.isfinite(list(state.values())).all()
    state = physics.reset()
    assert abs(state["puck_x"] - 0.3282) < 1e-6
    assert abs(state["puck_y"] - 0.679) < 1e-6
    assert abs(state["time"]) < 1e-12
    physics.close()


def test_puck_bounces_off_side_wall():
    physics = AirHockeyPhysics()
    # Start near the right wall, moving toward it.
    physics.reset(puck_position=(0.5982, 0.679), puck_velocity=(1.0, 0.0))
    for _ in range(50):
        physics.step()
    state = physics.get_state()
    # Collision should reverse the puck's x velocity; friction may reduce its speed.
    assert state["puck_vx"] < 0, state
    physics.close()


@pytest.mark.parametrize('paddle,y,direction', [('mallet', .20, 1.), ('opponent', 1.158, -1.)])
def test_puck_separates_from_paddle_after_planar_overlap(paddle, y, direction):
    physics = AirHockeyPhysics(two_mallets=True)
    model = physics.model
    puck_geom = model.geom('puck_geom')
    paddle_geom = model.geom(paddle + '_geom')
    touching_distance = float(puck_geom.size[0] + paddle_geom.size[0])
    center_x = .3282
    try:
        for overlap in (.0005, .002, .005):
            physics.reset(puck_position=(center_x, y + direction * (touching_distance - overlap)))
            contacts = [c for c in physics.data.contact
                        if {c.geom1, c.geom2} == {puck_geom.id, paddle_geom.id} and c.dist < 0.]
            assert contacts and all(abs(c.frame[2]) < .05 for c in contacts)
            state = physics.step(n_steps=50)
            assert direction * (state['puck_y'] - state[paddle + '_y']) > touching_distance
    finally:
        physics.close()


def test_head_on_paddle_restitution_remains_near_point_four():
    physics = AirHockeyPhysics()
    center_x, paddle_y = .3282, .2
    radius = float(physics.model.geom('puck_geom').size[0] +
                   physics.model.geom('mallet_geom').size[0])
    try:
        for speed in (.25, .5, 1., 2.):
            for phase in (.07, .33, .74, .95):
                gap = speed * physics.model.opt.timestep * (10 + phase)
                physics.reset(puck_position=(center_x, paddle_y + radius + gap),
                              puck_velocity=(0., -speed))
                for _ in range(55):
                    state = physics.step()
                    relative_speed = state['puck_vy'] - state['mallet_vy']
                    if relative_speed > 0:
                        break
                assert .35 < relative_speed / speed < .45
    finally:
        physics.close()


def test_mallet_can_be_commanded():
    physics = AirHockeyPhysics()
    physics.reset()
    state = physics.step(n_steps=100, mallet_target=(0.45, 0.1))
    assert np.isfinite([state["mallet_x"], state["mallet_y"]]).all()
    # Position control is dynamic, so allow tolerance while checking motion occurred.
    assert state["mallet_x"] > 0.3282
    assert state["mallet_y"] < 0.2
    physics.close()


if __name__ == "__main__":
    test_model_loads()
    test_reset_and_finite_state()
    test_puck_bounces_off_side_wall()
    test_mallet_can_be_commanded()
    print("Physics smoke tests passed.")


def test_joint_positions_match_world_coordinates():
    physics = AirHockeyPhysics()
    physics.reset(puck_position=(0.42, 0.85), mallet_position=(0.2, 0.3))
    state = physics.get_state()
    for name in ('puck_x', 'puck_y', 'mallet_x', 'mallet_y'):
        assert np.isclose(state[name], physics.data.qpos[physics._qpos[name]])
    assert np.allclose(physics.data.ctrl, [0.2, 0.3])


def test_playing_surface_and_mallet_workspace():
    physics = AirHockeyPhysics()
    table = physics.model.geom('table')
    assert np.allclose(table.pos[:2] - table.size[:2], [0, 0])
    assert np.allclose(table.pos[:2] + table.size[:2], [0.6564, 1.358])
    physics.step(mallet_target=(10, -10))
    assert np.allclose(physics.data.ctrl, [0.6197, 0.0367])
    for axis in ('x', 'y'):
        assert np.allclose(physics.model.joint(f'mallet_{axis}').range,
                           physics.model.actuator(f'mallet_{axis}_target').ctrlrange)


def test_all_corner_nubs_contact_puck_before_straight_rail():
    import mujoco

    physics = AirHockeyPhysics()
    for corner, x, y, sx, sy in [
        ('ul', 0, 1.358, 1, -1), ('ur', .6564, 1.358, -1, -1),
        ('ll', 0, 0, 1, 1), ('lr', .6564, 0, -1, 1),
    ]:
        for rail, position in [
            ('end', (x + sx * .104775, y + sy * .0285)),
            ('side', (x + sx * .0285, y + sy * .104775)),
        ]:
            physics.reset(puck_position=position)
            nub = physics.model.geom(f'nub_{corner}_{rail}')
            assert np.isclose(nub.size[0], .0015)
            assert np.isclose(2 * (nub.size[0] + nub.size[1]), .009525)
            assert np.allclose(nub.solref, physics.model.geom('corner_ur_0').solref)
            assert np.allclose(nub.solimp, physics.model.geom('corner_ur_0').solimp)
            puck_id = physics.model.geom('puck_geom').id
            contacts = [c for c in physics.data.contact if puck_id in (c.geom1, c.geom2)]
            assert any(nub.id in (c.geom1, c.geom2) for c in contacts), (corner, rail)
            for contact in contacts:
                other = contact.geom2 if contact.geom1 == puck_id else contact.geom1
                name = mujoco.mj_id2name(physics.model, mujoco.mjtObj.mjOBJ_GEOM, other)
                assert not name.startswith('rail_'), (corner, rail, name)


def test_puck_bounces_off_measured_nub():
    physics = AirHockeyPhysics()
    physics.reset(puck_position=(.6564 - .05, 1.358 - .104775),
                  puck_velocity=(1, 0))
    state = physics.step(n_steps=40)
    assert state['puck_vx'] < 0
    assert np.isfinite(list(state.values())).all()

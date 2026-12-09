# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Check regeneration, measurement changes, and preservation of physics settings."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from physics.generate_geometry import generate, START, END

PHYSICS = Path(__file__).resolve().parents[1] / 'physics'


def inputs():
    return (PHYSICS / 'air_hockey.xml').read_text(), json.loads((PHYSICS / 'table_geometry.json').read_text())


def test_committed_geometry_matches_measurements():
    xml, config = inputs()
    assert generate(xml, config) == xml


def test_changed_measurements_regenerate_valid_model_and_preserve_settings():
    xml, config = inputs()
    config.update(corner_inner_radius_mm=70, nub_width_mm=10, nub_protrusion_mm=2,
                  nub_center_from_corner_mm=110, corner_material_extent_mm=110)
    updated = generate(xml, config)
    assert updated.split(START)[0] == xml.split(START)[0]
    assert updated.split(END)[1] == xml.split(END)[1]
    model = mujoco.MjModel.from_xml_string(updated)
    assert np.isclose(model.geom('nub_ur_end').size[0], .002)
    assert np.isclose(model.geom('nub_ur_end').pos[0], .6564-.110)
    # Capsule outer centerline is one rail radius beyond the inside circular arc.
    root = ET.fromstring(updated)
    segment = root.find("./worldbody/geom[@name='corner_ll_0']")
    coords = np.array(list(map(float, segment.get('fromto').split()))).reshape(2,3)
    assert np.allclose(np.linalg.norm(coords[:,:2] - [.070,.070], axis=1), .078)
    assert generate(updated, config) == updated


@pytest.mark.parametrize('changes', [
    {'nub_protrusion_mm': 0}, {'nub_width_mm': 2}, {'corner_inner_radius_mm': 120},
    {'corner_segments': 4.5}, {'nub_center_from_corner_mm': float('nan')},
])
def test_invalid_measurements_rejected(changes):
    xml, config = inputs()
    config.update(changes)
    with pytest.raises(ValueError):
        generate(xml, config)

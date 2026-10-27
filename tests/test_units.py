from trajectory_planning.units import (
    m_to_mm,
    mm_to_m,
    s_to_ms,
    ms_to_s,
    mps_to_mm_per_ms,
    mps2_to_mm_per_ms2,
)

def test_position_conversion():
    assert m_to_mm(0.3282) == 328.2
    assert mm_to_m(328.2) == 0.3282


def test_time_conversion():
    assert s_to_ms(0.25) == 250.0
    assert ms_to_s(250.0) == 0.25


def test_velocity_conversion():
    assert mps_to_mm_per_ms(0.5) == 0.5


def test_acceleration_conversion():
    assert mps2_to_mm_per_ms2(1000.0) == 1.0
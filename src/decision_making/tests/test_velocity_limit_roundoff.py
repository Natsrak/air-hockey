# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
import copy
import numpy as np
import pytest
from decision_making.physics.gantry_motion import (
    CubicGantry1D, CubicGantry2D, MotionLimits,
    TimedVelocityGantry2D, VelocityGantry2D,
)


@pytest.mark.parametrize('position,duration',[(.4,.5),(.4,.6),(.6,1.)])
def test_exact_motor_speed_limit_is_feasible(position,duration):
    motion=TimedVelocityGantry2D([[0,1],[0,1]],1.5,7,7,7)
    motion.reset([.2,.2])
    assert motion.command([position,position,.75,.75,duration])
    np.testing.assert_allclose(motion.advance(duration)[1],[.75,.75],atol=1e-12)


@pytest.mark.parametrize('cls',[VelocityGantry2D,TimedVelocityGantry2D])
def test_real_overspeed_still_rejected_without_changing_trajectory(cls):
    motion=cls([[0,1],[0,1]],1.5,7,7,7)
    motion.reset([.2,.2])
    before=copy.deepcopy(motion.__dict__)
    request=[.4,.4,.750001,.750001]
    if cls is TimedVelocityGantry2D:request.append(.5)
    assert not motion.command(request)
    for key in ['coefficients','target','duration','elapsed','arrival_velocity','brake_seconds','request']:
        np.testing.assert_equal(motion.__dict__[key],before[key])


def test_shared_checker_accepts_roundoff_but_rejects_acceleration_and_bounds():
    motion=VelocityGantry2D([[0,1],[0,1]],1.5,7,7,7)
    motion._proposed_velocity=np.array([.75,.75])
    assert motion._candidate(np.array([.2,.2]),np.zeros(2),np.array([.4,.4]),.5) is not None
    assert motion._candidate(np.array([.2,.2]),np.zeros(2),np.array([.4,.4]),.05) is None
    assert not motion.command([.99,.99,.75,.75])


@pytest.mark.parametrize('field', ['max_speed', 'max_acceleration', 'max_acceleration_x'])
def test_1d_cubic_extrema_tolerate_only_roundoff(field):
    limits = dict(x_min=0, x_max=1, max_speed=.6,
                  max_acceleration=4.8, max_acceleration_x=4.8)
    motion = CubicGantry1D(MotionLimits(**limits))
    assert motion._candidate(.2, 0., .4, .5) is not None
    limits[field] *= 1 - 1e-6
    motion = CubicGantry1D(MotionLimits(**limits))
    assert motion._candidate(.2, 0., .4, .5) is None


@pytest.mark.parametrize('field', ['max_speed', 'max_acceleration', 'max_acceleration_x', 'max_acceleration_y'])
def test_2d_cubic_extrema_tolerate_only_roundoff(field):
    limits = dict(max_speed=1.2, max_acceleration=9.6,
                  max_acceleration_x=4.8, max_acceleration_y=4.8)
    start, end = np.array([.2, .2]), np.array([.4, .4])
    motion = CubicGantry2D([[0, 1], [0, 1]], **limits)
    assert motion._candidate(start, np.zeros(2), end, .5) is not None
    limits[field] *= 1 - 1e-6
    motion = CubicGantry2D([[0, 1], [0, 1]], **limits)
    assert motion._candidate(start, np.zeros(2), end, .5) is None

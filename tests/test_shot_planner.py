# Vibe coded with Chat
import math
import pytest

from trajectory_planning.shot_planner import (
    PlannerConfig,
    plan_shot,
)


@pytest.fixture
def config():
    return PlannerConfig(
        puck_radius=0.031,
        paddle_radius=0.035,
        staging_distance=0.12,
        follow_through=0.04,
        xmin=0.0,
        xmax=0.6564,
        ymin=0.0,
        ymax=1.358,
    )


def test_shot_points_toward_goal(config):
    plan = plan_shot(
        puck_xy=(0.3282, 0.60),
        goal_xy=(0.3282, 1.30),
        config=config,
    )

    assert plan.direction[0] == pytest.approx(0.0)
    assert plan.direction[1] == pytest.approx(1.0)
    assert plan.approach_angle_rad == pytest.approx(math.pi / 2)


def test_staging_is_behind_puck(config):
    plan = plan_shot(
        puck_xy=(0.3282, 0.60),
        goal_xy=(0.3282, 1.30),
        config=config,
    )

    assert plan.staging_point[1] < plan.contact_point[1]
    assert plan.contact_point[1] < plan.puck[1]
    assert plan.strike_target[1] > plan.puck[1]


def test_zero_length_shot_is_rejected(config):
    with pytest.raises(ValueError):
        plan_shot(
            puck_xy=(0.3, 0.6),
            goal_xy=(0.3, 0.6),
            config=config,
        )


def test_out_of_bounds_shot_is_rejected(config):
    with pytest.raises(ValueError):
        plan_shot(
            puck_xy=(0.02, 0.60),
            goal_xy=(0.02, 1.30),
            config=config,
        )

def test_meter_to_mm_conversion():
    assert 0.3282 * 1000.0 == 328.2
    assert 0.6000 * 1000.0 == 600.0
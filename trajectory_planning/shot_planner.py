# Vibe coded with Chat
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

from trajectory_planning.geometry import (
    point,
    normalize,
    angle_from_vector,
)

Vector2 = NDArray[np.float64]


@dataclass(frozen=True)
class PlannerConfig:
    # Replace these illustrative dimensions with measurements.
    puck_radius: float = 0.031
    paddle_radius: float = 0.035

    # Distance to move backward from the contact location.
    staging_distance: float = 0.12

    # Distance beyond the puck center for the endpoint.
    # This is a geometric starting value, not a speed setting.
    follow_through: float = 0.04

    # Rectangular table bounds in meters.
    xmin: float = 0.0
    xmax: float = 0.6564
    ymin: float = 0.0
    ymax: float = 1.358


@dataclass(frozen=True)
class ShotPlan:
    puck: Vector2
    goal: Vector2
    direction: Vector2
    approach_angle_rad: float
    staging_point: Vector2
    contact_point: Vector2
    strike_target: Vector2


def inside_bounds(
    p: Vector2,
    config: PlannerConfig,
    margin: float = 0.0,
) -> bool:
    return (
        config.xmin + margin <= p[0] <= config.xmax - margin
        and config.ymin + margin <= p[1] <= config.ymax - margin
    )


def plan_shot(
    puck_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    config: PlannerConfig = PlannerConfig(),
) -> ShotPlan:
    puck = point(*puck_xy)
    goal = point(*goal_xy)

    # Direction in which the puck should travel.
    direction = normalize(goal - puck)
    angle = angle_from_vector(direction)

    # Paddle center when it first contacts the rear of the puck.
    contact_distance = config.puck_radius + config.paddle_radius
    contact_point = puck - direction * contact_distance

    # Starting position for a straight approach.
    staging_point = (
        contact_point - direction * config.staging_distance
    )

    # Endpoint beyond the puck center. The paddle will encounter
    # the puck before reaching this endpoint.
    strike_target = (
        puck + direction * config.follow_through
    )

    # Keep the entire paddle inside the provisional table bounds.
    for name, p in (
        ("staging point", staging_point),
        ("contact point", contact_point),
        ("strike target", strike_target),
    ):
        if not inside_bounds(p, config, margin=config.paddle_radius):
            raise ValueError(
                f"{name} outside safe rectangular bounds: {p}"
            )

    return ShotPlan(
        puck=puck,
        goal=goal,
        direction=direction,
        approach_angle_rad=angle,
        staging_point=staging_point,
        contact_point=contact_point,
        strike_target=strike_target,
    )

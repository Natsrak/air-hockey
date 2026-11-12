# Vibe coed with Chat
from trajectory_planning.shot_planner import (
    PlannerConfig,
    plan_shot,
)
from trajectory_planning.serial_controller import SerialGantry


def run_demo(
    puck_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    gantry: SerialGantry,
) -> None:
    config = PlannerConfig()

    plan = plan_shot(
        puck_xy=puck_xy,
        goal_xy=goal_xy,
        config=config,
    )

    print("Puck:", plan.puck)
    print("Goal:", plan.goal)
    print("Direction:", plan.direction)
    print("Staging:", plan.staging_point)
    print("Contact:", plan.contact_point)
    print("Strike target:", plan.strike_target)
    print("Shot angle (rad):", plan.approach_angle_rad)

    try:
        # First command: position the paddle behind the puck.
        gantry.move_and_wait(
            x=float(plan.staging_point[0]),
            y=float(plan.staging_point[1]),
            angle_rad=plan.approach_angle_rad,
        )

        # Second command: approach and strike the puck.
        gantry.move_and_wait(
            x=float(plan.strike_target[0]),
            y=float(plan.strike_target[1]),
            angle_rad=plan.approach_angle_rad,
        )

        print("Both motion commands completed.")

    except BaseException as error:
        gantry.stop(force=isinstance(error, KeyboardInterrupt))
        raise


if __name__ == "__main__":
    gantry = SerialGantry(port="/dev/ttyACM0")

    try:
        # Example coordinates only; use the actual puck and goal.
        run_demo(
            puck_xy=(0.3282, 0.60),
            goal_xy=(0.3282, 1.30),
            gantry=gantry,
        )
    finally:
        gantry.close()

"""
PointWorld - Isaac Sim Motion Demonstration V2.

Native closed-loop Cartesian control.
"""

from scene import (
    IsaacPointWorldScene,
    simulation_app,
    app_utils
)

from isaacsim.core.simulation_manager import (
    SimulationManager
)

app_utils.enable_extension(
    "isaacsim.robot_motion.cumotion"
)

from robot_controller import IsaacRobotController


def main():

    scene = IsaacPointWorldScene()

    try:

        scene.setup()

        controller = IsaacRobotController(

            scenario=scene.scenario,

            step_size=0.025
        )

        controller.setup()

        actions = [

            "forward",
            "forward",

            "left",
            "left",

            "up",
            "up",

            "right",
            "right",

            "backward",
            "backward",

            "down",
            "down",

            "hold"
        ]

        action_index = 0

        action_steps = 0

        max_action_steps = 240

        position_tolerance = 0.005

        controller.execute_action(
            actions[action_index]
        )

        print("\nStarting native motion demonstration")

        completed = False

        while simulation_app.is_running():

            # Advance simulation first.

            scene.step()

            if not app_utils.is_playing():

                continue

            if not SimulationManager.is_simulating():

                continue

            # Update the controller using measured feedback.

            controller.update()

            if completed:

                continue

            action_steps += 1

            error = controller.get_target_error()

            if action_steps % 30 == 0:

                print(
                    "Actual position:",
                    controller.get_position()
                )

                print(
                    "Target position:",
                    controller.target_position
                )

                print(
                    "Position error (mm):",
                    round(error * 1000, 2)
                )

            reached = (

                error <= position_tolerance

                and action_steps >= 30
            )

            timed_out = (

                action_steps >= max_action_steps
            )

            if reached:

                print("\nTARGET REACHED")

                print(
                    "Final error (mm):",
                    round(error * 1000, 2)
                )

                action_index += 1

                action_steps = 0

                if action_index < len(actions):

                    controller.execute_action(
                        actions[action_index]
                    )

                else:

                    completed = True

                    print("\n" + "=" * 60)

                    print("MOTION DEMO COMPLETED")

                    print("=" * 60)

            elif timed_out:

                print("\nMOTION TIMEOUT")

                print(
                    "Actual position:",
                    controller.get_position()
                )

                print(
                    "Target position:",
                    controller.target_position
                )

                print(
                    "Final error (mm):",
                    error * 1000
                )

                break

    finally:

        scene.close()


if __name__ == "__main__":

    main()
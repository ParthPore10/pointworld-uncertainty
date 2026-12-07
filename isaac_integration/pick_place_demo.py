"""
PointWorld - Isaac Sim Pick and Place.

Native Franka manipulation demonstration.
For simulation use only.
"""

from scene import (
    IsaacPointWorldScene,
    simulation_app,
    app_utils
)

import numpy as np
import warp as wp

import isaacsim.robot_motion.experimental.motion_generation as mg

from isaacsim.core.simulation_manager import (
    SimulationManager
)

app_utils.enable_extension(
    "isaacsim.robot_motion.cumotion"
)

from isaacsim.robot_motion.cumotion import (
    RmpFlowController,
    load_cumotion_supported_robot
)

from isaacsim.robot_motion.examples.manipulation import (
    GripperCommand,
    JointGripperController,
    PickPlaceController,
    PickPlacePhase
)


PHYSICS_DT = 1.0 / 60.0

OBJECT_PATH = "/World/TargetObject"


# ============================================================
# GRIPPER CONTROLLERS
# ============================================================

def create_gripper_controllers(scenario):

    gripper = scenario.robot_config.gripper

    arguments = {

        "robot_joint_space": scenario.joint_space,

        "joint_names": gripper.joint_names,

        "open_positions": gripper.open_positions,

        "closed_positions": gripper.closed_positions,

        "position_tolerance": gripper.position_tolerance,

        "velocity_tolerance": gripper.velocity_tolerance,

        "minimum_close_fraction": (
            gripper.minimum_close_fraction
        )
    }

    open_controller = JointGripperController(

        **arguments,

        command=GripperCommand.OPEN
    )

    close_controller = JointGripperController(

        **arguments,

        command=GripperCommand.CLOSE
    )

    return open_controller, close_controller


# ============================================================
# PICK-PLACE CONTROLLER
# ============================================================

def create_controller(scenario):

    config = load_cumotion_supported_robot(
        scenario.robot_config.name
    )

    tool = scenario.robot_config.tool

    arm_controller = RmpFlowController(

        cumotion_robot=config,

        cumotion_world_interface=(
            scenario.world_interface
        ),

        robot_joint_space=scenario.joint_space,

        robot_site_space=scenario.site_space,

        tool_frame=tool.controller_frame
    )

    open_gripper, close_gripper = (
        create_gripper_controllers(scenario)
    )

    return PickPlaceController(

        arm_controller=arm_controller,

        gripper_open_controller=open_gripper,

        gripper_close_controller=close_gripper,

        robot_site_space=scenario.site_space,

        tool_frame=tool.controller_frame,

        controller_to_grasp_position=(
            tool.controller_to_grasp_position
        ),

        controller_to_grasp_orientation=(
            tool.controller_to_grasp_orientation
        ),

        grasp_orientation=(
            scenario.robot_config.grasp_orientation
        ),

        approach_height=0.20
    )


# ============================================================
# MANIPULATION GOAL
# ============================================================

def create_goal(pick_position, place_position):

    names = [

        PickPlaceController.PICK_SITE,

        PickPlaceController.PLACE_SITE
    ]

    positions = wp.array(

        [
            pick_position.tolist(),
            place_position.tolist()
        ],

        dtype=wp.float32,

        device="cpu"
    )

    return mg.RobotState(

        sites=mg.SpatialState.from_name(

            spatial_space=names,

            positions=(names, positions)
        )
    )


# ============================================================
# MAIN SIMULATION
# ============================================================

def main():

    scene = IsaacPointWorldScene()

    obstacle_disabled = False

    try:

        scene.setup()

        scenario = scene.scenario

        print("\nInitializing manipulation controller")

        scenario.initialize_world_binding()

        scenario.sync_world()

        controller = create_controller(scenario)

        # Obtain the actual cube position.

        object_state = scene.get_object_state()

        pick_position = (
            object_state["position"]
            .reshape(3)
            .astype(np.float32)
            .copy()
        )

        # Transport the cube 20 cm along the Y-axis.

        place_position = pick_position.copy()

        place_position[1] += 0.20

        goal = create_goal(

            pick_position,

            place_position
        )

        print("\nMANIPULATION GOAL")

        print("Pick position:", pick_position)

        print("Place position:", place_position)

        controller_time = 0.0

        estimated = scenario.read_robot_state()

        if not controller.reset(

            estimated,

            goal,

            t=controller_time
        ):

            raise RuntimeError(

                controller.failure_reason

                or "Controller initialization failed"
            )

        print("\nStarting pick-and-place")

        print("Initial phase:", controller.phase)

        steps = 0

        maximum_height = float(pick_position[2])

        max_steps = int(
            (sum(controller.phase_timeouts.values()) + 5)
            / PHYSICS_DT
        )

        while (

            simulation_app.is_running()

            and not controller.is_done

            and not controller.failed
        ):

            scene.step()

            if not app_utils.is_playing():

                continue

            if not SimulationManager.is_simulating():

                continue

            controller_time += PHYSICS_DT

            scenario.sync_world()

            previous_phase = controller.phase

            estimated = scenario.read_robot_state()

            desired = controller.forward(

                estimated,

                goal,

                controller_time
            )

            if desired is None:

                raise RuntimeError(

                    controller.failure_reason

                    or "Controller returned no command"
                )

            scenario.apply_robot_state(desired)

            # Detect manipulation phase transitions.

            if previous_phase is not controller.phase:

                print(
                    "\nPHASE:",
                    previous_phase,
                    "->",
                    controller.phase
                )

                # Permit intentional contact with the cube.
                # Only the planning obstacle is disabled.
                # Physical collision remains enabled.

                if controller.phase is (
                    PickPlacePhase.DESCEND_PICK
                ):

                    scenario.set_planning_obstacles_enabled(

                        (OBJECT_PATH,),

                        False
                    )

                    obstacle_disabled = True

                elif controller.phase is (
                    PickPlacePhase.RETREAT
                ):

                    scenario.set_planning_obstacles_enabled(

                        (OBJECT_PATH,),

                        True
                    )

                    obstacle_disabled = False

            # Monitor cube movement.

            object_position = (

                scene.get_object_state()["position"]

                .reshape(3)
            )

            maximum_height = max(

                maximum_height,

                float(object_position[2])
            )

            steps += 1

            if steps % 60 == 0:

                print(
                    "\nCurrent phase:",
                    controller.phase
                )

                print(
                    "Cube position:",
                    object_position
                )

                print(
                    "Cube lift (mm):",

                    round(
                        (
                            maximum_height
                            - pick_position[2]
                        ) * 1000,
                        2
                    )
                )

            if steps >= max_steps:

                raise TimeoutError(
                    "Manipulation exceeded step limit"
                )

        if controller.failed:

            raise RuntimeError(

                controller.failure_reason

                or "Pick-and-place failed"
            )

        if not controller.is_done:

            raise RuntimeError(
                "Simulation stopped before completion"
            )

        # Allow the object to settle after release.

        stable_steps = 0

        settle_steps = 0

        final_position = None

        while (

            simulation_app.is_running()

            and stable_steps < 30

            and settle_steps < 300
        ):

            scene.step()

            if not app_utils.is_playing():

                continue

            if not SimulationManager.is_simulating():

                continue

            final_position = (

                scene.get_object_state()["position"]

                .reshape(3)
            )

            linear_velocity, angular_velocity = (
                scene.target_object.get_velocities()
            )

            position_error = np.linalg.norm(

                final_position[:2]

                - place_position[:2]
            )

            settled = (

                position_error <= 0.05

                and abs(
                    final_position[2] - place_position[2]
                ) <= 0.03

                and np.linalg.norm(
                    linear_velocity.numpy()
                ) <= 0.05

                and np.linalg.norm(
                    angular_velocity.numpy()
                ) <= 0.5
            )

            stable_steps = (

                stable_steps + 1

                if settled

                else 0
            )

            settle_steps += 1

        if final_position is None:

            raise RuntimeError(
                "No final object observation"
            )

        final_error = np.linalg.norm(

            final_position - place_position
        )

        lift_height = (

            maximum_height - pick_position[2]
        )

        print("\n" + "=" * 60)

        print("MANIPULATION RESULTS")

        print("Initial position:", pick_position)

        print("Target position:", place_position)

        print("Final position:", final_position)

        print(
            "Maximum lift (mm):",
            round(lift_height * 1000, 2)
        )

        print(
            "Final placement error (mm):",
            round(final_error * 1000, 2)
        )

        success = (

            lift_height >= 0.05

            and stable_steps >= 30
        )

        print("SUCCESS:", success)

        print("=" * 60)

        # Keep the simulation open for visualization.

        while simulation_app.is_running():

            scene.step()

    finally:

        try:

            if obstacle_disabled:

                scene.scenario.set_planning_obstacles_enabled(

                    (OBJECT_PATH,),

                    True
                )

        finally:

            scene.close()


if __name__ == "__main__":

    main()
"""Capture an Isaac observation with a physically grasped cube."""

from scene import (
    IsaacPointWorldScene,
    simulation_app,
    app_utils
)

import json
import numpy as np

from pathlib import Path

from isaacsim.core.simulation_manager import (
    SimulationManager
)

from isaacsim.robot_motion.examples.manipulation import (
    PickPlacePhase
)

from pick_place_demo import (
    create_controller,
    create_goal,
    PHYSICS_DT,
    OBJECT_PATH
)

from observation_adapter import (
    IsaacObservationAdapter
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs/isaac"

OUTPUT_PATH = (
    OUTPUT_DIR / "observation_grasped.npz"
)

METADATA_PATH = (
    OUTPUT_DIR / "observation_grasped.json"
)

MIN_LIFT_HEIGHT = 0.05

MAX_HORIZONTAL_DRIFT = 0.15


def get_object_position(scene):

    return np.asarray(
        scene.get_object_state()["position"],
        dtype=np.float32
    ).reshape(3).copy()


def main():

    scene = IsaacPointWorldScene()

    obstacle_disabled = False

    captured = False

    try:

        # ==========================================
        # INITIALIZE SCENE
        # ==========================================

        scene.setup()

        scenario = scene.scenario

        scenario.initialize_world_binding()

        scenario.sync_world()

        adapter = IsaacObservationAdapter(scene)

        adapter.setup()

        controller = create_controller(scenario)

        initial_position = get_object_position(
            scene
        )

        place_position = initial_position.copy()

        place_position[1] += 0.20

        goal = create_goal(
            initial_position,
            place_position
        )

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

        print("\nGRASP ACQUISITION")
        print("=" * 60)

        print(
            "Initial cube position:",
            initial_position
        )

        print(
            "Required lift (mm):",
            MIN_LIFT_HEIGHT * 1000
        )

        steps = 0

        max_steps = int(
            (
                sum(
                    controller.phase_timeouts.values()
                ) + 5
            ) / PHYSICS_DT
        )

        # ==========================================
        # APPROACH, GRASP AND LIFT
        # ==========================================

        while (

            simulation_app.is_running()

            and not controller.failed

            and not controller.is_done
        ):

            scene.step()

            if not app_utils.is_playing():

                continue

            if not SimulationManager.is_simulating():

                continue

            steps += 1

            controller_time += PHYSICS_DT

            scenario.sync_world()

            object_position = get_object_position(
                scene
            )

            lift_height = float(
                object_position[2]
                - initial_position[2]
            )

            horizontal_drift = float(
                np.linalg.norm(
                    object_position[:2]
                    - initial_position[:2]
                )
            )

            # ======================================
            # INTERCEPT BEFORE SCRIPTED TRANSPORT
            # ======================================

            if lift_height >= MIN_LIFT_HEIGHT:

                if horizontal_drift > MAX_HORIZONTAL_DRIFT:

                    raise RuntimeError(
                        "Cube moved horizontally before "
                        "grasped observation capture."
                    )

                print("\nCUBE SUCCESSFULLY LIFTED")

                print(
                    "Current phase:",
                    controller.phase
                )

                print(
                    "Cube position:",
                    object_position
                )

                print(
                    "Lift height (mm):",
                    lift_height * 1000
                )

                print(
                    "Horizontal drift (mm):",
                    horizontal_drift * 1000
                )

                # Stop calling the scripted controller.
                # Allow the camera to refresh while the
                # previous actuator command remains active.

                for _ in range(12):

                    scene.step()

                final_position = get_object_position(
                    scene
                )

                final_lift = float(
                    final_position[2]
                    - initial_position[2]
                )

                final_drift = float(
                    np.linalg.norm(
                        final_position[:2]
                        - initial_position[:2]
                    )
                )

                if final_lift < MIN_LIFT_HEIGHT:

                    raise RuntimeError(
                        "Cube was not retained after lifting."
                    )

                if final_drift > MAX_HORIZONTAL_DRIFT:

                    raise RuntimeError(
                        "Excessive horizontal drift."
                    )

                # ==================================
                # CAPTURE POINTWORLD OBSERVATION
                # ==================================

                sample = adapter.observe(
                    OUTPUT_PATH
                )

                points = sample[
                    "camera_0_scene_flows"
                ][0]

                colors = sample[
                    "camera_0_scene_colors"
                ][0]

                # ==================================
                # OBJECT VISIBILITY DIAGNOSTIC
                # ==================================

                # Simulator object position is used
                # ONLY for evaluation and visibility
                # diagnostics, not as a model input.

                distances = np.linalg.norm(
                    points - final_position,
                    axis=1
                )

                near_cube = distances <= 0.055

                rgb = colors.astype(np.float32)

                blue = (

                    (rgb[:, 2] > rgb[:, 0] + 30)

                    &

                    (rgb[:, 2] > rgb[:, 1] + 30)
                )

                cube_mask = near_cube & blue

                cube_points = points[cube_mask]

                print("\nOBJECT VISIBILITY")
                print("=" * 60)

                print(
                    "Points near cube:",
                    near_cube.sum()
                )

                print(
                    "Blue cube candidate points:",
                    len(cube_points)
                )

                if len(cube_points) > 0:

                    print(
                        "Visible cube centroid:",
                        cube_points.mean(axis=0)
                    )

                else:

                    print(
                        "WARNING: No visible blue "
                        "cube points detected."
                    )

                # ==================================
                # SAVE EVALUATION METADATA
                # ==================================

                metadata = {

                    "initial_object_position":
                        initial_position.tolist(),

                    "grasped_object_position":
                        final_position.tolist(),

                    "target_position":
                        place_position.tolist(),

                    "lift_height_m":
                        final_lift,

                    "horizontal_drift_m":
                        final_drift,

                    "gripper_pose":
                        sample[
                            "right_gripper_pose"
                        ][0].tolist(),

                    "gripper_opening":
                        float(
                            sample[
                                "right_gripper_open"
                            ][0].item()
                        ),

                    "visible_cube_candidate_points":
                        int(len(cube_points)),

                    "controller_phase":
                        str(controller.phase),

                    "scripted_transport_executed":
                        False
                }

                with open(
                    METADATA_PATH,
                    "w"
                ) as file:

                    json.dump(
                        metadata,
                        file,
                        indent=4
                    )

                captured = True

                break

            # ======================================
            # NATIVE MANIPULATION CONTROLLER
            # ======================================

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
                    or "No controller command"
                )

            # Refuse to continue if the controller
            # enters transport before capture.

            phase_name = getattr(
                controller.phase,
                "name",
                str(controller.phase)
            ).upper()

            if any(
                word in phase_name
                for word in (
                    "TRANSPORT",
                    "PLACE",
                    "RELEASE",
                    "RETREAT"
                )
            ):

                raise RuntimeError(
                    "Scripted transport reached before "
                    "grasped observation capture."
                )

            scenario.apply_robot_state(
                desired
            )

            if previous_phase is not controller.phase:

                print(
                    "\nPHASE:",
                    previous_phase,
                    "->",
                    controller.phase
                )

                if controller.phase is (
                    PickPlacePhase.DESCEND_PICK
                ):

                    scenario.set_planning_obstacles_enabled(
                        (OBJECT_PATH,),
                        False
                    )

                    obstacle_disabled = True

            if steps % 60 == 0:

                print(
                    "Phase:", controller.phase,
                    "| Lift (mm):",
                    round(lift_height * 1000, 2)
                )

            if steps >= max_steps:

                raise TimeoutError(
                    "Grasp acquisition exceeded step limit."
                )

        if not captured:

            raise RuntimeError(
                controller.failure_reason
                or "Grasped observation was not captured"
            )

        print("\n" + "=" * 60)

        print("GRASPED OBSERVATION CAPTURED")

        print("Observation:", OUTPUT_PATH)

        print("Metadata:", METADATA_PATH)

        print("Scripted transport: NOT EXECUTED")

        print("GRASPED OBSERVATION TEST: PASSED")

        print("=" * 60)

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

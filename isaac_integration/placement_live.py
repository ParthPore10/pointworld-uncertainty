"""Terminal placement for PointWorld-controlled Isaac manipulation."""

from transport_live import (
    TransportIsaac,
    IsaacRobotController,
    mg
)

import json
import sys
import traceback

import numpy as np
import warp as wp

PHYSICS_DT = 1.0 / 60.0

CUBE_SIZE = 0.0515

TABLE_HEIGHT = 0.0

PLACEMENT_CLEARANCE = 0.004

MAX_LOWERING_DISTANCE = 0.15

POSITION_TOLERANCE = 0.003

MAX_MOTION_FRAMES = 180

RELEASE_FRAMES = 60

RETREAT_HEIGHT = 0.10

SETTLE_FRAMES = 60


class PlacementIsaac(TransportIsaac):

    def __init__(self):

        super().__init__()

        self.placement_complete = False

    # ========================================================
    # GRIPPER COMMAND
    # ========================================================

    def open_gripper(self):

        config = self.scenario.robot_config.gripper

        joint_names = list(
            config.joint_names
        )

        positions = np.asarray(
            config.open_positions,
            dtype=np.float32
        ).reshape(1, -1)

        velocities = np.zeros_like(
            positions
        )

        desired = mg.RobotState(
            joints=mg.JointState.from_name(
                robot_joint_space=self.scenario.joint_space,

                positions=(
                    joint_names,

                    wp.array(
                        positions,
                        dtype=wp.float32,
                        device="cpu"
                    )
                ),

                velocities=(
                    joint_names,

                    wp.array(
                        velocities,
                        dtype=wp.float32,
                        device="cpu"
                    )
                )
            )
        )

        self.scenario.apply_robot_state(
            desired
        )

    # ========================================================
    # CARTESIAN PLACEMENT MOTION
    # ========================================================

    def move_vertical(
        self,
        displacement,
        maintain_grasp=True
    ):

        controller = self.transport_controller

        current = controller.get_position()

        target = current.copy()

        target[2] += float(displacement)

        controller.target_position = (
            target.astype(np.float32)
        )

        executed_frames = 0

        for frame in range(MAX_MOTION_FRAMES):

            if maintain_grasp:

                controller.update()

            else:

                # Use only the original Cartesian controller.
                # Do not invoke maintain_grasp() after release.

                IsaacRobotController.update(
                    controller
                )

                self.open_gripper()

            self.step_physics()

            executed_frames += 1

            error = controller.get_target_error()

            if (
                frame >= 15
                and error <= POSITION_TOLERANCE
            ):

                break

        return {

            "executed_frames":
                executed_frames,

            "target_error_m":
                float(
                    controller.get_target_error()
                ),

            "target_position":
                target.tolist(),

            "actual_position":
                controller.get_position().tolist()
        }

    # ========================================================
    # LOWER, RELEASE AND RETRACT
    # ========================================================

    def place(self, estimated_object_center):

        if not self.grasp_complete:

            raise RuntimeError(
                "Grasp acquisition incomplete."
            )

        if self.transport_controller is None:

            raise RuntimeError(
                "Transport controller unavailable."
            )

        if self.placement_complete:

            raise RuntimeError(
                "Placement already completed."
            )

        estimated_center = np.asarray(
            estimated_object_center,
            dtype=np.float64
        ).reshape(3)

        if not np.isfinite(estimated_center).all():

            raise ValueError(
                "Invalid estimated object center."
            )

        before = self.get_robot_state()

        opening = float(
            before["gripper_opening"]
        )

        if not 0.10 < opening < 0.95:

            raise RuntimeError(
                "Grasp assumption no longer valid."
            )

        # ====================================================
        # CALCULATE LOWERING FROM THE BELIEF
        # ====================================================

        desired_center_height = (

            TABLE_HEIGHT

            + CUBE_SIZE / 2.0

            + PLACEMENT_CLEARANCE
        )

        lowering_distance = float(

            estimated_center[2]

            - desired_center_height
        )

        lowering_distance = max(
            0.0,
            lowering_distance
        )

        if lowering_distance > MAX_LOWERING_DISTANCE:

            raise RuntimeError(
                "Requested lowering exceeds limit."
            )

        print("\nPLACEMENT INITIALIZED")

        print(
            "Estimated object center:",
            estimated_center
        )

        print(
            "Lowering distance (mm):",
            lowering_distance * 1000
        )

        # ====================================================
        # LOWER THE GRASPED OBJECT
        # ====================================================

        lowering_result = self.move_vertical(

            displacement=-lowering_distance,

            maintain_grasp=True
        )

        if lowering_result["target_error_m"] > 0.010:

            raise RuntimeError(
                "Lowering target not reached."
            )

        lowered_state = self.get_robot_state()

        lowered_opening = float(
            lowered_state["gripper_opening"]
        )

        if not 0.10 < lowered_opening < 0.95:

            raise RuntimeError(
                "Grasp assumption lost during lowering."
            )

        # ====================================================
        # RELEASE THE OBJECT
        # ====================================================

        for _ in range(RELEASE_FRAMES):

            IsaacRobotController.update(
                self.transport_controller
            )

            self.open_gripper()

            self.step_physics()

        released_state = self.get_robot_state()

        released_opening = float(
            released_state["gripper_opening"]
        )

        release_confirmed = (
            released_opening >= 0.90
        )

        if not release_confirmed:

            raise RuntimeError(
                "Gripper failed to open."
            )

        # ====================================================
        # RETRACT THE ROBOT
        # ====================================================

        retreat_result = self.move_vertical(

            displacement=RETREAT_HEIGHT,

            maintain_grasp=False
        )

        # ====================================================
        # ALLOW THE OBJECT TO SETTLE
        # ====================================================

        for _ in range(SETTLE_FRAMES):

            self.open_gripper()

            self.step_physics()

        self.step_index += 1

        self.placement_complete = True

        # Ground truth is returned only for evaluation.

        evaluation = self.get_evaluation_state()

        return {

            "placement_complete":
                True,

            "estimated_object_center":
                estimated_center.tolist(),

            "lowering_distance_m":
                lowering_distance,

            "lowering_result":
                lowering_result,

            "retreat_result":
                retreat_result,

            "release_confirmed":
                bool(release_confirmed),

            "released_gripper_opening":
                released_opening,

            "evaluation":
                evaluation
        }


# ============================================================
# PERSISTENT SIMULATOR PROTOCOL
# ============================================================

def respond(message):

    print(

        "PW_JSON:" + json.dumps(
            message,
            allow_nan=False
        ),

        flush=True
    )


def main():

    simulator = None

    try:

        simulator = PlacementIsaac()

        respond({

            "status": "ready",

            "task":
                "PointWorld autonomous pick and place"
        })

        for line in sys.stdin:

            try:

                request = json.loads(line)

                operation = request["operation"]

                if operation == "observe":

                    result = simulator.observe(
                        request["path"]
                    )

                elif operation == "initialize_grasp":

                    result = simulator.initialize_grasp(
                        request["position"]
                    )

                elif operation == "grasp_step":

                    result = simulator.grasp_step()

                elif operation == "execute":

                    result = simulator.execute(
                        request["action"],
                        request.get("action_scale", 0.5)
                    )

                elif operation == "place":

                    result = simulator.place(
                        request["estimated_object_center"]
                    )

                elif operation == "close":

                    respond({
                        "status": "closed"
                    })

                    break

                else:

                    raise ValueError(
                        f"Unknown operation: {operation}"
                    )

                respond({

                    "status": "ok",

                    **result
                })

            except Exception as exc:

                traceback.print_exc(
                    file=sys.stderr
                )

                respond({

                    "status": "error",

                    "message": repr(exc)
                })

                break

    except Exception as exc:

        traceback.print_exc(
            file=sys.stderr
        )

        respond({

            "status": "error",

            "message": repr(exc)
        })

    finally:

        if simulator is not None:

            simulator.close()


if __name__ == "__main__":

    main()
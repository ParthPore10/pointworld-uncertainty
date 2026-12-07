"""Grasp-preserving Cartesian transport in Isaac Sim."""

import isaac_live as base

import numpy as np
import warp as wp

from isaacsim.robot_motion.experimental import (
    motion_generation as mg
)

from isaacsim.robot_motion.cumotion import (
    RmpFlowController,
    load_cumotion_supported_robot
)

from robot_controller import IsaacRobotController


FRAMES_PER_ACTION = 30

ACTION_DISTANCE = 0.025

PHYSICS_DT = 1.0 / 60.0


class GraspedTransportController(IsaacRobotController):

    def setup(self):

        self.joint_space = self.scenario.joint_space

        self.site_space = self.scenario.site_space

        self.tool_frame = (
            self.scenario.robot_config.tool.controller_frame
        )

        # Reuse the existing collision-world binding.
        # Do not initialize it again after grasping.

        config = load_cumotion_supported_robot(
            self.scenario.robot_config.name
        )

        self.controller = RmpFlowController(
            cumotion_robot=config,
            cumotion_world_interface=(
                self.scenario.world_interface
            ),
            robot_joint_space=self.joint_space,
            robot_site_space=self.site_space,
            tool_frame=self.tool_frame
        )

        self.scenario.sync_world()

        self.initial_position = (
            self.get_position()
            .astype(np.float32)
        )

        self.target_position = (
            self.initial_position.copy()
        )

        self.target_orientation = (
            self.get_orientation()
            .astype(np.float32)
        )

        workspace_radius = np.array(
            [0.30, 0.30, 0.03],
            dtype=np.float32
        )

        self.workspace_min = (
            self.initial_position
            - workspace_radius
        )

        self.workspace_max = (
            self.initial_position
            + workspace_radius
        )

        self.gripper_config = (
            self.scenario.robot_config.gripper
        )

        estimated = (
            self.scenario.read_robot_state()
        )

        initialized = self.controller.reset(
            estimated,
            self.get_setpoint(),
            t=self.sim_time
        )

        if not initialized:

            raise RuntimeError(
                "Transport controller initialization failed."
            )

        print("\nGRASPED TRANSPORT CONTROLLER READY")

        print(
            "Initial tool position:",
            self.initial_position
        )

        print(
            "Fixed tool orientation:",
            self.target_orientation
        )


    # ========================================================
    # MAINTAIN GRIPPER CLOSURE
    # ========================================================

    def maintain_grasp(self):

        joint_names = list(
            self.gripper_config.joint_names
        )

        closed_positions = np.asarray(
            self.gripper_config.closed_positions,
            dtype=np.float32
        ).reshape(1, -1)

        position_targets = wp.array(
            closed_positions,
            dtype=wp.float32,
            device="cpu"
        )

        velocity_targets = wp.array(
            np.zeros_like(closed_positions),
            dtype=wp.float32,
            device="cpu"
        )

        desired_gripper = mg.RobotState(
            joints=mg.JointState.from_name(
                robot_joint_space=self.joint_space,
                positions=(
                    joint_names,
                    position_targets
                ),
                velocities=(
                    joint_names,
                    velocity_targets
                )
            )
        )

        self.scenario.apply_robot_state(
            desired_gripper
        )


    def update(self):

        # Generate native Cartesian arm commands.

        super().update()

        # Reapply closure commands to the finger joints.
        # Physical contact and friction remain simulated.

        self.maintain_grasp()


    def execute_action(self, action):

        if action not in (
            "forward",
            "backward",
            "left",
            "right",
            "hold"
        ):

            raise ValueError(
                f"Unsupported transport action: {action}"
            )

        current = self.get_position()

        direction = np.asarray(
            self.ACTIONS[action],
            dtype=np.float32
        )

        target = (
            current
            + direction * self.step_size
        )

        if (
            np.any(target < self.workspace_min)
            or np.any(target > self.workspace_max)
        ):

            raise RuntimeError(
                "Transport target outside workspace."
            )

        self.target_position = (
            target.astype(np.float32)
        )


# ============================================================
# EXTEND THE WORKING LIVE SIMULATOR
# ============================================================

class TransportIsaac(base.LiveIsaac):

    def __init__(self):

        super().__init__()

        self.transport_controller = None


    def initialize_transport(self):

        if not self.grasp_complete:

            raise RuntimeError(
                "Complete grasp acquisition first."
            )

        self.transport_controller = (
            GraspedTransportController(
                scenario=self.scenario,
                step_size=ACTION_DISTANCE,
                dt=PHYSICS_DT
            )
        )

        self.transport_controller.setup()

        self.transport_controller.maintain_grasp()


    # ========================================================
    # EXECUTE POINTWORLD/POMDP ACTION
    # ========================================================

    def execute(self, action, action_scale=0.5):

        if not self.grasp_complete:

            raise RuntimeError(
                "Grasp acquisition incomplete."
            )

        if not 0 < action_scale <= 0.5:

            raise ValueError(
                "Invalid action scale."
            )

        if self.transport_controller is None:

            self.initialize_transport()

        controller = self.transport_controller

        controller.step_size = (
            ACTION_DISTANCE
            * action_scale / 0.5
        )

        before = self.get_robot_state()

        previous_position = np.asarray(
            before["gripper_position"],
            dtype=np.float64
        )

        controller.execute_action(action)

        requested_position = (
            controller.target_position.copy()
        )

        # Five PointWorld frames at 10 Hz correspond
        # to 30 physics frames at 60 Hz.

        for _ in range(FRAMES_PER_ACTION):

            controller.update()

            self.step_physics()

        self.step_index += 1

        after = self.get_robot_state()

        current_position = np.asarray(
            after["gripper_position"],
            dtype=np.float64
        )

        actual_displacement = (
            current_position - previous_position
        )

        target_error = (
            controller.get_target_error()
        )

        opening = float(
            after["gripper_opening"]
        )

        grasp_assumed = (
            0.10 < opening < 0.95
        )

        print("\nTRANSPORT EXECUTION")

        print("-" * 60)

        print("Action:", action)

        print(
            "Requested displacement (mm):",
            (
                requested_position
                - previous_position
            ) * 1000
        )

        print(
            "Actual displacement (mm):",
            actual_displacement * 1000
        )

        print(
            "Controller error (mm):",
            target_error * 1000
        )

        print("Gripper opening:", opening)

        return {

            "action": action,

            "actual_displacement":
                actual_displacement.tolist(),

            "requested_position":
                requested_position.tolist(),

            "controller_error":
                float(target_error),

            "executed_frames":
                FRAMES_PER_ACTION,

            "action_duration":
                FRAMES_PER_ACTION * PHYSICS_DT,

            "grasp_assumed":
                bool(grasp_assumed),

            **after,

            "evaluation":
                self.get_evaluation_state()
        }


if __name__ == "__main__":

    # Reuse the existing JSON communication protocol.

    base.LiveIsaac = TransportIsaac

    base.main()
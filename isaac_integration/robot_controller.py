"""
PointWorld - Isaac Sim Robot Controller V2.

Native NVIDIA scenario integration.
Closed-loop Cartesian motion control.

For simulation use only.
"""

import numpy as np
import warp as wp

from isaacsim.robot_motion.experimental import (
    motion_generation as mg
)

from isaacsim.robot_motion.cumotion import (
    RmpFlowController,
    load_cumotion_supported_robot
)


class IsaacRobotController:

    ACTIONS = {
        "forward":  [1, 0, 0],
        "backward": [-1, 0, 0],
        "left":     [0, 1, 0],
        "right":    [0, -1, 0],
        "up":       [0, 0, 1],
        "down":     [0, 0, -1],
        "hold":     [0, 0, 0]
    }

    def __init__(
        self,
        scenario,
        step_size=0.025,
        dt=1.0 / 60.0
    ):

        self.scenario = scenario

        self.step_size = step_size

        self.dt = dt

        self.sim_time = 0.0

        self.controller = None

        self.target_position = None

        self.target_orientation = None

        self.initial_position = None

        self.workspace_min = None

        self.workspace_max = None

        self.tool_frame = None

        self.joint_space = None

        self.site_space = None

    # ========================================================
    # CONTROLLER INITIALIZATION
    # ========================================================

    def setup(self):

        print("\nInitializing native Isaac robot controller")

        # Use the scenario's configured joint and site spaces.

        self.joint_space = self.scenario.joint_space

        self.site_space = self.scenario.site_space

        self.tool_frame = (
            self.scenario.robot_config.tool.controller_frame
        )

        # Initialize the scenario's collision-world binding.

        self.scenario.initialize_world_binding()

        config = load_cumotion_supported_robot(
            self.scenario.robot_config.name
        )

        supported_frames = (
            config.robot_description.tool_frame_names()
        )

        if self.tool_frame not in supported_frames:

            raise RuntimeError(
                f"Unsupported tool frame: {self.tool_frame}"
            )

        # Use the world interface owned by the scenario.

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

        # Obtain the actual controller-frame pose.

        positions, orientations = (
            self.scenario.read_tool_pose()
        )

        self.initial_position = (
            np.asarray(positions)
            .reshape(3)
            .astype(np.float32)
            .copy()
        )

        self.target_position = (
            self.initial_position.copy()
        )

        self.target_orientation = (
            np.asarray(orientations)
            .reshape(4)
            .astype(np.float32)
            .copy()
        )

        workspace_radius = np.array(
            [0.15, 0.15, 0.15],
            dtype=np.float32
        )

        self.workspace_min = (
            self.initial_position - workspace_radius
        )

        self.workspace_max = (
            self.initial_position + workspace_radius
        )

        # Initialize using measured robot feedback.

        estimated = self.scenario.read_robot_state()

        initialized = self.controller.reset(

            estimated,

            self.get_setpoint(),

            t=self.sim_time
        )

        if not initialized:

            raise RuntimeError(
                getattr(
                    self.controller,
                    "failure_reason",
                    None
                )
                or "RMPflow initialization failed"
            )

        print("\nCONTROLLER INITIALIZED")

        print("Tool frame:", self.tool_frame)

        print("Joint space:", self.joint_space)

        print("Site space:", self.site_space)

        print("Initial position:", self.initial_position)

        print("Initial orientation:", self.target_orientation)

        print("Workspace minimum:", self.workspace_min)

        print("Workspace maximum:", self.workspace_max)

    # ========================================================
    # CARTESIAN SETPOINT
    # ========================================================

    def get_setpoint(self):

        positions = wp.array(

            self.target_position.reshape(1, 3),

            dtype=wp.float32,

            device="cpu"
        )

        orientations = wp.array(

            self.target_orientation.reshape(1, 4),

            dtype=wp.float32,

            device="cpu"
        )

        return mg.RobotState(

            sites=mg.SpatialState.from_name(

                spatial_space=self.site_space,

                positions=(
                    [self.tool_frame],
                    positions
                ),

                orientations=(
                    [self.tool_frame],
                    orientations
                )
            )
        )

    # ========================================================
    # DISCRETE ACTION EXECUTION
    # ========================================================

    def execute_action(self, action):

        if action not in self.ACTIONS:

            raise ValueError(
                f"Unknown action: {action}"
            )

        current_position = self.get_position()

        direction = np.asarray(

            self.ACTIONS[action],

            dtype=np.float32
        )

        requested_target = (

            current_position

            + direction * self.step_size
        )

        self.target_position = np.clip(

            requested_target,

            self.workspace_min,

            self.workspace_max
        )

        print("\nACTION:", action)

        print(
            "Current position:",
            current_position
        )

        print(
            "Target position:",
            self.target_position
        )

        print(
            "Requested displacement (mm):",
            (self.target_position - current_position)
            * 1000
        )

    # ========================================================
    # CLOSED-LOOP CONTROLLER UPDATE
    # ========================================================

    def update(self):

        self.sim_time += self.dt

        # Synchronize robot-root and collision transforms.

        self.scenario.sync_world()

        # Obtain actual measured robot state.

        estimated = self.scenario.read_robot_state()

        # Compute desired robot state.

        desired = self.controller.forward(

            estimated,

            self.get_setpoint(),

            self.sim_time
        )

        if desired is None:

            raise RuntimeError(

                getattr(
                    self.controller,
                    "failure_reason",
                    None
                )

                or "RMPflow returned no command"
            )

        # Use NVIDIA's native joint-command interface.

        self.scenario.apply_robot_state(
            desired
        )

    # ========================================================
    # ROBOT POSE FEEDBACK
    # ========================================================

    def get_position(self):

        positions, _ = (
            self.scenario.read_tool_pose()
        )

        return (
            np.asarray(positions)
            .reshape(3)
            .copy()
        )

    def get_orientation(self):

        _, orientations = (
            self.scenario.read_tool_pose()
        )

        return (
            np.asarray(orientations)
            .reshape(4)
            .copy()
        )

    def get_target_error(self):

        return float(

            np.linalg.norm(

                self.target_position

                - self.get_position()
            )
        )
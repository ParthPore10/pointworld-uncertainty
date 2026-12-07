"""
PointWorld - Isaac Sim Integration

Phase 2:
Simulation environment, robot proprioception
and RGB-D camera integration.
"""

from isaacsim import SimulationApp

simulation_app = SimulationApp({
    "headless": False,
    "width": 1280,
    "height": 720
})

import numpy as np

import isaacsim.core.experimental.utils.app as app_utils


# ============================================================
# ENABLE REQUIRED EXTENSIONS
# ============================================================

app_utils.enable_extension(
    "isaacsim.robot_motion.examples"
)

app_utils.enable_extension(
    "isaacsim.sensors.experimental.rtx"
)


# ============================================================
# IMPORT REQUIRED MODULES
# ============================================================

from isaacsim.core.experimental.objects import Cube

from isaacsim.core.experimental.prims import (
    GeomPrim,
    RigidPrim
)

from isaacsim.core.simulation_manager import (
    SimulationManager
)

from isaacsim.robot_motion.examples.manipulation import (
    ManipulationScenario
)

from camera import IsaacRGBDCamera


# ============================================================
# ISAAC POINTWORLD ENVIRONMENT
# ============================================================

class IsaacPointWorldScene:

    def __init__(self):

        self.rgbd_camera = None

        self.scenario = None

        self.robot = None

        self.target_object = None

        self.step_count = 0

    # ========================================================
    # SCENE INITIALIZATION
    # ========================================================

    def setup(self):

        print("\nInitializing Isaac PointWorld Scene")

        # Initialize Franka robot.

        self.scenario = ManipulationScenario("franka")

        self.robot = self.scenario.setup_scene()

        # Create manipulation object.

        cube = Cube(
            paths="/World/TargetObject",
            positions=[0.5, 0.0, 0.0258],
            sizes=1.0,
            scales=[0.0515, 0.0515, 0.0515],
            colors="blue"
        )

        # Enable collision geometry.

        GeomPrim(
            paths=cube.paths,
            apply_collision_apis=True
        )

        # Enable rigid body physics.

        self.target_object = RigidPrim(
            paths=cube.paths
        )

        # Initialize simulation physics.

        SimulationManager.setup_simulation(
            dt=1.0 / 60.0,
            device="cpu"
        )

        physics_scene = (
            SimulationManager.get_physics_scenes()[0]
        )

        physics_scene.set_enabled_gpu_dynamics(False)

        # Initialize RGB-D camera.

        self.rgbd_camera = IsaacRGBDCamera()

        self.rgbd_camera.setup()

        # Start simulation.

        app_utils.play()

        app_utils.update_app(steps=60)

        print("\nScene initialized successfully")

    # ========================================================
    # ARRAY CONVERSION
    # ========================================================

    @staticmethod
    def to_numpy(value):

        if value is None:

            return None

        if hasattr(value, "detach"):

            return value.detach().cpu().numpy().copy()

        if hasattr(value, "numpy"):

            return np.asarray(value.numpy()).copy()

        return np.asarray(value).copy()

    # ========================================================
    # ROBOT PROPRIOCEPTION
    # ========================================================

    def get_robot_state(self):

        state = self.scenario.read_robot_state()

        result = {}

        # Extract joint states.

        if state.joints is not None:

            joints = state.joints

            result["joint_names"] = getattr(
                joints,
                "position_names",
                None
            )

            for name in (
                "positions",
                "velocities"
            ):

                value = getattr(
                    joints,
                    name,
                    None
                )

                result[f"joint_{name}"] = (
                    self.to_numpy(value)
                )

        # Extract robot spatial states.

        if state.sites is not None:

            sites = state.sites

            result["site_names"] = getattr(
                sites,
                "names",
                None
            )

            for name in (
                "positions",
                "orientations",
                "linear_velocities",
                "angular_velocities"
            ):

                value = getattr(
                    sites,
                    name,
                    None
                )

                result[f"site_{name}"] = (
                    self.to_numpy(value)
                )

        return result

    # ========================================================
    # OBJECT STATE
    # ========================================================

    def get_object_state(self):

        positions, orientations = (
            self.target_object.get_world_poses()
        )

        return {
            "position": self.to_numpy(positions),
            "orientation": self.to_numpy(orientations)
        }

    # ========================================================
    # CAMERA OBSERVATION
    # ========================================================

    def get_camera_observation(self):

        if self.rgbd_camera is None:

            return None

        return self.rgbd_camera.observe()

    # ========================================================
    # UNIFIED OBSERVATION
    # ========================================================

    def observe(self):

        return {

            "step": self.step_count,

            "robot_state":
                self.get_robot_state(),

            "object_state":
                self.get_object_state(),

            "camera":
                self.get_camera_observation()
        }

    # ========================================================
    # SIMULATION STEP
    # ========================================================

    def step(self):

        simulation_app.update()

        self.step_count += 1

    # ========================================================
    # PRINT ROBOT STATE
    # ========================================================

    def print_robot_state(self, robot_state):

        print("\nROBOT STATE")

        for name, value in robot_state.items():

            print(f"\n{name}:")

            print(value)

    # ========================================================
    # PRINT OBJECT STATE
    # ========================================================

    def print_object_state(self, object_state):

        print("\nOBJECT STATE")

        print(
            "Position:",
            object_state["position"]
        )

        print(
            "Orientation:",
            object_state["orientation"]
        )

    # ========================================================
    # PRINT CAMERA STATE
    # ========================================================

    def print_camera_state(self, camera):

        print("\nRGB-D OBSERVATION")

        if camera is None:

            print("Camera frame not ready")

            return

        rgb = camera["rgb"]

        depth = camera["depth"]

        valid_mask = camera["valid_mask"]

        print("RGB shape:", rgb.shape)

        print("Depth shape:", depth.shape)

        print("RGB dtype:", rgb.dtype)

        print("Depth dtype:", depth.dtype)

        print("Valid depth pixels:", valid_mask.sum())

        print(
            "Valid depth percentage:",
            round(valid_mask.mean() * 100, 2)
        )

        if valid_mask.any():

            valid_depth = depth[valid_mask]

            print(
                "Minimum depth (m):",
                valid_depth.min()
            )

            print(
                "Maximum depth (m):",
                valid_depth.max()
            )

            print(
                "Mean depth (m):",
                valid_depth.mean()
            )

    # ========================================================
    # SIMULATION LOOP
    # ========================================================

    def run(self):

        print("\nStarting simulation")

        while simulation_app.is_running():

            self.step()

            if self.step_count % 120 == 0:

                observation = self.observe()

                print("\n" + "=" * 60)

                print("Step:", observation["step"])

                self.print_robot_state(
                    observation["robot_state"]
                )

                self.print_object_state(
                    observation["object_state"]
                )

                self.print_camera_state(
                    observation["camera"]
                )
                if observation["camera"] is not None:
                    self.rgbd_camera.print_pointcloud(
                        observation["camera"]["pointcloud"]
                    )

    # ========================================================
    # CLEANUP
    # ========================================================

    def close(self):

        if self.scenario is not None:

            self.scenario.cleanup()

        app_utils.stop()

        simulation_app.close()


# ============================================================
# MAIN
# ============================================================

def main():

    scene = IsaacPointWorldScene()

    try:

        scene.setup()

        scene.run()

    finally:

        scene.close()


if __name__ == "__main__":

    main()
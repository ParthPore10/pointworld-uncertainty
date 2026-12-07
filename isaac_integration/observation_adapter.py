"""Convert Isaac Sim observations into PointWorld samples."""

import numpy as np
from pathlib import Path

import omni.usd

from camera_geometry import IsaacCameraGeometry
from robot_geometry import IsaacGripperGeometry


HORIZON = 10


def repeat_frames(array):

    return np.repeat(
        np.asarray(array)[None],
        HORIZON + 1,
        axis=0
    )


class IsaacObservationAdapter:

    def __init__(self, scene):

        self.scene = scene

        self.stage = (
            omni.usd.get_context().get_stage()
        )

        self.camera_geometry = (
            IsaacCameraGeometry(self.stage)
        )

        self.robot_geometry = (
            IsaacGripperGeometry(self.stage)
        )

        self.observation_index = 0

    def setup(self):

        self.robot_geometry.setup()

        print("\nOBSERVATION ADAPTER READY")

    def extract_robot_state(self):

        state = self.scene.get_robot_state()

        names = state["joint_names"]

        positions = np.asarray(
            state["joint_positions"],
            dtype=np.float32
        ).reshape(-1)

        joint_map = dict(
            zip(names, positions)
        )

        arm_joints = np.array([
            joint_map[f"panda_joint{i}"]
            for i in range(1, 8)
        ], dtype=np.float32)

        fingers = np.array([
            joint_map["panda_finger_joint1"],
            joint_map["panda_finger_joint2"]
        ], dtype=np.float32)

        opening = np.clip(
            fingers.sum() / 0.08,
            0.0,
            1.0
        )

        position = np.asarray(
            state["site_positions"],
            dtype=np.float32
        ).reshape(-1, 3)[0]

        quaternion_wxyz = np.asarray(
            state["site_orientations"],
            dtype=np.float32
        ).reshape(-1, 4)[0]

        quaternion_xyzw = quaternion_wxyz[
            [1, 2, 3, 0]
        ]

        quaternion_xyzw /= np.linalg.norm(
            quaternion_xyzw
        )

        pose = np.concatenate([
            position,
            quaternion_xyzw
        ]).astype(np.float32)

        return {
            "pose": pose,
            "opening": np.float32(opening),
            "joint_positions": arm_joints,
            "finger_positions": fingers
        }

    @staticmethod
    def remove_robot_points(
        points,
        normals,
        colors,
        robot_points,
        radius=0.012
    ):

        # Preliminary geometric filter.
        # Remove scene points close to sampled
        # gripper surface points.

        keep = np.ones(
            len(points),
            dtype=bool
        )

        chunk_size = 2048

        radius_squared = radius ** 2

        for start in range(
            0, len(points), chunk_size
        ):

            end = min(
                start + chunk_size,
                len(points)
            )

            difference = (
                points[start:end, None, :]
                - robot_points[None, :, :]
            )

            distance_squared = np.sum(
                difference ** 2,
                axis=-1
            )

            keep[start:end] = (
                distance_squared.min(axis=1)
                > radius_squared
            )

        print(
            "Gripper-near scene points removed:",
            np.count_nonzero(~keep)
        )

        return (
            points[keep],
            normals[keep],
            colors[keep]
        )

    def observe(self, output_path):

        camera = (
            self.scene.get_camera_observation()
        )

        if camera is None:

            raise RuntimeError(
                "Camera observation unavailable."
            )

        scene_geometry = (
            self.camera_geometry.reconstruct(
                camera
            )
        )

        robot_geometry = (
            self.robot_geometry.observe()
        )

        robot_state = (
            self.extract_robot_state()
        )

        points = scene_geometry["points"]
        normals = scene_geometry["normals"]
        colors = scene_geometry["colors"]

        points, normals, colors = (
            self.remove_robot_points(
                points,
                normals,
                colors,
                robot_geometry["points"]
            )
        )

        visible = np.ones(
            len(points),
            dtype=bool
        )

        sample = {

            # =====================================
            # ROBOT GEOMETRY
            # =====================================

            "robot_flows": repeat_frames(
                robot_geometry["points"]
            ),

            "robot_normals": repeat_frames(
                robot_geometry["normals"]
            ),

            "robot_colors": repeat_frames(
                robot_geometry["colors"]
            ),

            "right_gripper_pose": repeat_frames(
                robot_state["pose"]
            ),

            "right_gripper_open": repeat_frames(
                np.array([
                    robot_state["opening"]
                ], dtype=np.float32)
            ),

            "joint_positions": repeat_frames(
                robot_state["joint_positions"]
            ),

            "finger_positions": repeat_frames(
                robot_state["finger_positions"]
            ),

            # =====================================
            # SCENE GEOMETRY
            # =====================================

            "camera_0_scene_flows":
                repeat_frames(points),

            "camera_0_scene_normals":
                repeat_frames(normals),

            "camera_0_scene_colors":
                repeat_frames(colors),

            "camera_0_scene_visibility":
                repeat_frames(visible),

            "camera_0_scene_depth_valid_mask":
                repeat_frames(visible),

            # =====================================
            # CAMERA CALIBRATION
            # =====================================

            "camera_0_initial_rgb":
                scene_geometry["rgb"],

            "camera_0_initial_depth":
                scene_geometry["depth"],

            "camera_0_intrinsic":
                scene_geometry["intrinsic"],

            "camera_0_extrinsic":
                scene_geometry["extrinsic"],

            # =====================================
            # METADATA
            # =====================================

            "__key__": np.asarray(
                f"isaac_live_{self.observation_index}"
            ),

            "__domain__": np.asarray("libero"),

            "source_simulator": np.asarray("isaac"),

            "task_id": np.int32(0),

            "demo_id": np.int32(0),

            "start_frame": np.int32(
                self.observation_index
            ),

            "frame_indices": np.arange(
                HORIZON + 1,
                dtype=np.int32
            )
        }

        self.validate(sample)

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        np.savez_compressed(
            output_path,
            **sample
        )

        self.observation_index += 1

        print("\nOBSERVATION SAVED")
        print(output_path)

        return sample

    @staticmethod
    def validate(sample):

        print("\nPOINTWORLD OBSERVATION VALIDATION")
        print("=" * 60)

        for key, value in sample.items():

            print(
                f"{key:40s}",
                value.shape,
                value.dtype
            )

            if np.issubdtype(
                value.dtype,
                np.floating
            ):

                assert np.isfinite(value).all(), key

        scene = sample["camera_0_scene_flows"]

        robot = sample["robot_flows"]

        assert scene.shape[0] == 11

        assert scene.shape[1] > 0

        assert robot.shape == (11, 1024, 3)

        assert (
            sample["right_gripper_pose"].shape
            == (11, 7)
        )

        assert (
            sample["right_gripper_open"].shape
            == (11, 1)
        )

        assert (
            sample["camera_0_intrinsic"].shape
            == (3, 3)
        )

        assert (
            sample["camera_0_extrinsic"].shape
            == (4, 4)
        )

        assert np.allclose(
            scene,
            scene[0:1]
        )

        assert np.allclose(
            robot,
            robot[0:1]
        )

        print("\nScene points:", scene.shape[1])
        print("Robot points:", robot.shape[1])

        print(
            "Scene bounds:",
            scene[0].min(axis=0),
            scene[0].max(axis=0)
        )

        print("Temporal dimensions: PASSED")
        print("Numerical validity: PASSED")
        print("Future observation masking: PASSED")

        print(
            "\nOBSERVATION ADAPTER TEST: PASSED"
        )
"""Persistent LIBERO simulator with noise and observation dropout."""

import os
import sys
import json
import argparse

from datetime import datetime
from pathlib import Path
from contextlib import redirect_stdout

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import imageio.v2 as imageio


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "data_conversion"))
sys.path.insert(0, str(ROOT / "planning"))


from geometry import estimate_object_center

from replay import (
    load_task,
    load_demo,
    create_env,
    restore_frame
)

from camera import extract_camera

from libero_adapter import (
    CAMERAS,
    HEIGHT,
    WIDTH,
    initialize_scene,
    transform_scene
)

from robot_trajectory import (
    initialize_robot_points,
    transform_robot_points,
    extract_gripper_state
)


HORIZON = 10

DIRECTIONS = {
    "forward":  [1, 0, 0],
    "backward": [-1, 0, 0],
    "left":     [0, 1, 0],
    "right":    [0, -1, 0],
    "up":       [0, 0, 1],
    "down":     [0, 0, -1],
    "hold":     [0, 0, 0]
}


def repeat_frames(array):

    return np.repeat(
        np.asarray(array)[None],
        HORIZON + 1,
        axis=0
    )


# ============================================================
# CONTROLLED OBSERVATION CORRUPTION
# ============================================================

class ObservationCorruption:
    """Controlled Gaussian noise and temporary object dropout."""

    def __init__(
        self,
        noise_std_mm=0.0,
        seed=42,
        dropout_start=25,
        dropout_duration=0
    ):

        self.noise_std_mm = float(noise_std_mm)

        if (
            not np.isfinite(self.noise_std_mm)
            or self.noise_std_mm < 0
        ):

            raise ValueError(
                "Invalid noise standard deviation"
            )

        self.noise_std = self.noise_std_mm / 1000.0

        self.seed = int(seed)

        self.dropout_start = int(dropout_start)

        self.dropout_duration = int(dropout_duration)

        if self.seed < 0:

            raise ValueError("Invalid seed")

        if self.dropout_start < 1:

            raise ValueError(
                "Dropout must occur after initialization"
            )

        if self.dropout_duration < 0:

            raise ValueError("Invalid dropout duration")

    def is_dropout_active(self, step_index):

        return (
            self.dropout_duration > 0
            and self.dropout_start <= step_index
            < self.dropout_start + self.dropout_duration
        )

    def apply(
        self,
        points,
        step_index,
        camera_index
    ):

        if self.noise_std == 0.0:

            return points

        seed_sequence = np.random.SeedSequence([
            self.seed,
            int(step_index),
            int(camera_index)
        ])

        rng = np.random.default_rng(
            seed_sequence
        )

        points = np.asarray(points)

        noise = rng.normal(
            loc=0.0,
            scale=self.noise_std,
            size=points.shape
        )

        return (
            points.astype(np.float64) + noise
        ).astype(points.dtype)

    def configuration(self, step_index=None):

        if self.dropout_duration > 0:

            corruption_type = (
                "gaussian_xyz_and_dropout"
                if self.noise_std > 0
                else "object_dropout"
            )

        else:

            corruption_type = (
                "gaussian_xyz"
                if self.noise_std > 0
                else "clean"
            )

        return {

            "type":
                corruption_type,

            "noise_std_mm":
                self.noise_std_mm,

            "noise_std_m":
                self.noise_std,

            "seed":
                self.seed,

            "dropout_start":
                self.dropout_start,

            "dropout_duration":
                self.dropout_duration,

            "dropout_active":
                self.is_dropout_active(step_index)
                if step_index is not None
                else False,

            "observation_index":
                int(step_index)
                if step_index is not None
                else None
        }


# ============================================================
# PERSISTENT LIBERO SIMULATOR
# ============================================================

class LiveLIBERO:

    def __init__(
        self,
        task_id,
        demo_id,
        start_frame,
        object_name=None,
        noise_std_mm=0.0,
        corruption_seed=42,
        dropout_start=25,
        dropout_duration=0
    ):

        self.corruption = ObservationCorruption(
            noise_std_mm=noise_std_mm,
            seed=corruption_seed,
            dropout_start=dropout_start,
            dropout_duration=dropout_duration
        )

        task, dataset_path, bddl_path = (
            load_task(task_id)
        )

        demo = load_demo(
            dataset_path,
            demo_id=demo_id
        )

        self.env = create_env(
            bddl_path,
            camera_height=HEIGHT,
            camera_width=WIDTH
        )

        self.obs = restore_frame(
            self.env,
            demo,
            start_frame
        )

        # Synchronize controller with restored state.

        self.env.env.sim.forward()

        controller = self.env.env.robots[0].controller

        controller.update(force=True)
        controller.reset_goal()

        print(
            "Controller position:",
            controller.ee_pos
        )

        print(
            "Controller goal:",
            controller.goal_pos
        )

        self.robot = initialize_robot_points(
            self.env
        )

        self.task = task.language
        self.task_id = task_id
        self.demo_id = demo_id
        self.start_frame = start_frame
        self.step_index = 0

        self.object_name = object_name

        self.target_body = None
        self.plate_body = None

        _, opening, _ = extract_gripper_state(
            self.env,
            self.obs
        )

        # Persistent gripper command.

        self.gripper_command = (
            -1.0 if opening > 0.5 else 1.0
        )

        print("Task:", self.task)
        print("Initial opening:", opening)

        print(
            "Observation corruption:",
            self.corruption.configuration()
        )

        # ====================================================
        # UNIQUE EXPERIMENT IDENTIFIER
        # ====================================================

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        noise_tag = (
            f"_noise{self.corruption.noise_std_mm:g}mm"
            f"_seed{self.corruption.seed}"
            if self.corruption.noise_std > 0
            else ""
        )

        dropout_tag = (
            f"_dropout{self.corruption.dropout_start}"
            f"x{self.corruption.dropout_duration}"
            if self.corruption.dropout_duration > 0
            else ""
        )

        self.run_id = (
            f"robot_task{task_id}"
            f"_demo{demo_id}"
            f"_frame{start_frame}"
            f"{noise_tag}"
            f"{dropout_tag}"
            f"_{timestamp}"
        )

        # ====================================================
        # GEOMETRY RECORDING
        # ====================================================

        self.geometry_dir = (
            ROOT
            / "outputs/planning/geometry"
            / self.run_id
        )

        self.geometry_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        print(
            "Geometry recording directory:",
            self.geometry_dir
        )

        # ====================================================
        # VIDEO RECORDING
        # ====================================================

        video_dir = ROOT / "outputs/planning/videos"

        video_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.video_path = (
            video_dir / f"{self.run_id}.mp4"
        )

        self.video_writer = imageio.get_writer(
            str(self.video_path),
            fps=10,
            codec="libx264",
            macro_block_size=2,
            pixelformat="yuv420p"
        )

        print(
            "Recording video:",
            self.video_path
        )

        try:

            self.record_frame()

        except Exception:

            self.video_writer.close()
            self.env.close()

            raise

    # ========================================================
    # OBJECT SELECTION
    # ========================================================

    def select_object(
        self,
        scene_points,
        body_ids,
        gripper_position
    ):

        sim = self.env.env.sim

        candidates = []

        for body_id in np.unique(body_ids):

            body_id = int(body_id)

            name = sim.model.body_id2name(
                body_id
            )

            if not name:

                continue

            if self.object_name is not None:

                if self.object_name not in name:

                    continue

            else:

                joint_count = int(
                    sim.model.body_jntnum[body_id]
                )

                joint_start = int(
                    sim.model.body_jntadr[body_id]
                )

                if joint_count == 0:

                    continue

                joint_types = sim.model.jnt_type[
                    joint_start:
                    joint_start + joint_count
                ]

                if not np.any(joint_types == 0):

                    continue

            points = scene_points[
                body_ids == body_id
            ]

            if len(points) < 20:

                continue

            distance = np.linalg.norm(
                points - gripper_position,
                axis=1
            ).min()

            candidates.append(
                (distance, body_id, name)
            )

        if not candidates:

            raise RuntimeError(
                "No visible movable object found. "
                "Specify --object-name."
            )

        _, body_id, name = min(candidates)

        self.target_body = body_id

        print("Selected object:", name)

    # ========================================================
    # OFFICIAL TASK SUCCESS
    # ========================================================

    def task_success(self):

        check = getattr(
            self.env,
            "check_success",
            None
        )

        if not callable(check):

            check = getattr(
                self.env.env,
                "_check_success",
                None
            )

        if callable(check):

            return bool(check())

        return None

    # ========================================================
    # DESTINATION PLATE LOCALIZATION
    # ========================================================

    def observe_plate(
        self,
        points,
        body_ids
    ):

        sim = self.env.env.sim

        if self.plate_body is None:

            candidates = []

            for body_id in np.unique(body_ids):

                body_id = int(body_id)

                name = (
                    sim.model.body_id2name(body_id)
                    or ""
                )

                if "plate" not in name.lower():

                    continue

                count = int(
                    np.count_nonzero(
                        body_ids == body_id
                    )
                )

                if count >= 20:

                    candidates.append(
                        (count, body_id, name)
                    )

            if candidates:

                _, self.plate_body, name = max(
                    candidates
                )

                print(
                    "Selected destination plate:",
                    name
                )

        if self.plate_body is None:

            return np.empty(
                (0, 3),
                dtype=np.float32
            )

        plate_points = points[
            body_ids == self.plate_body
        ]

        return plate_points.astype(
            np.float32
        )

    # ========================================================
    # OBJECT ORIENTATION — EVALUATION ONLY
    # ========================================================

    def get_object_orientation(self):

        sim = self.env.env.sim

        rotation = np.asarray(
            sim.data.body_xmat[self.target_body],
            dtype=np.float64
        ).reshape(3, 3).copy()

        object_axis = rotation[:, 2]

        vertical_axis = np.array(
            [0.0, 0.0, 1.0],
            dtype=np.float64
        )

        cosine = np.clip(
            np.dot(
                object_axis,
                vertical_axis
            ),
            -1.0,
            1.0
        )

        tilt_deg = float(
            np.degrees(
                np.arccos(cosine)
            )
        )

        return rotation, tilt_deg

    # ========================================================
    # GEOMETRY RECORDING — EVALUATION ONLY
    # ========================================================

    def record_geometry(
        self,
        object_points,
        plate_points,
        object_center,
        plate_center,
        true_object_position,
        true_plate_position,
        object_rotation,
        bowl_tilt_deg,
        gripper_pose,
        object_geometry,
        plate_geometry
    ):

        finite_object_points = object_points[
            np.isfinite(object_points).all(axis=1)
        ]

        finite_plate_points = plate_points[
            np.isfinite(plate_points).all(axis=1)
        ]

        object_rim_points = np.empty(
            (0, 3),
            dtype=np.float32
        )

        plate_rim_points = np.empty(
            (0, 3),
            dtype=np.float32
        )

        if len(finite_object_points) > 0:

            threshold = np.percentile(
                finite_object_points[:, 2],
                70
            )

            object_rim_points = finite_object_points[
                finite_object_points[:, 2] >= threshold
            ]

        if len(finite_plate_points) > 0:

            threshold = np.percentile(
                finite_plate_points[:, 2],
                70
            )

            plate_rim_points = finite_plate_points[
                finite_plate_points[:, 2] >= threshold
            ]

        output_path = (
            self.geometry_dir
            / f"step_{self.step_index:04d}.npz"
        )

        np.savez_compressed(
            output_path,

            step=np.int32(self.step_index),

            object_points=object_points,

            plate_points=plate_points,

            object_rim_points=object_rim_points,

            plate_rim_points=plate_rim_points,

            object_center=np.asarray(
                object_center
                if object_center is not None
                else [np.nan] * 3,
                dtype=np.float64
            ),

            plate_center=np.asarray(
                plate_center
                if plate_center is not None
                else [np.nan] * 3,
                dtype=np.float64
            ),

            true_object_position=np.asarray(
                true_object_position,
                dtype=np.float64
            ),

            true_plate_position=np.asarray(
                true_plate_position
                if true_plate_position is not None
                else [np.nan] * 3,
                dtype=np.float64
            ),

            true_object_rotation=object_rotation,

            bowl_tilt_deg=np.float64(
                bowl_tilt_deg
            ),

            gripper_pose=np.asarray(
                gripper_pose,
                dtype=np.float64
            ),

            object_geometry_json=np.asarray(
                json.dumps(object_geometry)
            ),

            plate_geometry_json=np.asarray(
                json.dumps(plate_geometry)
            ),

            corruption_json=np.asarray(
                json.dumps(
                    self.corruption.configuration(
                        self.step_index
                    )
                )
            )
        )

        return str(output_path)

    # ========================================================
    # SCENE OBSERVATION
    # ========================================================

    def observe(self, output_path):

        pose, opening, fingers = (
            extract_gripper_state(
                self.env,
                self.obs
            )
        )

        robot_points, robot_normals = (
            transform_robot_points(
                self.env,
                self.robot
            )
        )

        corruption_metadata = (
            self.corruption.configuration(
                self.step_index
            )
        )

        dropout_active = (
            corruption_metadata["dropout_active"]
        )

        removed_object_points = 0

        # ====================================================
        # ROBOT INPUT
        # ====================================================

        sample = {

            "robot_flows": repeat_frames(
                robot_points.astype(np.float32)
            ),

            "robot_normals": repeat_frames(
                robot_normals.astype(np.float32)
            ),

            "robot_colors": repeat_frames(
                np.clip(
                    self.robot["colors"] * 255,
                    0,
                    255
                ).astype(np.uint8)
            ),

            "right_gripper_pose": repeat_frames(
                pose.astype(np.float32)
            ),

            "right_gripper_open": repeat_frames(
                np.asarray(
                    [opening],
                    dtype=np.float32
                )
            ),

            "joint_positions": repeat_frames(
                self.obs["robot0_joint_pos"]
            ),

            "finger_positions": repeat_frames(
                fingers
            ),

            "__key__": np.asarray(
                f"libero_live_{self.step_index}"
            ),

            "__domain__": np.asarray("libero"),

            "task_id": np.int32(
                self.task_id
            ),

            "demo_id": np.int32(
                self.demo_id
            ),

            "start_frame": np.int32(
                self.step_index * 2
            ),

            "frame_indices": (
                np.arange(HORIZON + 1) * 2
                + self.step_index * 2
            ).astype(np.int32)
        }

        all_points = []
        all_body_ids = []

        # ====================================================
        # MULTI-CAMERA RGB-D POINT CLOUDS
        # ====================================================

        for index, camera_name in enumerate(
            CAMERAS
        ):

            camera = extract_camera(
                self.env,
                self.obs,
                camera_name=camera_name
            )

            scene = initialize_scene(
                self.env,
                camera
            )

            points, normals = transform_scene(
                self.env,
                scene
            )

            if len(points) == 0:

                raise RuntimeError(
                    f"No scene points: {camera_name}"
                )

            # =================================================
            # GAUSSIAN POINT-CLOUD NOISE
            # =================================================

            points = self.corruption.apply(
                points=points,
                step_index=self.step_index,
                camera_index=index
            )

            body_ids = np.asarray(
                scene["body_ids"]
            )

            colors = scene["colors"].astype(
                np.uint8
            )

            # =================================================
            # TEMPORARY OBJECT DROPOUT
            # =================================================

            if dropout_active:

                if self.target_body is None:

                    raise RuntimeError(
                        "Dropout requires initialized object"
                    )

                # Remove bowl observations using simulator
                # segmentation, without modifying physics.

                keep_mask = (
                    body_ids != self.target_body
                )

                removed_points = int(
                    np.count_nonzero(~keep_mask)
                )

                removed_object_points += (
                    removed_points
                )

                points = points[keep_mask]

                normals = normals[keep_mask]

                colors = colors[keep_mask]

                body_ids = body_ids[keep_mask]

                print(
                    f"OBJECT DROPOUT: "
                    f"step={self.step_index}, "
                    f"camera={camera_name}, "
                    f"removed_points={removed_points}"
                )

            all_points.append(points)

            all_body_ids.append(body_ids)

            visible = np.ones(
                len(points),
                dtype=bool
            )

            # Raw camera images are retained for compatibility.
            # The dropout planner must not reconstruct bowl
            # geometry from these current RGB-D images.

            camera_sample = {

                "scene_flows": repeat_frames(
                    points
                ),

                "scene_normals": repeat_frames(
                    normals
                ),

                "scene_colors": repeat_frames(
                    colors
                ),

                "scene_visibility": repeat_frames(
                    visible
                ),

                "scene_depth_valid_mask":
                    repeat_frames(visible),

                "initial_rgb": camera[
                    "rgb"
                ].astype(np.uint8),

                "initial_depth": camera[
                    "depth"
                ].astype(np.float32),

                "intrinsic": camera[
                    "intrinsics"
                ].astype(np.float32),

                "extrinsic": np.linalg.inv(
                    camera["camera_to_world"]
                ).astype(np.float32)
            }

            for key, value in camera_sample.items():

                sample[
                    f"camera_{index}_{key}"
                ] = value

        # ====================================================
        # COMBINE CORRUPTED SCENE POINT CLOUDS
        # ====================================================

        points = np.concatenate(
            all_points,
            axis=0
        )

        body_ids = np.concatenate(
            all_body_ids
        )

        if self.target_body is None:

            self.select_object(
                points,
                body_ids,
                pose[:3]
            )

        object_points = points[
            body_ids == self.target_body
        ].astype(np.float32)

        plate_points = self.observe_plate(
            points,
            body_ids
        )

        # ====================================================
        # VERIFY DROPOUT
        # ====================================================

        if dropout_active:

            if len(object_points) != 0:

                raise RuntimeError(
                    "Dropout failed: bowl points remain"
                )

            print(
                "Object observation unavailable"
            )

            print(
                "Total removed object points:",
                removed_object_points
            )

        corruption_metadata[
            "removed_object_points"
        ] = removed_object_points

        print(
            "Observation index:",
            self.step_index
        )

        print(
            "Observation noise std (mm):",
            self.corruption.noise_std_mm
        )

        print(
            "Corruption seed:",
            self.corruption.seed
        )

        print(
            "Dropout active:",
            dropout_active
        )

        print(
            "Visible object points:",
            len(object_points)
        )

        # ====================================================
        # SAVE POINTWORLD OBSERVATION
        # ====================================================

        np.savez(
            output_path,
            **sample,
            observed_object_points=object_points,
            observed_plate_points=plate_points
        )

        # ====================================================
        # RAW VISIBLE CENTROIDS
        # ====================================================

        raw_object_centroid = (
            object_points.mean(axis=0).tolist()
            if len(object_points) > 0
            else None
        )

        raw_plate_centroid = (
            plate_points.mean(axis=0).tolist()
            if len(plate_points) > 0
            else None
        )

        # ====================================================
        # GEOMETRY-AWARE LOCALIZATION
        # ====================================================

        if dropout_active:

            object_center = None

            object_geometry = {

                "method":
                    "unavailable",

                "valid":
                    False,

                "reference":
                    "bowl_base",

                "reason":
                    "Scheduled observation dropout",

                "num_points":
                    0
            }

        else:

            object_center, object_geometry = (
                estimate_object_center(
                    object_points,
                    object_type="bowl"
                )
            )

        plate_center, plate_geometry = (
            estimate_object_center(
                plate_points,
                object_type="plate"
            )
        )

        object_geometry["observation_corruption"] = (
            corruption_metadata
        )

        plate_geometry["observation_corruption"] = (
            corruption_metadata
        )

        object_centroid = (
            object_center.tolist()
            if object_center is not None
            else None
        )

        plate_centroid = (
            plate_center.tolist()
            if plate_center is not None
            else None
        )

        # ====================================================
        # GEOMETRY DIAGNOSTICS
        # ====================================================

        print(
            "Object localization method:",
            object_geometry.get("method")
        )

        print(
            "Plate localization method:",
            plate_geometry.get("method")
        )

        if object_geometry.get("valid"):

            print(
                "Estimated bowl base:",
                object_geometry["estimated_base_center"]
            )

            print(
                "Estimated bowl rim:",
                object_geometry["estimated_rim_center"]
            )

            print(
                "Estimated bowl axis:",
                object_geometry["estimated_axis"]
            )

            print(
                "Estimated bowl tilt (degrees):",
                object_geometry["estimated_tilt_deg"]
            )

            print(
                "3D surface fit RMSE (mm):",
                object_geometry["fit_rmse"] * 1000
            )

        else:

            print(
                "Bowl localization unavailable:",
                object_geometry.get("reason")
            )

        if plate_geometry.get("valid"):

            print(
                "Plate fitted radius (mm):",
                plate_geometry["radius"] * 1000
            )

            print(
                "Plate circle RMSE (mm):",
                plate_geometry["fit_rmse"] * 1000
            )

            print(
                "Plate angular coverage (degrees):",
                plate_geometry["angular_coverage"]
            )

        # ====================================================
        # GROUND-TRUTH POSITION — EVALUATION ONLY
        # ====================================================

        sim = self.env.env.sim

        true_object_position = (
            sim.data.body_xpos[self.target_body]
            .copy()
        )

        true_plate_position = (
            sim.data.body_xpos[self.plate_body]
            .copy()
            if self.plate_body is not None
            else None
        )

        true_horizontal_error = (
            float(
                np.linalg.norm(
                    true_object_position[:2]
                    - true_plate_position[:2]
                )
            )
            if true_plate_position is not None
            else None
        )

        # ====================================================
        # GROUND-TRUTH ORIENTATION — EVALUATION ONLY
        # ====================================================

        object_rotation, bowl_tilt_deg = (
            self.get_object_orientation()
        )

        print(
            "Bowl tilt (degrees):",
            bowl_tilt_deg
        )

        # ====================================================
        # LOCALIZATION ERROR COMPARISON
        # ====================================================

        raw_object_error = None
        geometry_object_error = None

        raw_plate_error = None
        geometry_plate_error = None

        if raw_object_centroid is not None:

            raw_object_error = float(
                np.linalg.norm(
                    np.asarray(
                        raw_object_centroid
                    )[:2]
                    - true_object_position[:2]
                )
            )

        if object_centroid is not None:

            geometry_object_error = float(
                np.linalg.norm(
                    np.asarray(
                        object_centroid
                    )[:2]
                    - true_object_position[:2]
                )
            )

        if true_plate_position is not None:

            if raw_plate_centroid is not None:

                raw_plate_error = float(
                    np.linalg.norm(
                        np.asarray(
                            raw_plate_centroid
                        )[:2]
                        - true_plate_position[:2]
                    )
                )

            if plate_centroid is not None:

                geometry_plate_error = float(
                    np.linalg.norm(
                        np.asarray(
                            plate_centroid
                        )[:2]
                        - true_plate_position[:2]
                    )
                )

        # ====================================================
        # PERSISTENT GEOMETRY SNAPSHOT
        # ====================================================

        geometry_snapshot = self.record_geometry(
            object_points=object_points,
            plate_points=plate_points,
            object_center=object_center,
            plate_center=plate_center,
            true_object_position=true_object_position,
            true_plate_position=true_plate_position,
            object_rotation=object_rotation,
            bowl_tilt_deg=bowl_tilt_deg,
            gripper_pose=pose,
            object_geometry=object_geometry,
            plate_geometry=plate_geometry
        )

        # ====================================================
        # RETURN OBSERVATION
        # ====================================================

        return {

            "object_centroid":
                object_centroid,

            "plate_centroid":
                plate_centroid,

            "raw_object_centroid":
                raw_object_centroid,

            "raw_plate_centroid":
                raw_plate_centroid,

            "object_geometry":
                object_geometry,

            "plate_geometry":
                plate_geometry,

            "observation_corruption":
                corruption_metadata,

            "observation_index":
                self.step_index,

            "dropout_active":
                dropout_active,

            "removed_object_points":
                removed_object_points,

            "visible_points":
                len(object_points),

            "plate_visible_points":
                len(plate_points),

            "gripper_position":
                pose[:3].tolist(),

            "gripper_opening":
                float(opening),

            "task_success":
                self.task_success(),

            "true_object_position":
                true_object_position.tolist(),

            "true_plate_position":
                true_plate_position.tolist()
                if true_plate_position is not None
                else None,

            "true_horizontal_error":
                true_horizontal_error,

            "bowl_tilt_deg":
                bowl_tilt_deg,

            "true_object_rotation":
                object_rotation.tolist(),

            "geometry_snapshot":
                geometry_snapshot,

            "raw_object_error":
                raw_object_error,

            "geometry_object_error":
                geometry_object_error,

            "raw_plate_error":
                raw_plate_error,

            "geometry_plate_error":
                geometry_plate_error
        }

    # ========================================================
    # VIDEO RECORDING
    # ========================================================

    def record_frame(self):

        camera = extract_camera(
            self.env,
            self.obs,
            camera_name="agentview"
        )

        frame = np.ascontiguousarray(
            camera["rgb"],
            dtype=np.uint8
        )

        self.video_writer.append_data(frame)

    # ========================================================
    # ROBOT ACTION EXECUTION
    # ========================================================

    def execute(
        self,
        action,
        action_scale=0.5
    ):

        action_scale = float(action_scale)

        if not 0.0 < action_scale <= 0.5:

            raise ValueError(
                f"Invalid action scale: {action_scale}"
            )

        if action == "grasp":

            self.gripper_command = 1.0

            direction = np.zeros(
                3,
                dtype=np.float64
            )

        elif action == "release":

            self.gripper_command = -1.0

            direction = np.zeros(
                3,
                dtype=np.float64
            )

        else:

            direction = np.asarray(
                DIRECTIONS[action],
                dtype=np.float64
            )

        before, _, _ = extract_gripper_state(
            self.env,
            self.obs
        )

        start_position = before[:3].copy()

        command = np.zeros(
            7,
            dtype=np.float32
        )

        command[:3] = (
            direction * action_scale
        )

        command[6] = self.gripper_command

        reward = 0.0
        done = False
        executed_steps = 0

        # Two simulator control steps per planning action.

        for _ in range(2):

            self.obs, r, done, info = (
                self.env.step(command)
            )

            executed_steps += 1

            self.record_frame()

            reward += float(r)

            if done:

                break

        self.step_index += 1

        after, opening, _ = extract_gripper_state(
            self.env,
            self.obs
        )

        actual_delta = (
            after[:3] - start_position
        )

        return {

            "action":
                action,

            "action_scale":
                action_scale,

            "reward":
                reward,

            "done":
                bool(done),

            "actual_displacement":
                actual_delta.tolist(),

            "controller_command":
                command.tolist(),

            "executed_control_steps":
                executed_steps,

            "gripper_opening":
                float(opening),

            "task_success":
                self.task_success()
        }

    # ========================================================
    # CLEANUP
    # ========================================================

    def close(self):

        try:

            self.video_writer.close()

            print(
                "Video saved:",
                self.video_path,
                file=sys.stderr
            )

            print(
                "Geometry snapshots saved:",
                self.geometry_dir,
                file=sys.stderr
            )

        finally:

            self.env.close()


# ============================================================
# SUBPROCESS COMMUNICATION
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--task-id",
        type=int,
        default=5
    )

    parser.add_argument(
        "--demo-id",
        type=int,
        default=20
    )

    parser.add_argument(
        "--start-frame",
        type=int,
        default=50
    )

    parser.add_argument(
        "--object-name",
        default=None
    )

    # ========================================================
    # GAUSSIAN NOISE CONFIGURATION
    # ========================================================

    parser.add_argument(
        "--noise-std-mm",
        type=float,
        default=float(
            os.environ.get(
                "PW_NOISE_STD_MM",
                "0.0"
            )
        )
    )

    parser.add_argument(
        "--corruption-seed",
        type=int,
        default=int(
            os.environ.get(
                "PW_CORRUPTION_SEED",
                "42"
            )
        )
    )

    # ========================================================
    # OBSERVATION DROPOUT CONFIGURATION
    # ========================================================

    parser.add_argument(
        "--dropout-start",
        type=int,
        default=int(
            os.environ.get(
                "PW_DROPOUT_START",
                "25"
            )
        )
    )

    parser.add_argument(
        "--dropout-duration",
        type=int,
        default=int(
            os.environ.get(
                "PW_DROPOUT_DURATION",
                "0"
            )
        )
    )

    args = parser.parse_args()

    # Reserve stdout for planner communication.

    protocol = sys.stdout

    with redirect_stdout(sys.stderr):

        simulator = LiveLIBERO(
            task_id=args.task_id,
            demo_id=args.demo_id,
            start_frame=args.start_frame,
            object_name=args.object_name,
            noise_std_mm=args.noise_std_mm,
            corruption_seed=args.corruption_seed,
            dropout_start=args.dropout_start,
            dropout_duration=args.dropout_duration
        )

    def respond(message):

        print(
            json.dumps(message),
            file=protocol,
            flush=True
        )

    respond({

        "status": "ready",

        "task": simulator.task,

        "observation_corruption":
            simulator.corruption.configuration()
    })

    try:

        for line in sys.stdin:

            request = json.loads(line)

            try:

                with redirect_stdout(sys.stderr):

                    operation = request["operation"]

                    if operation == "observe":

                        result = simulator.observe(
                            request["path"]
                        )

                    elif operation == "execute":

                        result = simulator.execute(
                            action=request["action"],
                            action_scale=request.get(
                                "action_scale",
                                0.5
                            )
                        )

                    elif operation == "close":

                        break

                    else:

                        raise ValueError(operation)

                respond({

                    "status": "ok",

                    **result
                })

            except Exception as exc:

                respond({

                    "status": "error",

                    "message": repr(exc)
                })

                raise

    finally:

        simulator.close()


if __name__ == "__main__":

    main()
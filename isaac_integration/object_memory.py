"""Persistent object geometry for partial observability."""

import copy
import numpy as np

from scipy.spatial import cKDTree


class ObjectMemory:

    def __init__(self):

        self.sample = None

        self.object_points = None

        self.object_center = None

        self.object_mask = None

        self.observation_index = None

        self.missing_steps = 0


    @property
    def available(self):

        return (
            self.sample is not None
            and self.object_points is not None
            and self.object_center is not None
            and self.object_mask is not None
        )


    def update(
        self,
        sample,
        object_points,
        object_center,
        observation_index
    ):

        if object_center is None:
            return False

        object_points = np.asarray(
            object_points,
            dtype=np.float32
        ).reshape(-1, 3)

        object_center = np.asarray(
            object_center,
            dtype=np.float64
        ).reshape(3)

        if len(object_points) < 10:
            return False

        if not np.isfinite(object_points).all():
            return False

        if not np.isfinite(object_center).all():
            return False

        scene_points = sample[
            "camera_0_scene_flows"
        ][0]

        tree = cKDTree(object_points)

        distances, _ = tree.query(
            scene_points,
            k=1
        )

        object_mask = distances <= 0.0001

        if not object_mask.any():
            return False

        self.sample = copy.deepcopy(sample)

        self.object_points = object_points.copy()

        self.object_center = object_center.copy()

        self.object_mask = object_mask.copy()

        self.observation_index = observation_index

        self.missing_steps = 0

        return True


    def mark_missing(self):

        self.missing_steps += 1


    def predict_object_points(self, predicted_center):

        if not self.available:

            raise RuntimeError(
                "No cached object geometry."
            )

        predicted_center = np.asarray(
            predicted_center,
            dtype=np.float64
        ).reshape(3)

        translation = (
            predicted_center - self.object_center
        )

        return (
            self.object_points
            + translation.astype(np.float32)
        )


    def reconstruct(
        self,
        current_sample,
        predicted_center
    ):

        if not self.available:

            raise RuntimeError(
                "Object memory unavailable."
            )

        predicted_center = np.asarray(
            predicted_center,
            dtype=np.float64
        ).reshape(3)

        translation = (
            predicted_center - self.object_center
        )

        reconstructed = copy.deepcopy(
            self.sample
        )

        # Use current robot geometry and proprioception.

        robot_keys = (
            "robot_flows",
            "robot_normals",
            "robot_colors",
            "right_gripper_pose",
            "right_gripper_open",
            "joint_positions",
            "finger_positions"
        )

        for key in robot_keys:

            reconstructed[key] = (
                current_sample[key].copy()
            )

        # Preserve current observation identifiers.

        metadata_keys = (
            "__key__",
            "__domain__",
            "source_simulator",
            "task_id",
            "demo_id",
            "start_frame",
            "frame_indices"
        )

        for key in metadata_keys:

            if key in current_sample:

                reconstructed[key] = copy.deepcopy(
                    current_sample[key]
                )

        # Translate cached object geometry.

        flows = reconstructed[
            "camera_0_scene_flows"
        ].copy()

        flows[:, self.object_mask, :] += (
            translation.astype(np.float32)
        )

        reconstructed[
            "camera_0_scene_flows"
        ] = flows

        reconstructed_points = (
            self.predict_object_points(
                predicted_center
            )
        )

        return reconstructed, reconstructed_points
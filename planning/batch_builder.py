"""Build PointWorld inputs for candidate action sequences."""

import sys
import copy

from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "zero_shots"))


from prepare_sample import (
    sample_robot_points,
    fuse_cameras,
    preprocess
)

from workspace import crop_workspace

from dataset_components.collate import custom_collate_fn

from planning.actions import build_robot_trajectory


class PointWorldBatchBuilder:

    def __init__(
        self,
        observation,
        args,
        device="cuda:0",
        step_size=0.02,
        controller_aware=False,
        action_scale=0.5
    ):

        self.observation = copy.deepcopy(observation)

        self.args = args
        self.device = torch.device(device)

        self.step_size = step_size
        self.controller_aware = controller_aware
        self.action_scale = float(action_scale)

        if not 0.0 < self.action_scale <= 0.5:

            raise ValueError(
                f"Invalid action scale: {self.action_scale}"
            )

        self.horizon = args.pred_horizon

        # Extract the currently observed robot.
        self.initial_points = (
            observation["robot_flows"][0].copy()
        )

        self.initial_normals = (
            observation["robot_normals"][0].copy()
        )

        self.initial_colors = (
            observation["robot_colors"][0].copy()
        )

        self.initial_pose = (
            observation["right_gripper_pose"][0].copy()
        )

        self.initial_opening = float(
            observation["right_gripper_open"][0].item()
        )

        # Remove all future scene information.
        self.observation = self.mask_future_scene(
            self.observation
        )

    def mask_future_scene(self, sample):
        """Retain only currently observed scene information."""

        total_frames = self.horizon + 1

        scene_fields = (
            "scene_flows",
            "scene_normals",
            "scene_colors",
            "scene_visibility",
            "scene_depth_valid_mask"
        )

        for key in list(sample.keys()):

            if key.endswith(scene_fields):

                value = sample[key]

                if isinstance(value, np.ndarray):

                    sample[key] = np.repeat(
                        value[0:1],
                        total_frames,
                        axis=0
                    )

        return sample

    def __call__(self, prefix):
        """Build a model-ready batch for an action prefix."""

        sample = copy.deepcopy(self.observation)

        # Generate the scale-aware candidate trajectory.
        trajectory, endpoint = build_robot_trajectory(
            initial_points=self.initial_points,
            initial_normals=self.initial_normals,
            initial_colors=self.initial_colors,
            initial_pose=self.initial_pose,
            initial_opening=self.initial_opening,
            prefix=prefix,
            step_size=self.step_size,
            horizon=self.horizon,
            controller_aware=self.controller_aware,
            action_scale=self.action_scale
        )

        # Replace recorded robot movements with
        # the proposed candidate trajectory.
        sample.update(trajectory)

        # Reuse the existing PointWorld pipeline.
        sample = sample_robot_points(
            sample,
            self.args.max_robot_points
        )

        sample = fuse_cameras(sample)

        sample = crop_workspace(sample)

        sample = preprocess(
            sample,
            self.args
        )

        # Preserve the native PointWorld coordinate shift.
        self.shift_amount = np.asarray(
            sample["__shift_amount__"],
            dtype=np.float32
        ).reshape(3).copy()

        # Use pretrained normalization statistics.
        sample["__domain__"] = "droid"

        batch = custom_collate_fn(
            [sample],
            args=self.args
        )

        # Explicitly restrict model inputs.
        allowed_keys = {
            "scene_flows",
            "scene_features",
            "scene_exists",
            "scene_context_mask",
            "scene_colors",
            "scene_normals",
            "robot_flows",
            "robot_features",
            "robot_exists",
            "__domain__",
            "__key__"
        }

        model_inputs = {}

        for key, value in batch.items():

            if (
                key not in allowed_keys
                and not key.startswith("cam")
            ):
                continue

            if isinstance(value, torch.Tensor):

                value = value.to(self.device)

            model_inputs[key] = value

        return model_inputs, endpoint
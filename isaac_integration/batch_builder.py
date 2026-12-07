"""Build belief-conditioned PointWorld action trajectories for Isaac."""

import sys
import copy

from pathlib import Path

import numpy as np
import torch

from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "zero_shots"))

from planning.actions import build_robot_trajectory

from predict import prepare_observation


class IsaacBatchBuilder:

    def __init__(
        self,
        observation,
        args,
        object_points,
        device="cuda:0",
        action_scale=0.5,
        frames_per_action=5
    ):

        self.observation = copy.deepcopy(observation)

        self.args = args

        self.device = torch.device(device)

        self.action_scale = float(action_scale)

        self.frames_per_action = int(frames_per_action)

        self.horizon = int(args.pred_horizon)

        self.step_size = 0.005

        self.object_points = np.asarray(
            object_points,
            dtype=np.float32
        ).reshape(-1, 3)

        if len(self.object_points) == 0:
            raise ValueError("No object geometry available.")

        if not np.isfinite(self.object_points).all():
            raise ValueError("Invalid object geometry.")

        if not 0 < self.action_scale <= 0.5:
            raise ValueError("Invalid action scale.")

        if not 1 <= self.frames_per_action <= self.horizon:
            raise ValueError("Invalid frames per action.")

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

        self.reference = None

        self.shift_amount = None

        self.point_mask = None

        self.build_reference()


    def expand_prefix(self, prefix):

        if not prefix:
            raise ValueError("Empty action prefix.")

        expanded = tuple(
            action
            for action in prefix
            for _ in range(self.frames_per_action)
        )

        if len(expanded) > self.horizon:

            raise ValueError(
                "Action sequence exceeds PointWorld horizon."
            )

        return expanded


    def build_batch(self, prefix):

        expanded = self.expand_prefix(prefix)

        sample = copy.deepcopy(self.observation)

        trajectory, endpoint = build_robot_trajectory(
            initial_points=self.initial_points,
            initial_normals=self.initial_normals,
            initial_colors=self.initial_colors,
            initial_pose=self.initial_pose,
            initial_opening=self.initial_opening,
            prefix=expanded,
            step_size=self.step_size,
            horizon=self.horizon,
            controller_aware=False,
            action_scale=self.action_scale
        )

        sample.update(trajectory)

        batch, shift = prepare_observation(
            sample,
            self.args
        )

        shift = np.asarray(
            shift,
            dtype=np.float32
        ).reshape(3)

        batch = {
            key: (
                value.to(self.device)
                if isinstance(value, torch.Tensor)
                else value
            )
            for key, value in batch.items()
        }

        if endpoint != len(expanded):

            raise RuntimeError(
                "Incorrect trajectory endpoint."
            )

        return batch, int(endpoint), shift


    def build_reference(self):

        reference, _, shift = self.build_batch(
            ("hold",)
        )

        self.reference = reference

        self.shift_amount = shift.copy()

        # Convert centered model coordinates
        # back into world coordinates.

        scene_points = (
            reference["scene_flows"][0, 0]
            .detach()
            .cpu()
            .numpy()
            - self.shift_amount
        )

        tree = cKDTree(
            self.object_points
        )

        distances, _ = tree.query(
            scene_points,
            k=1
        )

        mask = torch.as_tensor(
            distances < 0.008,
            dtype=torch.bool,
            device=self.device
        )

        exists = (
            reference["scene_exists"][0, 0]
            .bool()
        )

        self.point_mask = mask & exists

        print("\nISAAC PLANNING REFERENCE")

        print("-" * 60)

        print(
            "Cached object points:",
            len(self.object_points)
        )

        print(
            "Selected PointWorld object points:",
            self.point_mask.sum().item()
        )

        print(
            "Coordinate shift:",
            self.shift_amount
        )

        if not self.point_mask.any():

            raise RuntimeError(
                "No reconstructed object points "
                "survived PointWorld preprocessing."
            )


    def __call__(self, prefix):

        batch, endpoint, shift = (
            self.build_batch(prefix)
        )

        # Every candidate must use the same initial
        # scene and object point ordering.

        np.testing.assert_allclose(
            shift,
            self.shift_amount,
            rtol=0,
            atol=1e-6
        )

        torch.testing.assert_close(
            batch["scene_flows"][0, 0],
            self.reference["scene_flows"][0, 0],
            rtol=0,
            atol=1e-6
        )

        torch.testing.assert_close(
            batch["scene_exists"][0, 0],
            self.reference["scene_exists"][0, 0]
        )

        return batch, endpoint
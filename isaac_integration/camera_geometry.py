"""Calibrated RGB-D reconstruction for PointWorld."""

import numpy as np

from pxr import Usd, UsdGeom


class IsaacCameraGeometry:

    def __init__(
        self,
        stage,
        camera_path="/World/PointWorldCamera"
    ):

        self.stage = stage

        self.camera_path = camera_path

        self.camera = UsdGeom.Camera(
            stage.GetPrimAtPath(camera_path)
        )

        if not self.camera:

            raise RuntimeError(
                f"Camera not found: {camera_path}"
            )

        self.meters_per_unit = (
            UsdGeom.GetStageMetersPerUnit(stage)
        )

    def get_intrinsics(self, width, height):

        focal = float(
            self.camera.GetFocalLengthAttr().Get()
        )

        horizontal = float(
            self.camera.GetHorizontalApertureAttr().Get()
        )

        vertical = float(
            self.camera.GetVerticalApertureAttr().Get()
        )

        horizontal_offset = float(
            self.camera
            .GetHorizontalApertureOffsetAttr()
            .Get() or 0.0
        )

        vertical_offset = float(
            self.camera
            .GetVerticalApertureOffsetAttr()
            .Get() or 0.0
        )

        fx = width * focal / horizontal
        fy = height * focal / vertical

        cx = (
            (width - 1) / 2.0
            - width * horizontal_offset / horizontal
        )

        cy = (
            (height - 1) / 2.0
            + height * vertical_offset / vertical
        )

        return np.array([
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)

    def get_extrinsics(self):

        usd_transform = np.asarray(
            UsdGeom.Xformable(
                self.camera.GetPrim()
            ).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            ),
            dtype=np.float64
        )

        # USD row-vector to column-vector convention.

        camera_to_world = usd_transform.T.copy()

        camera_to_world[:3, 3] *= (
            self.meters_per_unit
        )

        # USD camera:
        # +X right, +Y up, -Z forward.
        #
        # OpenCV camera:
        # +X right, +Y down, +Z forward.

        cv_to_usd = np.diag([
            1.0, -1.0, -1.0, 1.0
        ])

        camera_to_world = (
            camera_to_world @ cv_to_usd
        )

        world_to_camera = np.linalg.inv(
            camera_to_world
        )

        return (
            camera_to_world.astype(np.float32),
            world_to_camera.astype(np.float32)
        )

    @staticmethod
    def backproject(depth, intrinsic):

        height, width = depth.shape

        u, v = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32)
        )

        fx = intrinsic[0, 0]
        fy = intrinsic[1, 1]

        cx = intrinsic[0, 2]
        cy = intrinsic[1, 2]

        z = depth

        x = (u - cx) * z / fx
        y = (v - cy) * z / fy

        return np.stack(
            [x, y, z],
            axis=-1
        )

    @staticmethod
    def estimate_normals(
        points,
        valid_mask,
        max_edge=0.04
    ):

        height, width, _ = points.shape

        normals = np.zeros_like(points)

        normal_valid = np.zeros(
            (height, width),
            dtype=bool
        )

        center = points[1:-1, 1:-1]

        left = points[1:-1, :-2]
        right = points[1:-1, 2:]

        upper = points[:-2, 1:-1]
        lower = points[2:, 1:-1]

        dx = right - left
        dy = lower - upper

        cross = np.cross(dx, dy)

        lengths = np.linalg.norm(
            cross,
            axis=-1
        )

        valid = (
            valid_mask[1:-1, 1:-1]
            & valid_mask[1:-1, :-2]
            & valid_mask[1:-1, 2:]
            & valid_mask[:-2, 1:-1]
            & valid_mask[2:, 1:-1]
        )

        for neighbor in [
            left, right, upper, lower
        ]:

            edge = np.linalg.norm(
                neighbor - center,
                axis=-1
            )

            valid &= edge < max_edge

        valid &= np.isfinite(lengths)
        valid &= lengths > 1e-10

        cross = np.divide(
            cross,
            lengths[..., None],
            out=np.zeros_like(cross),
            where=lengths[..., None] > 1e-10
        )

        # Orient normals toward the camera.

        direction = -center

        flip = (
            np.sum(
                cross * direction,
                axis=-1
            ) < 0
        )

        cross[flip] *= -1

        normals[1:-1, 1:-1] = cross

        normal_valid[1:-1, 1:-1] = valid

        return normals, normal_valid

    def reconstruct(self, observation):

        rgb = np.asarray(
            observation["rgb"],
            dtype=np.uint8
        )

        depth = np.asarray(
            observation["depth"],
            dtype=np.float32
        ).copy()

        height, width = depth.shape

        assert rgb.shape == (
            height, width, 3
        )

        valid = (
            np.isfinite(depth)
            & (depth > 0)
        )

        depth[~valid] = 0.0

        intrinsic = self.get_intrinsics(
            width, height
        )

        camera_to_world, extrinsic = (
            self.get_extrinsics()
        )

        camera_points = self.backproject(
            depth,
            intrinsic
        )

        camera_normals, normal_valid = (
            self.estimate_normals(
                camera_points,
                valid
            )
        )

        keep = valid & normal_valid

        points = camera_points[keep]

        normals = camera_normals[keep]

        colors = rgb[keep]

        rotation = camera_to_world[:3, :3]

        translation = camera_to_world[:3, 3]

        world_points = (
            points @ rotation.T
            + translation
        )

        world_normals = (
            normals @ rotation.T
        )

        world_normals /= np.maximum(
            np.linalg.norm(
                world_normals,
                axis=1,
                keepdims=True
            ),
            1e-10
        )

        assert len(world_points) > 0

        assert (
            world_points.shape
            == world_normals.shape
            == colors.shape
        )

        assert np.isfinite(
            world_points
        ).all()

        assert np.isfinite(
            world_normals
        ).all()

        assert np.allclose(
            np.linalg.norm(
                world_normals,
                axis=1
            ),
            1.0,
            atol=1e-5
        )

        return {
            "points": world_points.astype(
                np.float32
            ),

            "normals": world_normals.astype(
                np.float32
            ),

            "colors": colors,

            "rgb": rgb,

            "depth": depth,

            "intrinsic": intrinsic,

            "extrinsic": extrinsic,

            "camera_to_world": camera_to_world,

            "valid_mask": keep
        }
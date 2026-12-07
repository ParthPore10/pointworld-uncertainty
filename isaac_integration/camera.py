"""
PointWorld - Isaac Sim RGB-D and Point Cloud Interface.
"""

import numpy as np

from isaacsim.sensors.experimental.rtx import (
    RtxCamera,
    CameraSensor
)


class IsaacRGBDCamera:

    def __init__(
        self,
        prim_path="/World/PointWorldCamera",
        width=320,
        height=180,
        frequency=10.0
    ):

        self.prim_path = prim_path
        self.width = width
        self.height = height
        self.frequency = frequency

        self.camera = None
        self.sensor = None

    # ========================================================
    # CAMERA INITIALIZATION
    # ========================================================

    def setup(self):

        print("\nInitializing RGB-D camera")

        self.camera = RtxCamera(
            self.prim_path,
            tick_rate=self.frequency,
            translations=[[0.3, 0.0, 1.8]],
            orientations=[[1.0, 0.0, 0.0, 0.0]]
        )


        self.sensor = CameraSensor(
            self.camera,
            resolution=(self.height, self.width),
            annotators=[
                "rgb",
                "distance_to_image_plane",
                "pointcloud"
            ]
        )

        print("RGB-D camera initialized")
        print("Point cloud annotator enabled")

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
    # POINT CLOUD EXTRACTION
    # ========================================================

    def get_pointcloud(self):

        data, info = self.sensor.get_data(
            "pointcloud"
        )

        points = self.to_numpy(data)

        if points is None or points.size == 0:

            return None

        if points.size % 3 != 0:

            print("Unexpected point cloud shape:",
                  points.shape)

            return None

        points = points.reshape(-1, 3)

        valid_mask = np.isfinite(points).all(
            axis=1
        )

        points = points[valid_mask]

        if len(points) == 0:

            return None

        return points.astype(np.float32)

    # ========================================================
    # RGB-D OBSERVATION
    # ========================================================

    def observe(self):

        rgb_data, _ = self.sensor.get_data(
            "rgb"
        )

        depth_data, _ = self.sensor.get_data(
            "distance_to_image_plane"
        )

        rgb = self.to_numpy(rgb_data)

        depth = self.to_numpy(depth_data)

        if rgb is None or depth is None:

            return None

        if rgb.size == 0 or depth.size == 0:

            return None

        rgb = rgb[..., :3]

        depth = np.squeeze(depth)

        if rgb.shape[:2] != depth.shape:

            return None

        valid_mask = (
            np.isfinite(depth)
            & (depth > 0)
        )

        points = self.get_pointcloud()

        return {
            "rgb": rgb,
            "depth": depth,
            "valid_mask": valid_mask,
            "pointcloud": points
        }

    # ========================================================
    # POINT CLOUD DIAGNOSTICS
    # ========================================================

    @staticmethod
    def print_pointcloud(points):

        print("\n3D POINT CLOUD")

        if points is None:

            print("Point cloud not ready")

            return

        print("Shape:", points.shape)

        print("Data type:", points.dtype)

        print("Number of points:", len(points))

        print("Minimum XYZ:", points.min(axis=0))

        print("Maximum XYZ:", points.max(axis=0))

        print("Mean XYZ:", points.mean(axis=0))

        print("\nFirst five points:")

        print(points[:5])

    # ========================================================
    # COMPLETE CAMERA DIAGNOSTICS
    # ========================================================

    def print_observation(self):

        observation = self.observe()

        if observation is None:

            print("Camera frame not ready")

            return

        rgb = observation["rgb"]

        depth = observation["depth"]

        valid_mask = observation["valid_mask"]

        print("\nRGB-D OBSERVATION")

        print("RGB shape:", rgb.shape)

        print("Depth shape:", depth.shape)

        print("RGB dtype:", rgb.dtype)

        print("Depth dtype:", depth.dtype)

        print("Valid depth pixels:", valid_mask.sum())

        if valid_mask.any():

            valid_depth = depth[valid_mask]

            print("Minimum depth:", valid_depth.min())

            print("Maximum depth:", valid_depth.max())

            print("Mean depth:", valid_depth.mean())

        self.print_pointcloud(
            observation["pointcloud"]
        )
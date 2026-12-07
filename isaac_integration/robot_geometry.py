"""Persistent USD gripper geometry for PointWorld."""

import numpy as np

from pxr import Usd, UsdGeom


class IsaacGripperGeometry:

    GROUPS = {
        "panda_hand": 512,
        "panda_leftfinger": 256,
        "panda_rightfinger": 256
    }

    def __init__(self, stage, seed=42):

        self.stage = stage

        self.rng = np.random.default_rng(seed)

        self.samples = []

        self.meters_per_unit = (
            UsdGeom.GetStageMetersPerUnit(stage)
        )

    @staticmethod
    def get_triangles(prim):

        mesh = UsdGeom.Mesh(prim)

        vertices = np.asarray(
            mesh.GetPointsAttr().Get(),
            dtype=np.float64
        )

        counts = np.asarray(
            mesh.GetFaceVertexCountsAttr().Get(),
            dtype=np.int64
        )

        indices = np.asarray(
            mesh.GetFaceVertexIndicesAttr().Get(),
            dtype=np.int64
        )

        triangles = []
        offset = 0

        for count in counts:

            face = indices[offset:offset + count]

            # Triangulate polygon faces.

            for i in range(1, count - 1):

                triangles.append([
                    face[0],
                    face[i],
                    face[i + 1]
                ])

            offset += count

        triangles = vertices[
            np.asarray(triangles, dtype=np.int64)
        ]

        if mesh.GetOrientationAttr().Get() == "leftHanded":

            triangles = triangles[:, [0, 2, 1]]

        return triangles

    def find_meshes(self, link_name):

        prefix = (
            f"/World/robot/{link_name}/geometry/"
        )

        meshes = []

        for prim in Usd.PrimRange.Stage(
            self.stage,
            Usd.TraverseInstanceProxies()
        ):

            if not prim.IsA(UsdGeom.Mesh):
                continue

            path = str(prim.GetPath())

            if path.startswith(prefix):

                meshes.append(prim)

        return sorted(
            meshes,
            key=lambda prim: str(prim.GetPath())
        )

    def sample_group(self, link_name, count):

        meshes = self.find_meshes(link_name)

        if not meshes:

            raise RuntimeError(
                f"No visual meshes found for {link_name}"
            )

        cache = UsdGeom.XformCache(
            Usd.TimeCode.Default()
        )

        triangles = []
        areas = []
        mesh_ids = []

        for mesh_id, prim in enumerate(meshes):

            local_triangles = self.get_triangles(
                prim
            )

            transform = np.asarray(
                cache.GetLocalToWorldTransform(prim),
                dtype=np.float64
            )

            # USD uses row-vector transformations.

            world_triangles = (
                local_triangles @ transform[:3, :3]
                + transform[3, :3]
            )

            edge1 = (
                world_triangles[:, 1]
                - world_triangles[:, 0]
            )

            edge2 = (
                world_triangles[:, 2]
                - world_triangles[:, 0]
            )

            area = (
                np.linalg.norm(
                    np.cross(edge1, edge2),
                    axis=1
                ) / 2.0
            )

            valid = (
                np.isfinite(area)
                & (area > 1e-12)
            )

            triangles.append(
                local_triangles[valid]
            )

            areas.append(area[valid])

            mesh_ids.append(
                np.full(
                    valid.sum(),
                    mesh_id,
                    dtype=np.int32
                )
            )

        triangles = np.concatenate(triangles)
        areas = np.concatenate(areas)
        mesh_ids = np.concatenate(mesh_ids)

        if len(triangles) == 0:

            raise RuntimeError(
                f"No valid triangles for {link_name}"
            )

        selected = self.rng.choice(
            len(triangles),
            size=count,
            replace=True,
            p=areas / areas.sum()
        )

        selected_triangles = triangles[selected]

        uv = self.rng.random((count, 2))

        mask = uv.sum(axis=1) > 1.0

        uv[mask] = 1.0 - uv[mask]

        u = uv[:, 0:1]
        v = uv[:, 1:2]
        w = 1.0 - u - v

        points = (
            w * selected_triangles[:, 0]
            + u * selected_triangles[:, 1]
            + v * selected_triangles[:, 2]
        )

        normals = np.cross(
            selected_triangles[:, 1]
            - selected_triangles[:, 0],

            selected_triangles[:, 2]
            - selected_triangles[:, 0]
        )

        normals /= np.linalg.norm(
            normals,
            axis=1,
            keepdims=True
        )

        selected_mesh_ids = mesh_ids[selected]

        paths = [
            str(meshes[i].GetPath())
            for i in selected_mesh_ids
        ]

        print(
            f"{link_name}: "
            f"{len(meshes)} meshes, "
            f"{count} sampled points"
        )

        return {
            "local_points": points,
            "local_normals": normals,
            "mesh_paths": np.asarray(paths)
        }

    def setup(self):

        print("\nINITIALIZING GRIPPER GEOMETRY")
        print("=" * 60)

        self.samples = []

        for link_name, count in self.GROUPS.items():

            sample = self.sample_group(
                link_name,
                count
            )

            self.samples.append(sample)

        print("Total persistent robot points: 1024")

    def observe(self):

        if not self.samples:

            raise RuntimeError(
                "Initialize gripper geometry first."
            )

        # Rebuild cache for each observation so that
        # stale robot transforms are not reused.

        cache = UsdGeom.XformCache(
            Usd.TimeCode.Default()
        )

        all_points = []
        all_normals = []

        for sample in self.samples:

            local_points = sample["local_points"]
            local_normals = sample["local_normals"]
            paths = sample["mesh_paths"]

            points = np.zeros_like(local_points)

            normals = np.zeros_like(local_normals)

            for path in np.unique(paths):

                mask = paths == path

                prim = self.stage.GetPrimAtPath(
                    str(path)
                )

                transform = np.asarray(
                    cache.GetLocalToWorldTransform(
                        prim
                    ),
                    dtype=np.float64
                )

                linear = transform[:3, :3]

                translation = transform[3, :3]

                points[mask] = (
                    local_points[mask] @ linear
                    + translation
                )

                # Inverse-transpose transformation
                # preserves correct surface normals.

                normals[mask] = (
                    local_normals[mask]
                    @ np.linalg.inv(linear).T
                )

            normals /= np.linalg.norm(
                normals,
                axis=1,
                keepdims=True
            )

            all_points.append(
                points * self.meters_per_unit
            )

            all_normals.append(normals)

        points = np.concatenate(
            all_points
        ).astype(np.float32)

        normals = np.concatenate(
            all_normals
        ).astype(np.float32)

        colors = np.tile(
            np.array(
                [255, 0, 255],
                dtype=np.uint8
            ),
            (len(points), 1)
        )

        assert points.shape == (1024, 3)

        assert normals.shape == (1024, 3)

        assert colors.shape == (1024, 3)

        assert np.isfinite(points).all()

        assert np.isfinite(normals).all()

        assert np.allclose(
            np.linalg.norm(normals, axis=1),
            1.0,
            atol=1e-5
        )

        return {
            "points": points,
            "normals": normals,
            "colors": colors
        }
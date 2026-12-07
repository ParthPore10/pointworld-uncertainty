from scene import IsaacPointWorldScene

from pxr import Usd, UsdGeom
import omni.usd
import numpy as np


def main():

    scene = IsaacPointWorldScene()

    try:

        scene.setup()

        stage = omni.usd.get_context().get_stage()

        print("\nGRIPPER MESH INSPECTION")
        print("=" * 60)

        print(
            "Meters per unit:",
            UsdGeom.GetStageMetersPerUnit(stage)
        )

        mesh_count = 0

        for prim in Usd.PrimRange.Stage(
            stage,
            Usd.TraverseInstanceProxies()
        ):

            path = str(prim.GetPath())

            if not prim.IsA(UsdGeom.Mesh):
                continue

            if not any(
                key in path.lower()
                for key in [
                    "hand",
                    "finger",
                    "gripper"
                ]
            ):
                continue

            mesh = UsdGeom.Mesh(prim)

            vertices = np.asarray(
                mesh.GetPointsAttr().Get()
            )

            faces = np.asarray(
                mesh.GetFaceVertexCountsAttr().Get()
            )

            transform = (
                UsdGeom.Xformable(prim)
                .ComputeLocalToWorldTransform(
                    Usd.TimeCode.Default()
                )
            )

            mesh_count += 1

            print("\nMesh:", path)
            print("Vertices:", vertices.shape)
            print("Faces:", len(faces))
            print("Face sizes:", np.unique(faces))
            print("Instance proxy:", prim.IsInstanceProxy())
            print("World position:", transform.ExtractTranslation())

        print("\nTotal gripper meshes:", mesh_count)

        print("\nINSPECTION COMPLETED")

    finally:

        scene.close()


if __name__ == "__main__":
    main()
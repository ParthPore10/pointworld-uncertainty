import numpy as np
import mujoco
from replay import (
    load_task,
    load_demo,
    create_env,
    restore_frame
)

from robosuite.utils.camera_utils import (
    get_real_depth_map,
    get_camera_intrinsic_matrix,
    get_camera_extrinsic_matrix
)


def extract_camera(env, obs, camera_name="agentview"):
    """Extract synchronized RGB-D and geometry information."""

    sim = env.env.sim

    rgb = np.flipud(
        obs[f"{camera_name}_image"]
    ).copy()

    height, width = rgb.shape[:2]

    segmentation, depth_raw = sim.render(
        camera_name=camera_name,
        height=height,
        width=width,
        depth=True,
        segmentation=True
    )

    segmentation = np.flipud(segmentation).copy()

    depth = get_real_depth_map(sim, depth_raw)
    depth = np.flipud(depth).copy().squeeze()

    object_types = segmentation[..., 0]
    geom_ids = segmentation[..., 1].astype(np.int32)

    valid = (
        (object_types == int(mujoco.mjtObj.mjOBJ_GEOM))
        & (geom_ids >= 0)
        & (geom_ids < sim.model.ngeom)
    )

    geom_ids[~valid] = -1

    K = get_camera_intrinsic_matrix(
        sim,
        camera_name,
        height,
        width
    )

    T = get_camera_extrinsic_matrix(
        sim,
        camera_name
    )

    return {
        "rgb": rgb,
        "depth": depth,
        "intrinsics": K,
        "camera_to_world": T,
        "geom_ids": geom_ids
    }


def main():

    task, dataset_path, bddl_path = load_task()
    demo = load_demo(dataset_path)
    env = create_env(bddl_path)

    try:
        obs = restore_frame(env, demo, timestep=0)
        camera = extract_camera(env, obs)

        print("RGB shape:", camera["rgb"].shape)
        print("Depth shape:", camera["depth"].shape)

        print("\nDepth range (meters):")
        print("Min:", camera["depth"].min())
        print("Max:", camera["depth"].max())

        print("\nIntrinsic matrix:")
        print(camera["intrinsics"])

        print("\nCamera-to-world matrix:")
        print(camera["camera_to_world"])

        print("\nCAMERA EXTRACTION COMPLETED")

    finally:
        env.close()


if __name__ == "__main__":
    main()
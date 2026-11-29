import numpy as np
import mujoco

from replay import (
    load_task,
    load_demo,
    create_env,
    restore_frame
)

from camera import extract_camera
from pointcloud import generate_pointcloud
from segmentation import extract_segmentation
from validate_alignment import evaluate_alignment

from robosuite.utils.camera_utils import get_real_depth_map


def extract_synchronized_render(
    env,
    camera_name="agentview",
    height=128,
    width=128
):
    """Extract segmentation and depth in one render pass."""

    sim = env.env.sim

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

    return depth, geom_ids


def main():

    task, dataset_path, bddl_path = load_task()

    demo = load_demo(dataset_path)
    env = create_env(bddl_path)

    try:

        for t in [0, 25, 50, 75, 96]:

            obs = restore_frame(env, demo, t)

            camera = extract_camera(env, obs)

            old_cloud = generate_pointcloud(camera)
            old_ids = extract_segmentation(env)

            depth, geom_ids = extract_synchronized_render(env)

            new_camera = camera.copy()
            new_camera["depth"] = depth

            new_cloud = generate_pointcloud(new_camera)

            print(f"\n{'=' * 50}")
            print(f"FRAME {t}")
            print("=" * 50)

            print("\nOriginal rendering:")

            old_results = evaluate_alignment(
                env,
                old_cloud["points"],
                old_ids
            )

            for key, value in old_results.items():
                print(f"{key}: {value:.6f}")

            print("\nSynchronized rendering:")

            new_results = evaluate_alignment(
                env,
                new_cloud["points"],
                geom_ids
            )

            for key, value in new_results.items():
                print(f"{key}: {value:.6f}")

            print("\nDepth comparison:")

            difference = np.abs(
                camera["depth"] - depth
            )

            print("Mean difference:", difference.mean())
            print("Max difference:", difference.max())

            print(
                "Segmentation agreement:",
                np.mean(old_ids == geom_ids)
            )

        print("\nRENDER VALIDATION COMPLETED")

    finally:
        env.close()


if __name__ == "__main__":
    main()
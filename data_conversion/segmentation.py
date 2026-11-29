import numpy as np
import mujoco
from pathlib import Path

from replay import (
    load_task,
    load_demo,
    create_env,
    restore_frame
)

from camera import extract_camera
from pointcloud import generate_pointcloud, save_ply

from robosuite.utils.camera_utils import (
    get_camera_segmentation
)


def extract_segmentation(
    env,
    camera_name="agentview",
    height=128,
    width=128
):
    """Extract per-pixel MuJoCo geometry IDs."""

    sim = env.env.sim

    segmentation = get_camera_segmentation(
        sim,
        camera_name,
        height,
        width
    )

    object_types = segmentation[..., 0]
    geom_ids = segmentation[..., 1].astype(np.int32)

    # Exclude background and non-geometry objects.
    valid = (
        (object_types == int(mujoco.mjtObj.mjOBJ_GEOM))
        & (geom_ids >= 0)
        & (geom_ids < sim.model.ngeom)
    )

    geom_ids[~valid] = -1

    return geom_ids


def get_geometry_info(env, geom_ids):
    """Map visible geometry IDs to geometry and body names."""

    sim = env.env.sim

    geometry_info = {}

    ids, counts = np.unique(
        geom_ids,
        return_counts=True
    )

    for geom_id, count in zip(ids, counts):

        if geom_id < 0:
            continue

        geom_id = int(geom_id)

        geom_name = sim.model.geom_id2name(geom_id)

        body_id = int(
            sim.model.geom_bodyid[geom_id]
        )

        body_name = sim.model.body_id2name(body_id)

        geometry_info[geom_id] = {
            "geom_name": geom_name,
            "body_id": body_id,
            "body_name": body_name,
            "point_count": int(count)
        }

    return geometry_info


def colorize_segmentation(geom_ids):
    """Assign a deterministic color to each geometry."""

    colors = np.zeros(
        (*geom_ids.shape, 3),
        dtype=np.uint8
    )

    for geom_id in np.unique(geom_ids):

        if geom_id < 0:
            continue

        rng = np.random.default_rng(int(geom_id))

        color = rng.integers(
            50, 256, size=3, dtype=np.uint8
        )

        colors[geom_ids == geom_id] = color

    return colors


def main():

    task, dataset_path, bddl_path = load_task()

    demo = load_demo(dataset_path)
    env = create_env(bddl_path)

    output_dir = (
        Path(__file__).resolve().parent.parent
        / "outputs"
        / "segmentation"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    try:

        for t in [0, 25, 50, 75, 96]:

            obs = restore_frame(env, demo, t)

            camera = extract_camera(env, obs)
            cloud = generate_pointcloud(camera)

            geom_ids = extract_segmentation(env)

            assert geom_ids.shape == cloud["points"].shape[:2]

            info = get_geometry_info(env, geom_ids)

            print(f"\nFrame {t}")
            print("Segmentation shape:", geom_ids.shape)
            print("Visible geometries:", len(info))
            print("Valid points:", np.sum(geom_ids >= 0))
            print("Unassigned points:", np.sum(geom_ids < 0))

            print("\nVisible geometry details:")

            for geom_id, details in info.items():

                print(
                    geom_id,
                    details["geom_name"],
                    details["body_name"],
                    details["point_count"]
                )

            colors = colorize_segmentation(geom_ids)

            save_ply(
                output_dir / f"segmented_{t:04d}.ply",
                cloud["points"],
                colors
            )

            np.save(
                output_dir / f"geom_ids_{t:04d}.npy",
                geom_ids
            )

        print("\nSEGMENTATION COMPLETED")

    finally:
        env.close()


if __name__ == "__main__":
    main()
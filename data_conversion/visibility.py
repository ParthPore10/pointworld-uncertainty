import numpy as np
from pathlib import Path

from replay import (
    load_task,
    load_demo,
    create_env,
    restore_frame
)

from camera import extract_camera


def project_points(points_world, K, T):
    """Project world-space points into image coordinates."""

    R = T[:3, :3]
    translation = T[:3, 3]

    # World coordinates to camera coordinates.
    points_camera = (points_world - translation) @ R

    z = points_camera[:, 2]

    safe_z = np.where(z > 1e-6, z, np.nan)

    u = (
        K[0, 0] * points_camera[:, 0] / safe_z
        + K[0, 2]
    )

    v = (
        K[1, 1] * points_camera[:, 1] / safe_z
        + K[1, 2]
    )

    return u, v, z


def compute_visibility(
    points_world,
    point_geom_ids,
    camera,
    depth_tolerance=0.015
):
    """Estimate which tracked points are visible."""

    K = camera["intrinsics"]
    T = camera["camera_to_world"]

    depth = camera["depth"]
    geom_ids = camera["geom_ids"]

    height, width = depth.shape

    u, v, z = project_points(
        points_world,
        K,
        T
    )

    valid = (
        np.isfinite(u)
        & np.isfinite(v)
        & np.isfinite(z)
        & (z > 0)
        & (u >= -0.5)
        & (u < width - 0.5)
        & (v >= -0.5)
        & (v < height - 0.5)
    )

    indices = np.flatnonzero(valid)

    px = np.floor(u[indices] + 0.5).astype(np.int32)    
    py = np.floor(v[indices] + 0.5).astype(np.int32)

    observed_depth = depth[py, px]
    observed_geom = geom_ids[py, px]

    depth_error = np.abs(
        z[indices] - observed_depth
    )

    depth_match = depth_error <= depth_tolerance

    geometry_match = (
        point_geom_ids[indices] == observed_geom
    )

    visibility = np.zeros(
        len(points_world),
        dtype=bool
    )

    visibility[indices] = (
        depth_match & geometry_match
    )

    return visibility


def main():

    root = Path(__file__).resolve().parent.parent

    trajectory_path = (
        root
        / "outputs/correspondence/demo_0_trajectories.npz"
    )

    with np.load(trajectory_path) as data:

        trajectories = data["trajectories"]
        geom_ids = data["geom_ids"]

    task, dataset_path, bddl_path = load_task()

    demo = load_demo(dataset_path)
    env = create_env(bddl_path)

    num_frames, num_points, _ = trajectories.shape

    visibility = np.zeros(
        (num_frames, num_points),
        dtype=bool
    )

    try:

        for t in range(num_frames):

            obs = restore_frame(env, demo, t)

            camera = extract_camera(env, obs)

            visibility[t] = compute_visibility(
                trajectories[t],
                geom_ids,
                camera
            )

            if t % 10 == 0 or t == num_frames - 1:

                visible = visibility[t].sum()

                print(
                    f"Frame {t:03d} | "
                    f"Visible: {visible}/{num_points} | "
                    f"{visibility[t].mean():.2%}"
                )

        print("\nVISIBILITY VALIDATION")

        print("Visibility shape:", visibility.shape)

        print(
            "Initial visibility:",
            visibility[0].mean()
        )

        print(
            "Final visibility:",
            visibility[-1].mean()
        )

        print(
            "Mean visibility:",
            visibility.mean()
        )

        print(
            "Always visible:",
            visibility.all(axis=0).sum()
        )

        print(
            "Hidden at least once:",
            (~visibility.all(axis=0)).sum()
        )

        print(
            "Never visible:",
            (~visibility.any(axis=0)).sum()
        )

        output_dir = root / "outputs/visibility"

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        np.save(
            output_dir / "demo_0_visibility.npy",
            visibility
        )

        print("\nVISIBILITY GENERATION COMPLETED")

    finally:
        env.close()


if __name__ == "__main__":
    main()
    
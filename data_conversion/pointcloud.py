import numpy as np
from pathlib import Path

from replay import (
    load_task,
    load_demo,
    create_env,
    restore_frame
)

from camera import extract_camera


def backproject_depth(depth, K):
    """Convert metric depth into camera-space 3D points."""

    height, width = depth.shape

    v, u = np.indices((height, width))

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    z = depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    points = np.stack([x, y, z], axis=-1)

    return points


def transform_to_world(points, T):
    """Transform camera-space points into world space."""

    R = T[:3, :3]
    translation = T[:3, 3]

    return points @ R.T + translation


def generate_pointcloud(camera):
    """Generate an organized colored world-space point cloud."""

    points_camera = backproject_depth(
        camera["depth"],
        camera["intrinsics"]
    )

    points_world = transform_to_world(
        points_camera,
        camera["camera_to_world"]
    )

    return {
        "points": points_world.astype(np.float32),
        "colors": camera["rgb"].astype(np.uint8)
    }


def save_ply(path, points, colors):
    """Export a colored point cloud to a PLY file."""

    points = points.reshape(-1, 3)
    colors = colors.reshape(-1, 3)

    valid = np.isfinite(points).all(axis=1)

    points = points[valid]
    colors = colors[valid]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:

        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")

        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")

        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")

        f.write("end_header\n")

        data = np.column_stack([points, colors])

        np.savetxt(
            f,
            data,
            fmt="%.6f %.6f %.6f %d %d %d"
        )


def main():

    task, dataset_path, bddl_path = load_task()

    demo = load_demo(dataset_path)
    env = create_env(bddl_path)

    output_dir = (
        Path(__file__).resolve().parent.parent
        / "outputs"
        / "pointclouds"
    )

    try:

        for t in [0, 25, 50, 75, 96]:

            obs = restore_frame(env, demo, t)

            camera = extract_camera(env, obs)

            cloud = generate_pointcloud(camera)

            points = cloud["points"]
            colors = cloud["colors"]

            print(f"\nFrame {t}")
            print("Point shape:", points.shape)
            print("Color shape:", colors.shape)
            print("Total points:", points.size // 3)

            print("World minimum:",
                  points.reshape(-1, 3).min(axis=0))

            print("World maximum:",
                  points.reshape(-1, 3).max(axis=0))

            path = output_dir / f"frame_{t:04d}.ply"

            save_ply(path, points, colors)

            print("Saved:", path)

        print("\nPOINT CLOUD GENERATION COMPLETED")

    finally:
        env.close()


if __name__ == "__main__":
    main() 
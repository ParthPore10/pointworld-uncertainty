import numpy as np
from pathlib import Path

from replay import (
    load_task,
    load_demo,
    create_env,
    restore_frame
)

from camera import extract_camera
from pointcloud import generate_pointcloud


def estimate_normals(
    points,
    geom_ids,
    camera_position,
    max_neighbor_distance=0.05
):
    """Estimate geometry-aware surface normals."""

    height, width, _ = points.shape

    normals = np.zeros_like(
        points, dtype=np.float32
    )

    valid = np.zeros(
        (height, width), dtype=bool
    )

    center = points[1:-1, 1:-1]
    center_ids = geom_ids[1:-1, 1:-1]

    right = points[1:-1, 2:]
    left = points[1:-1, :-2]
    bottom = points[2:, 1:-1]
    top = points[:-2, 1:-1]

    def valid_neighbor(neighbor, neighbor_ids):

        distance = np.linalg.norm(
            neighbor - center,
            axis=-1
        )

        return (
            (center_ids >= 0)
            & (neighbor_ids == center_ids)
            & np.isfinite(distance)
            & (distance > 1e-8)
            & (distance <= max_neighbor_distance)
        )

    right_valid = valid_neighbor(
        right, geom_ids[1:-1, 2:]
    )

    left_valid = valid_neighbor(
        left, geom_ids[1:-1, :-2]
    )

    bottom_valid = valid_neighbor(
        bottom, geom_ids[2:, 1:-1]
    )

    top_valid = valid_neighbor(
        top, geom_ids[:-2, 1:-1]
    )

    # Horizontal surface tangent.
    dx = (
        np.where(
            right_valid[..., None],
            right - center,
            0.0
        )
        +
        np.where(
            left_valid[..., None],
            center - left,
            0.0
        )
    )

    # Vertical surface tangent.
    dy = (
        np.where(
            bottom_valid[..., None],
            bottom - center,
            0.0
        )
        +
        np.where(
            top_valid[..., None],
            center - top,
            0.0
        )
    )

    # Cross product of tangents.
    n = np.cross(dx, dy)

    lengths = np.linalg.norm(n, axis=-1)

    mask = (
        (right_valid | left_valid)
        & (bottom_valid | top_valid)
        & np.isfinite(lengths)
        & (lengths > 1e-10)
    )

    # Normalize to unit length.
    n[mask] /= lengths[mask, None]
    n[~mask] = 0.0

    # Orient normals toward the camera.
    view_direction = camera_position - center

    dot = np.sum(
        n * view_direction,
        axis=-1
    )

    n[dot < 0] *= -1

    normals[1:-1, 1:-1] = n
    valid[1:-1, 1:-1] = mask

    return normals, valid


def main():

    root = Path(__file__).resolve().parent.parent

    task, dataset_path, bddl_path = load_task()

    demo = load_demo(dataset_path)
    env = create_env(bddl_path)

    try:

        obs = restore_frame(env, demo, 0)

        camera = extract_camera(env, obs)
        cloud = generate_pointcloud(camera)

        points = cloud["points"]
        geom_ids = camera["geom_ids"]

        camera_position = (
            camera["camera_to_world"][:3, 3]
        )

        normals, valid_normals = estimate_normals(
            points,
            geom_ids,
            camera_position
        )

        # Preserve the correspondence module's point order.
        point_mask = (
            (geom_ids.reshape(-1) >= 0)
            & np.isfinite(
                points.reshape(-1, 3)
            ).all(axis=1)
            & (camera["depth"].reshape(-1) > 0)
        )

        selected_points = (
            points.reshape(-1, 3)[point_mask]
        )

        normals = (
            normals.reshape(-1, 3)[point_mask]
        )

        valid_normals = (
            valid_normals.reshape(-1)[point_mask]
        )

        # Verify alignment with saved trajectories.
        with np.load(
            root
            / "outputs/correspondence/demo_0_trajectories.npz"
        ) as data:

            np.testing.assert_allclose(
                selected_points,
                data["points"],
                atol=1e-5,
                rtol=0
            )

        assert valid_normals.any()

        lengths = np.linalg.norm(
            normals[valid_normals],
            axis=1
        )

        print("\nNORMAL VALIDATION")

        print("Normals shape:", normals.shape)
        print("Valid normals:", valid_normals.sum())
        print("Invalid normals:", (~valid_normals).sum())
        print("Coverage:", valid_normals.mean())

        print("Mean normal length:", lengths.mean())
        print("Minimum normal length:", lengths.min())
        print("Maximum normal length:", lengths.max())

        print(
            "All finite:",
            np.isfinite(normals).all()
        )

        assert np.isfinite(normals).all()

        assert np.allclose(
            lengths, 1.0, atol=1e-5
        )

        output_dir = root / "outputs/normals"

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        np.savez_compressed(
            output_dir / "demo_0_normals.npz",
            normals=normals,
            valid_normals=valid_normals
        )

        print("\nNORMAL ESTIMATION COMPLETED")

    finally:
        env.close()


if __name__ == "__main__":
    main()
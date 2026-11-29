import numpy as np
from pathlib import Path

from replay import (
    load_task,
    load_demo,
    create_env,
    restore_frame
)

from camera import extract_camera
from pointcloud import generate_pointcloud, save_ply
from segmentation import extract_segmentation


def get_body_transforms(env):
    """Extract world-space positions and rotations."""

    sim = env.env.sim

    positions = np.asarray(
        sim.data.body_xpos
    ).copy()

    rotations = np.asarray(
        sim.data.body_xmat
    ).reshape(-1, 3, 3).copy()

    return positions, rotations


def world_to_local(points, body_ids, positions, rotations):
    """Convert world points into body-local coordinates."""

    centered = points - positions[body_ids]

    local_points = np.einsum(
        "nji,nj->ni",
        rotations[body_ids],
        centered
    )

    return local_points


def local_to_world(local_points, body_ids, positions, rotations):
    """Recover world coordinates using current body poses."""

    world_points = np.einsum(
        "nij,nj->ni",
        rotations[body_ids],
        local_points
    )

    return world_points + positions[body_ids]


def initialize_points(env, obs):
    """Associate initial 3D points with physical bodies."""
    
    sim = env.env.sim

    camera = extract_camera(env, obs)
    cloud = generate_pointcloud(camera)

    geom_ids = camera["geom_ids"]

    points = cloud["points"].reshape(-1, 3)
    colors = cloud["colors"].reshape(-1, 3)
    geom_ids = geom_ids.reshape(-1)

    valid = (
        (geom_ids >= 0)
        & np.isfinite(points).all(axis=1)
        & (camera["depth"].reshape(-1) > 0)
    )

    points = points[valid]
    colors = colors[valid]
    geom_ids = geom_ids[valid]

    body_ids = np.asarray(
        sim.model.geom_bodyid
    )[geom_ids]

    positions, rotations = get_body_transforms(env)

    local_points = world_to_local(
        points,
        body_ids,
        positions,
        rotations
    )

    return {
        "points": points,
        "colors": colors,
        "geom_ids": geom_ids,
        "body_ids": body_ids,
        "local_points": local_points
    }


def track_points(env, demo, initial):
    """Track initial physical points across all frames."""

    num_frames = len(demo["states"]) - 1
    num_points = len(initial["points"])

    trajectories = np.empty(
        (num_frames, num_points, 3),
        dtype=np.float32
    )

    for t in range(num_frames):

        restore_frame(env, demo, t)

        positions, rotations = get_body_transforms(env)

        trajectories[t] = local_to_world(
            initial["local_points"],
            initial["body_ids"],
            positions,
            rotations
        )

        if t % 10 == 0:
            print(f"Processed frame {t}/{num_frames - 1}")

    return trajectories


def validate_trajectories(initial, trajectories):
    """Perform basic trajectory consistency checks."""

    reconstruction_error = np.linalg.norm(
        trajectories[0] - initial["points"],
        axis=1
    )

    displacement = np.linalg.norm(
        trajectories - trajectories[0],
        axis=-1
    )

    max_displacement = displacement.max(axis=0)

    print("\nTrajectory validation")
    print("Mean reconstruction error:",
          reconstruction_error.mean())

    print("Max reconstruction error:",
          reconstruction_error.max())

    print("All finite:",
          np.isfinite(trajectories).all())

    print("Mean maximum displacement:",
          max_displacement.mean())

    print("Maximum displacement:",
          max_displacement.max())

    print("Moving points (> 1 cm):",
          np.sum(max_displacement > 0.01))

    print("Stationary points (<= 1 mm):",
          np.sum(max_displacement <= 0.001))

    assert np.isfinite(trajectories).all()
    assert reconstruction_error.max() < 1e-5


def main():

    task, dataset_path, bddl_path = load_task()

    demo = load_demo(dataset_path)
    env = create_env(bddl_path)

    output_dir = (
        Path(__file__).resolve().parent.parent
        / "outputs"
        / "correspondence"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    try:

        obs = restore_frame(env, demo, 0)

        initial = initialize_points(env, obs)

        print("Initial points:", initial["points"].shape)

        print("Unique bodies:",
              len(np.unique(initial["body_ids"])))

        trajectories = track_points(
            env,
            demo,
            initial
        )

        print("\nTrajectory shape:", trajectories.shape)

        validate_trajectories(initial, trajectories)

        np.savez_compressed(
            output_dir / "demo_0_trajectories.npz",
            **initial,
            trajectories=trajectories
        )

        for t in [0, 25, 50, 75, 96]:

            save_ply(
                output_dir / f"tracked_{t:04d}.ply",
                trajectories[t],
                initial["colors"]
            )

        print("\nTEMPORAL CORRESPONDENCE COMPLETED")

    finally:
        env.close()


if __name__ == "__main__":
    main()
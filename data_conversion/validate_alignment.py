import numpy as np

from replay import (
    load_task,
    load_demo,
    create_env,
    restore_frame
)

from camera import extract_camera
from pointcloud import generate_pointcloud
from segmentation import extract_segmentation


def evaluate_alignment(env, points, geom_ids):

    sim = env.env.sim

    points = points.reshape(-1, 3)
    geom_ids = geom_ids.reshape(-1)

    valid = (
        (geom_ids >= 0)
        & np.isfinite(points).all(axis=1)
    )

    points = points[valid]
    geom_ids = geom_ids[valid]

    body_ids = sim.model.geom_bodyid[geom_ids]

    robot_mask = np.array([
        (sim.model.body_id2name(int(b)) or "").startswith(
            ("robot0_", "gripper0_")
        )
        for b in body_ids
    ])

    points = points[robot_mask]
    geom_ids = geom_ids[robot_mask]

    # World-space centers of assigned geometries.
    centers = sim.data.geom_xpos[geom_ids]

    distances = np.linalg.norm(
        points - centers,
        axis=1
    )

    return {
        "robot_points": len(points),
        "mean_distance": distances.mean(),
        "median_distance": np.median(distances),
        "p95_distance": np.percentile(distances, 95),
        "max_distance": distances.max(),
        "points_over_50cm": np.sum(distances > 0.5)
    }


def main():

    task, dataset_path, bddl_path = load_task()

    demo = load_demo(dataset_path)
    env = create_env(bddl_path)

    try:

        for t in [0, 25, 50, 75, 96]:

            obs = restore_frame(env, demo, t)

            camera = extract_camera(env, obs)
            cloud = generate_pointcloud(camera)

            points = cloud["points"]
            geom_ids = extract_segmentation(env)

            candidates = {
                "Current orientation": geom_ids,
                "Vertical flip": np.flipud(geom_ids),
                "Horizontal flip": np.fliplr(geom_ids),
                "Both flips": np.flipud(
                    np.fliplr(geom_ids)
                )
            }

            print(f"\n{'=' * 50}")
            print(f"FRAME {t}")
            print("=" * 50)

            for name, candidate in candidates.items():

                results = evaluate_alignment(
                    env,
                    points,
                    candidate
                )

                print(f"\n{name}")

                for key, value in results.items():
                    print(f"{key}: {value:.6f}")

        print("\nALIGNMENT VALIDATION COMPLETED")

    finally:
        env.close()


if __name__ == "__main__":
    main()
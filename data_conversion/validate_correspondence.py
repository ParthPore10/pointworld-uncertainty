import numpy as np
from pathlib import Path

from replay import load_task, create_env


def main():

    root = Path(__file__).resolve().parent.parent

    data = np.load(
        root / "outputs/correspondence/demo_0_trajectories.npz"
    )

    trajectories = data["trajectories"]
    body_ids = data["body_ids"]
    geom_ids = data["geom_ids"]
    local_points = data["local_points"]

    task, dataset_path, bddl_path = load_task()
    env = create_env(bddl_path)

    try:

        sim = env.env.sim

        displacement = np.linalg.norm(
            trajectories - trajectories[0],
            axis=-1
        )

        max_displacement = displacement.max(axis=0)

        print("\nPER-BODY MOVEMENT ANALYSIS\n")

        print(
            f"{'Body':40s} {'Points':>8s} "
            f"{'Mean(m)':>10s} {'Max(m)':>10s}"
        )

        for body_id in np.unique(body_ids):

            mask = body_ids == body_id

            name = sim.model.body_id2name(
                int(body_id)
            ) or "unnamed"

            values = max_displacement[mask]

            print(
                f"{name:40s} "
                f"{mask.sum():8d} "
                f"{values.mean():10.4f} "
                f"{values.max():10.4f}"
            )

        print("\nTOP 10 HIGHEST DISPLACEMENT POINTS\n")

        top_indices = np.argsort(
            max_displacement
        )[-10:][::-1]

        for idx in top_indices:

            body_name = sim.model.body_id2name(
                int(body_ids[idx])
            )

            geom_name = sim.model.geom_id2name(
                int(geom_ids[idx])
            )

            timestep = int(
                np.argmax(displacement[:, idx])
            )

            print("\nPoint index:", idx)
            print("Body:", body_name)
            print("Geometry:", geom_name)

            print("Initial position:",
                  trajectories[0, idx])

            print("Position at maximum displacement:",
                  trajectories[timestep, idx])

            print("Timestep:", timestep)

            print("Displacement:",
                  max_displacement[idx])

            print("Distance from body origin:",
                  np.linalg.norm(local_points[idx]))

        print("\nDIAGNOSTIC COMPLETED")

    finally:
        env.close()


if __name__ == "__main__":
    main()
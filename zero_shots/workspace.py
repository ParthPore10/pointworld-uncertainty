
import numpy as np


WORKSPACE_MIN = np.array(
    [-0.8, -0.65, 0.65],
    dtype=np.float32
)

WORKSPACE_MAX = np.array(
    [0.5, 0.65, 1.5],
    dtype=np.float32
)


def crop_workspace(
    sample,
    bounds_min=WORKSPACE_MIN,
    bounds_max=WORKSPACE_MAX
):
    """
    Crop scene points using their initial world coordinates.

    Preserve temporal correspondence across all frames.
    Leave robot trajectories and camera observations unchanged.
    """

    points = sample["scene_flows"]

    initial_points = points[0]

    keep = np.all(
        (initial_points >= bounds_min)
        & (initial_points <= bounds_max),
        axis=-1
    )

    original_count = points.shape[1]

    retained_count = int(keep.sum())

    if retained_count == 0:
        raise ValueError(
            "Workspace crop removed all scene points."
        )

    # Apply identical point indices at every timestep.
    fields = [
        "scene_flows",
        "scene_colors",
        "scene_normals",
        "scene_visibility",
        "scene_depth_valid_mask"
    ]

    for key in fields:

        if key not in sample:
            continue

        values = sample[key]

        assert values.shape[1] == original_count

        sample[key] = values[:, keep].copy()

    print("\nWORKSPACE CROPPING")
    print("-" * 60)

    print("Bounds min:", bounds_min)
    print("Bounds max:", bounds_max)

    print("Original scene points:", original_count)
    print("Retained scene points:", retained_count)

    print(
        "Removed background points:",
        original_count - retained_count
    )

    print(
        f"Retention: "
        f"{100 * retained_count / original_count:.2f}%"
    )

    robot = sample["robot_flows"]

    print("\nROBOT WORKSPACE CHECK")

    print(
        "Initial robot min:",
        robot[0].min(axis=0)
    )

    print(
        "Initial robot max:",
        robot[0].max(axis=0)
    )

    robot_inside = np.all(
        (robot[0] >= bounds_min)
        & (robot[0] <= bounds_max),
        axis=-1
    )

    print(
        f"Initial robot inside workspace: "
        f"{100 * robot_inside.mean():.2f}%"
    )

    return sample

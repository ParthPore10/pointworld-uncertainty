"""Terminal placement execution and evaluation."""

import json
from pathlib import Path

import numpy as np


CUBE_SIZE = 0.0515
TABLE_HEIGHT = 0.0

HORIZONTAL_TOLERANCE = 0.015
VERTICAL_TOLERANCE = 0.010
MAX_BLIND_UNCERTAINTY = 0.030


def execute_placement(
    simulator,
    belief,
    goal,
    output_dir
):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 60)
    print("TERMINAL PLACEMENT")
    print("=" * 60)

    estimated_center = belief.mean.copy()

    uncertainty = float(belief.uncertainty)

    if uncertainty >= MAX_BLIND_UNCERTAINTY:

        raise RuntimeError(
            "Placement blocked by uncertainty guard."
        )

    # Execute placement using the estimated position.
    # No ground-truth position is used for control.

    result = simulator.request(
        "place",
        estimated_object_center=estimated_center.tolist()
    )

    # Observe the final scene.

    sample, points, observation = simulator.observe(
        output_dir / "final_placement_observation.npz"
    )

    # Ground truth is used only for evaluation.

    actual_position = np.asarray(
        observation["evaluation"]["true_object_position"],
        dtype=np.float64
    )

    placement_goal = np.asarray(
        goal,
        dtype=np.float64
    ).copy()

    placement_goal[2] = (
        TABLE_HEIGHT + CUBE_SIZE / 2.0
    )

    horizontal_error = float(
        np.linalg.norm(
            actual_position[:2] - placement_goal[:2]
        )
    )

    vertical_error = float(
        abs(actual_position[2] - placement_goal[2])
    )

    total_error = float(
        np.linalg.norm(
            actual_position - placement_goal
        )
    )

    horizontal_success = (
        horizontal_error <= HORIZONTAL_TOLERANCE
    )

    vertical_success = (
        vertical_error <= VERTICAL_TOLERANCE
    )

    release_confirmed = bool(
        result["release_confirmed"]
    )

    retreat_confirmed = (
        result["retreat_result"]["target_error_m"]
        <= 0.010
    )

    placement_success = (
        horizontal_success
        and vertical_success
        and release_confirmed
        and retreat_confirmed
    )

    summary = {
        "placement_success":
            bool(placement_success),

        "horizontal_success":
            bool(horizontal_success),

        "vertical_success":
            bool(vertical_success),

        "release_confirmed":
            release_confirmed,

        "retreat_confirmed":
            bool(retreat_confirmed),

        "estimated_center_before_placement":
            estimated_center.tolist(),

        "uncertainty_before_placement_mm":
            uncertainty * 1000,

        "placement_goal":
            placement_goal.tolist(),

        "actual_final_position":
            actual_position.tolist(),

        "horizontal_error_mm":
            horizontal_error * 1000,

        "vertical_error_mm":
            vertical_error * 1000,

        "total_position_error_mm":
            total_error * 1000,

        "object_visible_after_placement":
            bool(observation["object_visible"]),

        "controller_result":
            result
    }

    output_path = (
        output_dir / "placement_results.json"
    )

    with open(output_path, "w") as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("FINAL PICK-AND-PLACE RESULTS")
    print("=" * 60)

    print(
        "Placement successful:",
        placement_success
    )

    print(
        "Horizontal error (mm):",
        horizontal_error * 1000
    )

    print(
        "Vertical error (mm):",
        vertical_error * 1000
    )

    print(
        "Total position error (mm):",
        total_error * 1000
    )

    print(
        "Gripper release confirmed:",
        release_confirmed
    )

    print(
        "Retreat confirmed:",
        retreat_confirmed
    )

    print(
        "Object visible after placement:",
        summary["object_visible_after_placement"]
    )

    print("Results:", output_path)

    return summary
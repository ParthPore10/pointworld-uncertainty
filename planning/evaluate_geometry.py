"""Offline evaluation of 3D bowl localization."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import io
import json
import tarfile
import argparse

from pathlib import Path

import numpy as np

from scipy.optimize import least_squares


# Preliminary bowl geometry in meters.
BOTTOM_RADIUS = 0.032
TOP_RADIUS = 0.055

BOTTOM_HEIGHT = 0.008
TOP_HEIGHT = 0.053

VOXEL_SIZE = 0.002


def estimate_bowl_center_3d(points):
    """Estimate bowl base position and orientation."""

    points = np.asarray(
        points,
        dtype=np.float64
    ).reshape(-1, 3)

    points = points[
        np.isfinite(points).all(axis=1)
    ]

    if len(points) < 30:

        return None, {
            "valid": False,
            "reason": "Insufficient observations"
        }

    # Voxel downsampling reduces the influence
    # of uneven point density between cameras.

    points = (
        np.unique(
            np.round(
                points / VOXEL_SIZE
            ).astype(np.int64),
            axis=0
        ) * VOXEL_SIZE
    )

    origin = points.mean(axis=0)

    centered = points - origin

    def get_axis(parameters):

        axis = np.array([
            parameters[3],
            parameters[4],
            1.0
        ])

        return axis / np.linalg.norm(axis)

    def residuals(parameters):

        axis = get_axis(parameters)

        relative = (
            centered - parameters[:3]
        )

        # Height along the bowl's estimated axis.
        height = relative @ axis

        # Distance from the bowl's axis.
        radial_vectors = (
            relative
            - height[:, None] * axis
        )

        radius = np.linalg.norm(
            radial_vectors,
            axis=1
        )

        # Approximate bowl surface of revolution.
        # Radius increases from base to rim.

        height_fraction = np.clip(
            (
                height - BOTTOM_HEIGHT
            ) / (
                TOP_HEIGHT - BOTTOM_HEIGHT
            ),
            0.0,
            1.0
        )

        expected_radius = (
            BOTTOM_RADIUS
            + (
                TOP_RADIUS - BOTTOM_RADIUS
            ) * height_fraction
        )

        radial_error = (
            radius - expected_radius
        )

        # Penalize points extending below or above
        # the approximate physical bowl surface.

        bottom_error = 2.0 * np.minimum(
            height - BOTTOM_HEIGHT,
            0.0
        )

        top_error = 2.0 * np.maximum(
            height - TOP_HEIGHT,
            0.0
        )

        return np.concatenate([
            radial_error,
            bottom_error,
            top_error
        ])

    # Multiple initial orientations reduce the risk
    # of convergence to an incorrect local minimum.

    orientations = [
        (0.0, 0.0),
        (0.6, 0.0),
        (-0.6, 0.0),
        (0.0, 0.6),
        (0.0, -0.6)
    ]

    best_result = None

    for a, b in orientations:

        axis = np.array([
            a,
            b,
            1.0
        ])

        axis /= np.linalg.norm(axis)

        initial = np.concatenate([
            -0.030 * axis,
            [a, b]
        ])

        result = least_squares(
            residuals,
            initial,
            loss="soft_l1",
            f_scale=0.003,
            max_nfev=80,
            bounds=(
                [
                    -0.1,
                    -0.1,
                    -0.1,
                    -1.5,
                    -1.5
                ],
                [
                    0.1,
                    0.1,
                    0.1,
                    1.5,
                    1.5
                ]
            )
        )

        if (
            best_result is None
            or result.cost < best_result.cost
        ):

            best_result = result

    center = (
        best_result.x[:3] + origin
    )

    axis = get_axis(
        best_result.x
    )

    tilt_deg = float(
        np.degrees(
            np.arccos(
                np.clip(
                    axis[2],
                    -1.0,
                    1.0
                )
            )
        )
    )

    fit_rmse = float(
        np.sqrt(
            np.mean(
                residuals(
                    best_result.x
                ) ** 2
            )
        )
    )

    diagnostics = {
        "method": "3d_bowl_surface_fit",

        "valid": bool(
            best_result.success
            and np.isfinite(center).all()
        ),

        "estimated_axis":
            axis.tolist(),

        "estimated_tilt_deg":
            tilt_deg,

        "fit_rmse":
            fit_rmse,

        "optimization_cost":
            float(best_result.cost),

        "num_points":
            int(len(points))
    }

    return center, diagnostics


def horizontal_error(
    estimate,
    ground_truth
):
    """Horizontal localization error in meters."""

    return float(
        np.linalg.norm(
            np.asarray(estimate)[:2]
            - np.asarray(ground_truth)[:2]
        )
    )


def summarize(values):
    """Summarize localization errors in millimeters."""

    values = (
        np.asarray(
            values,
            dtype=np.float64
        ) * 1000.0
    )

    return {
        "mean_mm":
            float(values.mean()),

        "median_mm":
            float(np.median(values)),

        "std_mm":
            float(values.std()),

        "rmse_mm":
            float(
                np.sqrt(
                    np.mean(values**2)
                )
            ),

        "min_mm":
            float(values.min()),

        "max_mm":
            float(values.max()),

        "p95_mm":
            float(
                np.percentile(values, 95)
            )
    }


def evaluate_snapshot(data):

    points = data["object_points"]

    if len(points) < 30:

        return None

    raw_center = points.mean(axis=0)

    existing_center = data["object_center"]

    # Estimation uses observed points only.
    estimated_center, diagnostics = (
        estimate_bowl_center_3d(points)
    )

    if estimated_center is None:

        return None

    # Ground truth accessed exclusively
    # after computing the estimate.

    true_position = data[
        "true_object_position"
    ]

    true_tilt = float(
        data["bowl_tilt_deg"]
    )

    raw_error = horizontal_error(
        raw_center,
        true_position
    )

    existing_error = horizontal_error(
        existing_center,
        true_position
    )

    new_error = horizontal_error(
        estimated_center,
        true_position
    )

    return {
        "step": int(data["step"]),

        "raw_center":
            raw_center.tolist(),

        "existing_center":
            existing_center.tolist(),

        "estimated_center_3d":
            estimated_center.tolist(),

        "true_position":
            true_position.tolist(),

        "raw_error":
            raw_error,

        "existing_error":
            existing_error,

        "new_error":
            new_error,

        "true_tilt_deg":
            true_tilt,

        "estimated_tilt_deg":
            diagnostics["estimated_tilt_deg"],

        "tilt_error_deg":
            abs(
                true_tilt
                - diagnostics["estimated_tilt_deg"]
            ),

        "diagnostics":
            diagnostics
    }


def load_snapshots(source):

    source = Path(source)

    if source.is_dir():

        for path in sorted(
            source.glob("step_*.npz")
        ):

            with np.load(
                path,
                allow_pickle=False
            ) as data:

                yield {
                    key: data[key].copy()
                    for key in data.files
                }

    else:

        with tarfile.open(
            source,
            mode="r:*"
        ) as archive:

            members = sorted(
                [
                    member
                    for member in archive.getmembers()
                    if member.isfile()
                    and member.name.endswith(".npz")
                ],
                key=lambda member: member.name
            )

            for member in members:

                content = archive.extractfile(
                    member
                ).read()

                with np.load(
                    io.BytesIO(content),
                    allow_pickle=False
                ) as data:

                    yield {
                        key: data[key].copy()
                        for key in data.files
                    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True
    )

    parser.add_argument(
        "--output",
        default="geometry_evaluation.json"
    )

    args = parser.parse_args()

    history = []

    skipped = 0

    for snapshot in load_snapshots(
        args.input
    ):

        result = evaluate_snapshot(
            snapshot
        )

        if result is None:

            skipped += 1
            continue

        history.append(result)

        print(
            f"Step {result['step']:03d} | "
            f"Raw: "
            f"{result['raw_error'] * 1000:6.2f} mm | "
            f"2D: "
            f"{result['existing_error'] * 1000:6.2f} mm | "
            f"3D: "
            f"{result['new_error'] * 1000:6.2f} mm | "
            f"Tilt: "
            f"{result['estimated_tilt_deg']:5.2f} deg"
        )

    if not history:

        raise RuntimeError(
            "No valid geometry snapshots found"
        )

    raw_metrics = summarize([
        row["raw_error"]
        for row in history
    ])

    existing_metrics = summarize([
        row["existing_error"]
        for row in history
    ])

    new_metrics = summarize([
        row["new_error"]
        for row in history
    ])

    tilt_errors = np.asarray([
        row["tilt_error_deg"]
        for row in history
    ])

    valid_fits = sum(
        row["diagnostics"]["valid"]
        for row in history
    )

    improvement = 100.0 * (
        1.0
        - new_metrics["mean_mm"]
        / existing_metrics["mean_mm"]
    )

    results = {
        "evaluated_snapshots":
            len(history),

        "skipped_snapshots":
            skipped,

        "converged_fits":
            int(valid_fits),

        "raw_centroid":
            raw_metrics,

        "2d_circle_fit":
            existing_metrics,

        "3d_surface_fit":
            new_metrics,

        "improvement_over_2d_percent":
            improvement,

        "mean_tilt_error_deg":
            float(tilt_errors.mean()),

        "history":
            history
    }

    print("\n" + "=" * 60)

    print("GEOMETRY EVALUATION COMPLETE")

    print("=" * 60)

    print(
        "Evaluated snapshots:",
        len(history)
    )

    print(
        "Converged fits:",
        valid_fits
    )

    print(
        "Raw centroid mean error (mm):",
        raw_metrics["mean_mm"]
    )

    print(
        "2D fitting mean error (mm):",
        existing_metrics["mean_mm"]
    )

    print(
        "3D fitting mean error (mm):",
        new_metrics["mean_mm"]
    )

    print(
        "3D fitting median error (mm):",
        new_metrics["median_mm"]
    )

    print(
        "3D fitting maximum error (mm):",
        new_metrics["max_mm"]
    )

    print(
        "Improvement over 2D (%):",
        improvement
    )

    print(
        "Mean tilt error (degrees):",
        tilt_errors.mean()
    )

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output, "w") as file:

        json.dump(
            results,
            file,
            indent=2
        )

    print("Results saved:", output)


if __name__ == "__main__":

    main()
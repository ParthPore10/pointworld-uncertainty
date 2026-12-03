
import json
from pathlib import Path

import torch
import numpy as np
import argparse
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs/zero_shots"


MOVEMENT_THRESHOLD = 0.005


def load_predictions(prediction_path):
    """Load predictions and aligned ground truth."""

    data = torch.load(
        prediction_path,
        map_location="cpu",
        weights_only=False
    )

    print("Sample ID:", data["sample_id"])
    print("Source domain:", data["source_domain"])
    print("Normalization domain:", data["normalization_domain"])

    return data


def compute_metrics(errors, mask):
    """Calculate masked Euclidean error metrics in meters."""

    values = errors[mask]

    if values.numel() == 0:
        return None

    return {
        "count": int(values.numel()),
        "mean_error_m": float(values.mean()),
        "rmse_m": float(
            torch.sqrt((values ** 2).mean())
        ),
        "median_error_m": float(values.median()),
        "p95_error_m": float(
            torch.quantile(values, 0.95)
        ),
        "max_error_m": float(values.max())
    }


def print_metrics(name, metrics):
    """Display metrics in millimeters."""

    print(f"\n{name}")
    print("-" * 60)

    if metrics is None:

        print("No valid points.")
        return

    print("Point-time observations:", metrics["count"])

    print(
        f"Mean error: "
        f"{metrics['mean_error_m'] * 1000:.4f} mm"
    )

    print(
        f"RMSE: "
        f"{metrics['rmse_m'] * 1000:.4f} mm"
    )

    print(
        f"Median error: "
        f"{metrics['median_error_m'] * 1000:.4f} mm"
    )

    print(
        f"95th percentile: "
        f"{metrics['p95_error_m'] * 1000:.4f} mm"
    )

    print(
        f"Maximum error: "
        f"{metrics['max_error_m'] * 1000:.4f} mm"
    )


def evaluate_uncertainty(data, errors, valid):
    """Measure association between uncertainty and error."""

    log_var = data["log_var"][:, 1:, :, 0]

    uncertainty = log_var.clamp(
        min=np.log(1e-6),
        max=np.log(100.0)
    ).exp()

    uncertainty_values = uncertainty[valid].numpy()

    error_values = errors[valid].numpy()

    if (
        len(error_values) < 2
        or np.std(uncertainty_values) == 0
        or np.std(error_values) == 0
    ):
        return None

    correlation, _ = spearmanr(
        uncertainty_values,
        error_values
    )

    if not np.isfinite(correlation):
        return None

    print("\nUNCERTAINTY ANALYSIS")
    print("-" * 60)

    print(
        f"Spearman correlation: "
        f"{correlation:.6f}"
    )

    return {
        "spearman_correlation": float(correlation),
        "mean_normalized_variance": float(
            uncertainty_values.mean()
        )
    }


def evaluate(data):
    """Evaluate future scene predictions."""

    prediction = data["predicted_scene_flows"]

    gt = data["gt_scene_flows"]

    exists = data["scene_exists"].bool()

    depth_valid = (
        data["scene_depth_valid_mask"].bool()
    )

    visibility = data["scene_visibility"].bool()

    assert prediction.shape == gt.shape

    assert torch.isfinite(prediction).all()
    assert torch.isfinite(gt).all()

    # Exclude the observed initial frame.
    pred_future = prediction[:, 1:]

    gt_future = gt[:, 1:]

    valid = (
        exists[:, 1:]
        & depth_valid[:, 1:]
    )

    # PointWorld prediction errors.
    errors = torch.linalg.vector_norm(
        pred_future - gt_future,
        dim=-1
    )

    # Persistence baseline:
    # every point remains at its initial position.
    persistence = gt[:, 0:1].expand_as(gt_future)

    baseline_errors = torch.linalg.vector_norm(
        persistence - gt_future,
        dim=-1
    )

    # Determine moving points using GT displacement
    # relative to the initial observation.
    movement = torch.linalg.vector_norm(
        gt_future - gt[:, 0:1],
        dim=-1
    )

    valid_movement = movement.masked_fill(
        ~valid,
        0.0
    )

    moved_points = (
        valid_movement.amax(dim=1)
        > MOVEMENT_THRESHOLD
    )

    moved_mask = moved_points.unsqueeze(1).expand_as(valid)

    moving = valid & moved_mask

    static = valid & ~moved_mask

    visible = valid & visibility[:, 1:]

    non_visible = valid & ~visibility[:, 1:]

    masks = {
        "overall": valid,
        "moving": moving,
        "static": static,
        "visible": visible,
        "non_visible": non_visible
    }

    results = {
        "sample_id": data["sample_id"],
        "source_domain": data["source_domain"],
        "normalization_domain": data["normalization_domain"],
        "movement_threshold_m": MOVEMENT_THRESHOLD,
        "scene_points": int(gt.shape[2]),
        "moving_points": int(moved_points.sum()),
        "prediction_steps": int(gt_future.shape[1]),
        "pointworld": {},
        "persistence_baseline": {}
    }

    print("\nSCENE ANALYSIS")
    print("-" * 60)

    print("Scene points:", gt.shape[2])

    print(
        "Moving points:",
        moved_points.sum().item()
    )

    print(
        "Maximum GT displacement:",
        movement.max().item() * 1000,
        "mm"
    )

    for name, mask in masks.items():

        model_metrics = compute_metrics(
            errors,
            mask
        )

        baseline_metrics = compute_metrics(
            baseline_errors,
            mask
        )

        results["pointworld"][name] = (
            model_metrics
        )

        results["persistence_baseline"][name] = (
            baseline_metrics
        )

        print_metrics(
            f"POINTWORLD — {name.upper()}",
            model_metrics
        )

        print_metrics(
            f"PERSISTENCE — {name.upper()}",
            baseline_metrics
        )

    # Endpoint prediction accuracy.
    results["pointworld"]["endpoint"] = (
        compute_metrics(
            errors[:, -1],
            valid[:, -1]
        )
    )

    results["persistence_baseline"]["endpoint"] = (
        compute_metrics(
            baseline_errors[:, -1],
            valid[:, -1]
        )
    )

    results["pointworld"]["moving_endpoint"] = (
        compute_metrics(
            errors[:, -1],
            moving[:, -1]
        )
    )

    results["persistence_baseline"]["moving_endpoint"] = (
        compute_metrics(
            baseline_errors[:, -1],
            moving[:, -1]
        )
    )

    print_metrics(
        "FINAL DISPLACEMENT ERROR",
        results["pointworld"]["endpoint"]
    )

    print_metrics(
        "MOVING-POINT FINAL DISPLACEMENT ERROR",
        results["pointworld"]["moving_endpoint"]
    )

    # Measure error at each prediction timestep.
    per_step = []

    print("\nPER-STEP ERROR")
    print("-" * 60)

    print(
        f"{'Step':>5}"
        f"{'PointWorld (mm)':>20}"
        f"{'Persistence (mm)':>20}"
    )

    for t in range(errors.shape[1]):

        step_valid = valid[:, t]

        if not step_valid.any():
            continue

        model_error = float(
            errors[:, t][step_valid].mean()
        )

        baseline_error = float(
            baseline_errors[:, t][step_valid].mean()
        )

        per_step.append({
            "step": t + 1,
            "pointworld_error_m": model_error,
            "persistence_error_m": baseline_error
        })

        print(
            f"{t + 1:5d}"
            f"{model_error * 1000:20.4f}"
            f"{baseline_error * 1000:20.4f}"
        )

    results["per_step"] = per_step

    results["uncertainty"] = evaluate_uncertainty(
        data,
        errors,
        valid
    )

    return results


def compare_baseline(results):
    """Compare PointWorld with stationary-scene prediction."""

    print("\nBASELINE COMPARISON")
    print("-" * 60)

    for name in ["overall", "moving", "endpoint"]:

        model = results["pointworld"][name]

        baseline = results["persistence_baseline"][name]

        if model is None or baseline is None:
            continue

        model_error = model["mean_error_m"]

        baseline_error = baseline["mean_error_m"]

        print(f"\n{name.upper()}")

        print(
            f"PointWorld: "
            f"{model_error * 1000:.4f} mm"
        )

        print(
            f"Persistence: "
            f"{baseline_error * 1000:.4f} mm"
        )

        if baseline_error > 1e-12:

            improvement = (
                1 - model_error / baseline_error
            ) * 100

            print(
                f"Error reduction: "
                f"{improvement:.2f}%"
            )

        else:
            print("Baseline error is approximately zero.")

        if model_error < baseline_error:

            print("Winner: PointWorld")

        elif model_error > baseline_error:

            print("Winner: Persistence")

        else:

            print("Winner: Tie")


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate PointWorld predictions"
    )

    parser.add_argument(
        "--start-frame",
        type=int,
        default=30
    )

    cli_args = parser.parse_args()

    start_frame = cli_args.start_frame

    if start_frame < 0:
        parser.error("--start-frame must be non-negative")

    prediction_path = (
        OUTPUT_DIR
        / f"predictions_{start_frame:04d}_workspace.pt"
    )

    if not prediction_path.is_file():
        raise FileNotFoundError(
            f"Predictions not found: {prediction_path}"
        )

    data = load_predictions(prediction_path)

    print("Start frame:", start_frame)

    results = evaluate(data)

    results["start_frame"] = start_frame
    results["workspace_crop"] = True

    compare_baseline(results)

    output_path = (
        OUTPUT_DIR
        / f"evaluation_{start_frame:04d}_workspace.json"
    )

    with output_path.open("w") as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\nSaved evaluation:", output_path)

    print("\nZERO-SHOT EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
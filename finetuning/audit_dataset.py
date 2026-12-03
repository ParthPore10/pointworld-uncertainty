import json
import argparse
from pathlib import Path
from collections import Counter

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

SPLIT_DIR = ROOT / "outputs/finetuning/splits"

OUTPUT_DIR = ROOT / "outputs/diagnostics"

SPLITS = ["train", "val", "test"]

MOTION_THRESHOLD = 0.005  # 5 mm


def load_manifests():

    manifests = {}

    for split in SPLITS:

        path = SPLIT_DIR / f"{split}_samples.json"

        with open(path, "r") as file:

            manifests[split] = json.load(file)

    return manifests


def validate_split_isolation(manifests):

    seen = set()

    for split, samples in manifests.items():

        demos = {
            (s["task_id"], s["demo_id"])
            for s in samples
        }

        assert seen.isdisjoint(demos), (
            f"Data leakage detected in {split}"
        )

        seen.update(demos)

    print("Split isolation: PASSED")


def audit_split(samples, split):

    missing = []
    invalid = []

    total_points = 0
    moving_points = 0
    static_windows = 0
    total_bytes = 0

    displacements = []

    task_counts = Counter()

    valid_samples = 0

    for index, sample in enumerate(samples):

        path = ROOT / sample["sample_path"]

        if not path.is_file():

            missing.append(str(path))
            continue

        try:

            sample_points = 0
            sample_moving = 0
            max_displacement = 0.0

            with np.load(path, allow_pickle=False) as data:

                assert str(data["__key__"].item()) == (
                    sample["sample_id"]
                )

                assert np.array_equal(
                    data["frame_indices"],
                    sample["frame_indices"]
                )

                for camera in range(2):

                    flows = data[
                        f"camera_{camera}_scene_flows"
                    ]

                    assert flows.ndim == 3
                    assert flows.shape[0] == 11
                    assert flows.shape[1] > 0
                    assert flows.shape[-1] == 3

                    assert np.isfinite(flows).all()

                    displacement = np.linalg.norm(
                        flows - flows[0:1],
                        axis=-1
                    ).max(axis=0)

                    sample_points += len(displacement)

                    sample_moving += int(
                        (displacement > MOTION_THRESHOLD).sum()
                    )

                    max_displacement = max(
                        max_displacement,
                        float(displacement.max())
                    )

            total_points += sample_points
            moving_points += sample_moving

            if sample_moving == 0:

                static_windows += 1

            displacements.append(max_displacement)

            total_bytes += path.stat().st_size

            task_counts[sample["task_id"]] += 1

            valid_samples += 1

        except Exception as error:

            invalid.append({
                "path": str(path),
                "error": str(error)
            })

        if (index + 1) % 100 == 0:

            print(
                f"{split}: {index + 1}/{len(samples)} checked",
                flush=True
            )

    report = {
        "split": split,
        "expected_samples": len(samples),
        "valid_samples": valid_samples,
        "missing_samples": len(missing),
        "invalid_samples": len(invalid),

        "completion_percent": (
            100 * valid_samples / len(samples)
        ),

        "total_scene_points": total_points,

        "moving_points": moving_points,

        "moving_point_percent": (
            100 * moving_points / max(total_points, 1)
        ),

        "static_windows": static_windows,

        "static_window_percent": (
            100 * static_windows / max(valid_samples, 1)
        ),

        "mean_max_displacement_mm": (
            float(np.mean(displacements) * 1000)
            if displacements else None
        ),

        "storage_gb": total_bytes / 1e9,

        "samples_per_task": dict(task_counts),

        "missing_files": missing,

        "invalid_files": invalid
    }

    print(f"\n{split.upper()} AUDIT")
    print("-" * 60)

    for key, value in report.items():

        if key not in ["missing_files", "invalid_files"]:

            print(f"{key:35s}: {value}")

    return report


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["train", "val", "test", "all"],
        default="train"
    )

    parser.add_argument(
        "--partial",
        action="store_true"
    )

    args = parser.parse_args()

    manifests = load_manifests()

    validate_split_isolation(manifests)

    selected_splits = (
        SPLITS if args.split == "all"
        else [args.split]
    )

    reports = {}

    for split in selected_splits:

        reports[split] = audit_split(
            manifests[split],
            split
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR
        / f"dataset_audit_{args.split}.json"
    )

    with open(output_path, "w") as file:

        json.dump(reports, file, indent=4)

    print("\nSaved:", output_path)

    invalid = sum(
        r["invalid_samples"]
        for r in reports.values()
    )

    missing = sum(
        r["missing_samples"]
        for r in reports.values()
    )

    if invalid > 0:

        raise RuntimeError("Invalid samples detected")

    if missing > 0 and not args.partial:

        raise RuntimeError("Dataset incomplete")

    print(
        "\nPARTIAL AUDIT COMPLETED"
        if args.partial
        else "\nDATASET AUDIT PASSED"
    )


if __name__ == "__main__":
    main()
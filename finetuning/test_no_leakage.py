import sys
import copy

from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "zero_shots"))
sys.path.insert(0, str(ROOT / "finetuning"))


from prepare_sample import (
    load_configuration,
    load_sample,
    sample_robot_points,
    fuse_cameras,
    preprocess
)

from workspace import crop_workspace

from libero_dataset import load_split_manifest


def main():

    args = load_configuration()

    manifest = load_split_manifest("train")

    sample_path = next(
        ROOT / entry["sample_path"]
        for entry in manifest
        if (ROOT / entry["sample_path"]).is_file()
    )

    print("Testing sample:", sample_path)

    sample = load_sample(sample_path)

    sample = sample_robot_points(
        sample,
        args.max_robot_points
    )

    sample = fuse_cameras(sample)

    sample = crop_workspace(sample)

    original = copy.deepcopy(sample)

    modified = copy.deepcopy(sample)

    # Deliberately move future scene points outside
    # the native spatial bounds.
    modified["scene_flows"][1:, :, 0] += 10.0

    # Modify future normals and colors.
    modified["scene_normals"][1:] *= -1

    modified["scene_colors"][1:] = 0

    # Confirm initial observation is unchanged.
    np.testing.assert_array_equal(
        original["scene_flows"][0],
        modified["scene_flows"][0]
    )

    np.testing.assert_array_equal(
        original["robot_flows"],
        modified["robot_flows"]
    )

    print("\nPREPROCESSING ORIGINAL SAMPLE")

    prepared_original = preprocess(
        original,
        args
    )

    print("\nPREPROCESSING MODIFIED SAMPLE")

    prepared_modified = preprocess(
        modified,
        args
    )

    input_keys = [
        "scene_flows",
        "scene_features",
        "scene_colors",
        "scene_normals",
        "scene_context_mask",
        "robot_flows",
        "robot_features",
        "__shift_amount__"
    ]

    input_keys.extend(
        key for key in prepared_original
        if key.startswith("cam")
    )

    print("\nFUTURE INFORMATION LEAKAGE TEST")

    print("=" * 60)

    for key in input_keys:

        first = prepared_original[key]

        second = prepared_modified[key]

        assert first.shape == second.shape, (
            f"Shape mismatch: {key}"
        )

        torch.testing.assert_close(
            torch.as_tensor(first),
            torch.as_tensor(second),
            rtol=0,
            atol=1e-6
        )

        print(f"{key:35s}: PASSED")

    # Future ground truth must remain different.
    assert not torch.allclose(
        prepared_original["gt_scene_flows"],
        prepared_modified["gt_scene_flows"]
    )

    print(
        "Ground-truth targets: "
        "DIFFERENT AS EXPECTED"
    )

    print("\n" + "=" * 60)

    print("NO FUTURE INFORMATION LEAKAGE DETECTED")
    print("TEST PASSED")


if __name__ == "__main__":
    main()
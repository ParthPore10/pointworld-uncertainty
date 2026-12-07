"""Action-conditioned PointWorld predictions for Isaac Sim."""

import sys
import time
import copy
import json

from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from model_loader import IsaacPointWorldModel

from predict import (
    load_observation,
    prepare_observation,
    to_numpy
)

from planning.actions import (
    build_robot_trajectory,
    ACTION_DIRECTIONS
)


INPUT_PATH = (
    ROOT / "outputs/isaac/observation_0000.npz"
)

OUTPUT_DIR = (
    ROOT / "outputs/isaac/candidates"
)


HORIZON = 10

STEP_SIZE = 0.005

MOTION_STEPS = 5

ACTION_SCALE = 0.5


CANDIDATES = [
    "hold",
    "forward",
    "backward",
    "left",
    "right",
    "up",
    "down"
]


def construct_candidate(observation, action):
    """Build a candidate without changing observed scene data."""

    sample = copy.deepcopy(observation)

    prefix = [action] * MOTION_STEPS

    trajectory, endpoint = build_robot_trajectory(

        initial_points=sample[
            "robot_flows"
        ][0],

        initial_normals=sample[
            "robot_normals"
        ][0],

        initial_colors=sample[
            "robot_colors"
        ][0],

        initial_pose=sample[
            "right_gripper_pose"
        ][0],

        initial_opening=sample[
            "right_gripper_open"
        ][0].item(),

        prefix=prefix,

        step_size=STEP_SIZE,

        horizon=HORIZON,

        controller_aware=False,

        action_scale=ACTION_SCALE
    )

    sample.update(trajectory)

    sample["__key__"] = (
        f"isaac_candidate_{action}"
    )

    # Verify that the candidate does not alter
    # the initial robot observation.

    assert np.allclose(
        sample["robot_flows"][0],
        observation["robot_flows"][0]
    )

    assert np.array_equal(
        sample["camera_0_scene_flows"],
        observation["camera_0_scene_flows"]
    )

    actual_delta = (
        sample["right_gripper_pose"][endpoint, :3]
        - sample["right_gripper_pose"][0, :3]
    )

    expected_delta = (
        np.asarray(
            ACTION_DIRECTIONS[action],
            dtype=np.float32
        )
        * STEP_SIZE
        * MOTION_STEPS
    )

    assert np.allclose(
        actual_delta,
        expected_delta,
        atol=1e-6
    )

    print("\nCANDIDATE TRAJECTORY")
    print("Action:", action)
    print("Endpoint:", endpoint)
    print("Robot displacement (mm):", actual_delta * 1000)

    return sample, endpoint


def summarize_prediction(
    action,
    outputs,
    inputs,
    shift,
    endpoint,
    latency
):

    predicted = to_numpy(
        outputs["scene_flows"]
    )

    initial = to_numpy(
        inputs["scene_flows"]
    )[:, 0:1]

    robot = to_numpy(
        inputs["robot_flows"]
    )

    confidence = to_numpy(
        outputs["confidence"]
    )

    log_var = to_numpy(
        outputs["log_var"]
    )

    assert predicted.shape == (
        to_numpy(inputs["scene_flows"]).shape
    )

    assert np.isfinite(predicted).all()

    exists = to_numpy(
        inputs["scene_exists"]
    ).astype(bool)

    displacement = np.linalg.norm(
        predicted - initial,
        axis=-1
    )

    future_mask = exists[:, 1:]

    future_motion = displacement[:, 1:][
        future_mask
    ]

    endpoint_motion = displacement[
        :, endpoint
    ][exists[:, endpoint]]

    final_motion = displacement[
        :, -1
    ][exists[:, -1]]

    future_confidence = confidence[:, 1:][
        future_mask
    ]

    future_log_var = log_var[
        :, 1:, :, 0
    ][future_mask]

    summary = {

        "action": action,

        "endpoint": endpoint,

        "latency_seconds": float(latency),

        "scene_points": int(
            exists[:, 0].sum()
        ),

        "mean_displacement_mm": float(
            future_motion.mean() * 1000
        ),

        "max_displacement_mm": float(
            future_motion.max() * 1000
        ),

        "endpoint_mean_displacement_mm": float(
            endpoint_motion.mean() * 1000
        ),

        "final_mean_displacement_mm": float(
            final_motion.mean() * 1000
        ),

        "moving_point_fraction": float(
            np.mean(final_motion > 0.005)
        ),

        "mean_confidence": float(
            future_confidence.mean()
        ),

        "mean_log_variance": float(
            future_log_var.mean()
        )
    }

    output_path = (
        OUTPUT_DIR / f"{action}.npz"
    )

    np.savez_compressed(

        output_path,

        predicted_scene_flows=predicted,

        input_scene_flows=to_numpy(
            inputs["scene_flows"]
        ),

        robot_flows=robot,

        scene_exists=exists,

        confidence=confidence,

        log_var=log_var,

        coordinate_shift=shift,

        endpoint=np.int32(endpoint),

        scene_colors=to_numpy(
            inputs["scene_colors"]
        )
    )

    print("\nPREDICTION SUMMARY")
    print("-" * 60)

    for key, value in summary.items():

        print(f"{key:35s}: {value}")

    print("Saved:", output_path)

    return summary


def compare_with_hold():

    hold_path = OUTPUT_DIR / "hold.npz"

    with np.load(
        hold_path,
        allow_pickle=False
    ) as data:

        hold_prediction = data[
            "predicted_scene_flows"
        ].copy()

        hold_scene = data[
            "input_scene_flows"
        ][:, 0].copy()

        hold_shift = data[
            "coordinate_shift"
        ].copy()

        hold_exists = data[
            "scene_exists"
        ].copy()

    comparisons = {}

    print("\nACTION CONDITIONING ANALYSIS")
    print("=" * 60)

    for action in CANDIDATES:

        if action == "hold":
            continue

        path = OUTPUT_DIR / f"{action}.npz"

        with np.load(
            path,
            allow_pickle=False
        ) as data:

            prediction = data[
                "predicted_scene_flows"
            ]

            initial = data[
                "input_scene_flows"
            ][:, 0]

            shift = data[
                "coordinate_shift"
            ]

            exists = data[
                "scene_exists"
            ]

            # Only compare corresponding points
            # in the same coordinate frame.

            compatible = (

                initial.shape == hold_scene.shape

                and np.allclose(
                    initial,
                    hold_scene,
                    atol=1e-6
                )

                and np.allclose(
                    shift,
                    hold_shift,
                    atol=1e-6
                )

                and np.array_equal(
                    exists,
                    hold_exists
                )
            )

            if not compatible:

                print(
                    action,
                    ": Point correspondence differs. "
                    "Direct comparison skipped."
                )

                comparisons[action] = {
                    "comparable": False
                }

                continue

            difference = np.linalg.norm(

                prediction[:, 1:]
                - hold_prediction[:, 1:],

                axis=-1
            )

            difference = difference[
                exists[:, 1:]
            ]

            mean_difference = (
                float(difference.mean()) * 1000
            )

            max_difference = (
                float(difference.max()) * 1000
            )

            comparisons[action] = {

                "comparable": True,

                "mean_difference_from_hold_mm":
                    mean_difference,

                "max_difference_from_hold_mm":
                    max_difference
            }

            print(
                f"{action:12s} | "
                f"Mean difference: "
                f"{mean_difference:.6f} mm | "
                f"Max difference: "
                f"{max_difference:.6f} mm"
            )

    return comparisons


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ==========================================
    # LOAD MODEL ONCE
    # ==========================================

    pointworld = IsaacPointWorldModel()

    pointworld.setup()

    observation = load_observation(
        INPUT_PATH
    )

    summaries = []

    # ==========================================
    # EVALUATE CANDIDATE ACTIONS
    # ==========================================

    for index, action in enumerate(
        CANDIDATES,
        start=1
    ):

        print("\n" + "=" * 60)

        print(
            f"CANDIDATE {index}/{len(CANDIDATES)} "
            f"| {action.upper()}"
        )

        print("=" * 60)

        sample, endpoint = construct_candidate(
            observation,
            action
        )

        inputs, shift = prepare_observation(
            sample,
            pointworld.args
        )

        torch.cuda.synchronize()

        start = time.perf_counter()

        outputs = pointworld.predict(
            inputs
        )

        torch.cuda.synchronize()

        latency = (
            time.perf_counter() - start
        )

        summary = summarize_prediction(

            action=action,

            outputs=outputs,

            inputs=inputs,

            shift=shift,

            endpoint=endpoint,

            latency=latency
        )

        summaries.append(summary)

        del outputs
        del inputs
        del sample

    # ==========================================
    # COMPARE ACTION-CONDITIONED PREDICTIONS
    # ==========================================

    comparisons = compare_with_hold()

    print("\nFINAL CANDIDATE COMPARISON")
    print("=" * 90)

    print(
        f"{'Action':12s}"
        f"{'Mean (mm)':>15s}"
        f"{'Max (mm)':>15s}"
        f"{'Confidence':>15s}"
        f"{'Latency (s)':>15s}"
    )

    for result in summaries:

        print(

            f"{result['action']:12s}"

            f"{result['mean_displacement_mm']:15.5f}"

            f"{result['max_displacement_mm']:15.5f}"

            f"{result['mean_confidence']:15.5f}"

            f"{result['latency_seconds']:15.5f}"
        )

    warmed_latencies = [
        item["latency_seconds"]
        for item in summaries[1:]
    ]

    print(
        "\nMean warmed inference latency (s):",
        np.mean(warmed_latencies)
    )

    result = {

        "step_size_m": STEP_SIZE,

        "motion_steps": MOTION_STEPS,

        "prediction_horizon": HORIZON,

        "controller_aware": False,

        "candidates": summaries,

        "hold_comparisons": comparisons
    }

    summary_path = (
        OUTPUT_DIR / "summary.json"
    )

    with open(summary_path, "w") as file:

        json.dump(
            result,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nResults saved:", summary_path)

    print(
        "\nCANDIDATE PREDICTION TEST: PASSED"
    )


if __name__ == "__main__":

    main()
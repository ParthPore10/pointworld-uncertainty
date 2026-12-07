"""Run fine-tuned PointWorld inference on Isaac observations."""

import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "zero_shots"))

from model_loader import IsaacPointWorldModel

from prepare_sample import (
    sample_robot_points,
    preprocess,
    validate_sample
)

from workspace import crop_workspace

from dataset_components.cameras import sample_cameras
from dataset_components.collate import custom_collate_fn


INPUT_PATH = (
    ROOT
    / "outputs/isaac/observation_0000.npz"
)

OUTPUT_PATH = (
    ROOT
    / "outputs/isaac/prediction_0000.npz"
)


WORKSPACE_MIN = np.array(
    [-0.2, -0.6, -0.02],
    dtype=np.float32
)

WORKSPACE_MAX = np.array(
    [1.0, 0.6, 1.2],
    dtype=np.float32
)


def load_observation(path):

    if not path.is_file():

        raise FileNotFoundError(path)

    with np.load(
        path,
        allow_pickle=False
    ) as data:

        sample = {
            key: data[key].copy()
            for key in data.files
        }

    sample["__key__"] = str(
        sample["__key__"].item()
    )

    sample["__domain__"] = str(
        sample["__domain__"].item()
    )

    print("\nISAAC OBSERVATION LOADED")
    print("=" * 60)

    print("Sample:", sample["__key__"])

    print(
        "Raw scene points:",
        sample["camera_0_scene_flows"].shape
    )

    print(
        "Raw robot points:",
        sample["robot_flows"].shape
    )

    return sample


def prepare_observation(sample, args):

    print("\nPREPARING ISAAC OBSERVATION")
    print("=" * 60)

    # ==========================================
    # ROBOT SAMPLING
    # ==========================================

    sample = sample_robot_points(
        sample,
        args.max_robot_points
    )

    # ==========================================
    # SINGLE CAMERA FUSION
    # ==========================================

    sample = sample_cameras(
        sample,
        min_num_cameras=1,
        max_num_cameras=1,
        deterministic=True,
        seed=42
    )

    print(
        "Fused scene:",
        sample["scene_flows"].shape
    )

    # ==========================================
    # WORKSPACE CROPPING
    # ==========================================

    sample = crop_workspace(
        sample,
        bounds_min=WORKSPACE_MIN,
        bounds_max=WORKSPACE_MAX
    )

    # ==========================================
    # NATIVE POINTWORLD PREPROCESSING
    # ==========================================

    prepared = preprocess(
        sample,
        args
    )

    validate_sample(
        prepared,
        args
    )

    # Recover the coordinate shift so that
    # predictions can be returned to world space.

    shift = prepared.get(
        "__shift_amount__"
    )

    if shift is None:

        raise RuntimeError(
            "Preprocessing did not provide "
            "__shift_amount__."
        )

    if isinstance(shift, torch.Tensor):

        shift = shift.detach().cpu().numpy()

    shift = np.asarray(
        shift,
        dtype=np.float32
    ).reshape(3)

    # Use the normalization domain from
    # our fine-tuned checkpoint.

    prepared["__domain__"] = "droid"

    batch = custom_collate_fn(
        [prepared],
        args=args
    )

    # ==========================================
    # FILTER MODEL INPUTS
    # ==========================================

    allowed_keys = {
        "scene_flows",
        "scene_features",
        "scene_exists",
        "scene_context_mask",
        "scene_colors",
        "scene_normals",
        "robot_flows",
        "robot_features",
        "robot_exists",
        "__domain__",
        "__key__"
    }

    model_inputs = {

        key: value

        for key, value in batch.items()

        if (
            key in allowed_keys
            or key.startswith("cam")
        )
    }

    print("\nMODEL INPUT BATCH")
    print("=" * 60)

    for key, value in model_inputs.items():

        if isinstance(value, torch.Tensor):

            print(
                f"{key:35s}",
                tuple(value.shape),
                value.dtype
            )

        else:

            print(
                f"{key:35s}",
                type(value).__name__
            )

    assert (
        model_inputs["scene_flows"].shape[0]
        == 1
    )

    assert (
        model_inputs["scene_flows"].shape[1]
        == 11
    )

    assert (
        model_inputs["robot_flows"].shape[1]
        == 11
    )

    return model_inputs, shift


def to_numpy(value):

    if isinstance(value, torch.Tensor):

        return (
            value.detach()
            .float()
            .cpu()
            .numpy()
        )

    return np.asarray(value)


def evaluate_prediction(outputs, inputs):

    print("\nPOINTWORLD MODEL OUTPUTS")
    print("=" * 60)

    for key, value in outputs.items():

        if isinstance(value, torch.Tensor):

            print(
                f"{key:35s}",
                tuple(value.shape),
                value.dtype
            )

    predicted = to_numpy(
        outputs["scene_flows"]
    )

    initial = to_numpy(
        inputs["scene_flows"]
    )[:, 0:1]

    displacement = np.linalg.norm(
        predicted - initial,
        axis=-1
    )

    future_displacement = displacement[:, 1:]

    print("\nPREDICTED SCENE MOTION")
    print("=" * 60)

    print(
        "Predicted trajectory shape:",
        predicted.shape
    )

    print(
        "Mean displacement (mm):",
        future_displacement.mean() * 1000
    )

    print(
        "Maximum displacement (mm):",
        future_displacement.max() * 1000
    )

    print(
        "Final mean displacement (mm):",
        displacement[:, -1].mean() * 1000
    )

    print("\nPER-STEP PREDICTION")

    for step in range(
        1, predicted.shape[1]
    ):

        print(
            f"Step {step:02d} | "
            f"Mean displacement: "
            f"{displacement[:, step].mean() * 1000:.4f} mm"
        )

    if "confidence" in outputs:

        confidence = to_numpy(
            outputs["confidence"]
        )

        print("\nPREDICTIVE CONFIDENCE")

        print("Minimum:", confidence.min())
        print("Maximum:", confidence.max())
        print("Mean:", confidence.mean())

    if "log_var" in outputs:

        log_var = to_numpy(
            outputs["log_var"]
        )

        print("\nPREDICTIVE LOG VARIANCE")

        print("Minimum:", log_var.min())
        print("Maximum:", log_var.max())
        print("Mean:", log_var.mean())

    assert predicted.shape == (
        to_numpy(inputs["scene_flows"]).shape
    )

    assert np.isfinite(predicted).all()

    return predicted


def save_prediction(
    outputs,
    inputs,
    predicted,
    shift
):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results = {

        "predicted_scene_flows":
            predicted,

        "input_scene_flows":
            to_numpy(inputs["scene_flows"]),

        "robot_flows":
            to_numpy(inputs["robot_flows"]),

        "coordinate_shift":
            shift
    }

    for key in [
        "scene_relative",
        "confidence",
        "log_var"
    ]:

        if key in outputs:

            results[key] = to_numpy(
                outputs[key]
            )

    if "scene_colors" in inputs:

        results["scene_colors"] = to_numpy(
            inputs["scene_colors"]
        )

    np.savez_compressed(
        OUTPUT_PATH,
        **results
    )

    print("\nPREDICTION SAVED")

    print(OUTPUT_PATH)


def main():

    # ==========================================
    # INITIALIZE FINE-TUNED POINTWORLD
    # ==========================================

    pointworld = IsaacPointWorldModel()

    pointworld.setup()

    # ==========================================
    # LOAD ISAAC OBSERVATION
    # ==========================================

    sample = load_observation(
        INPUT_PATH
    )

    inputs, shift = prepare_observation(
        sample,
        pointworld.args
    )

    # ==========================================
    # ACTUAL GPU INFERENCE
    # ==========================================

    print("\nRUNNING POINTWORLD INFERENCE")
    print("=" * 60)

    torch.cuda.reset_peak_memory_stats()

    torch.cuda.synchronize()

    start = time.perf_counter()

    outputs = pointworld.predict(
        inputs
    )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    print(
        "Inference latency (seconds):",
        elapsed
    )

    print(
        "Peak GPU memory (GiB):",
        torch.cuda.max_memory_allocated()
        / (1024 ** 3)
    )

    # ==========================================
    # VALIDATE AND SAVE
    # ==========================================

    predicted = evaluate_prediction(
        outputs,
        inputs
    )

    save_prediction(
        outputs,
        inputs,
        predicted,
        shift
    )

    print("\n" + "=" * 60)

    print(
        "ISAAC -> POINTWORLD INFERENCE: PASSED"
    )

    print("=" * 60)


if __name__ == "__main__":

    main()
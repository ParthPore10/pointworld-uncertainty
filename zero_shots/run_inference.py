
import os
import sys
import json
import time
import copy
import random
import argparse
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from arguments import parse_args

from pointworld.base import BaseModel

from dataset_components.collate import custom_collate_fn

from pointworld.checkpoint_contract import (
    read_checkpoint_contract,
    apply_model_contract_to_args,
    train_domains_from_data_contract
)


CHECKPOINT_PATH = (
    ROOT
    / "pretrained_checkpoints/small-droid/model-best.pt"
)


OUTPUT_DIR = ROOT / "outputs/zero_shots"

DEVICE = torch.device("cuda:0")

SOURCE_DOMAIN = "libero"
NORMALIZATION_DOMAIN = "droid"

SEED = 42


def setup_environment():
    """Configure the single-GPU inference environment."""

    random.seed(SEED)
    np.random.seed(SEED)

    torch.manual_seed(SEED)

    assert torch.cuda.is_available(), (
        "CUDA is not available"
    )

    torch.cuda.set_device(DEVICE)
    torch.cuda.manual_seed_all(SEED)

    print("\nRUNTIME ENVIRONMENT")
    print("-" * 60)

    print("Python:", sys.executable)
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(DEVICE))


def load_checkpoint(checkpoint_path=None):
    """Restore pretrained or fine-tuned model configuration."""

    print("\nLOADING CHECKPOINT")
    print("-" * 60)

    checkpoint_path = (
        Path(checkpoint_path).resolve()
        if checkpoint_path is not None
        else CHECKPOINT_PATH
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    print("Checkpoint:", checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    model_contract, data_contract = (
        read_checkpoint_contract(
            checkpoint,
            context="zero-shot inference"
        )
    )

    # Preserve saved training configuration while
    # supplying defaults introduced by the release.
    args = parse_args(skip_command_line=True)

    for key, value in vars(checkpoint["args"]).items():
        setattr(args, key, value)

    apply_model_contract_to_args(
        args,
        model_contract,
        context="zero-shot inference",
        explicit_cli_dests=set()
    )

    args.domains = train_domains_from_data_contract(
        data_contract,
        context="zero-shot inference"
    )

    # Runtime overrides only.
    args.device = str(DEVICE)
    args.distributed = False
    args.rank = 0

    args.batch_size = 1
    args.update_norm_stats = False
    args.disable_compile = True
    args.deterministic_data = True
    args.seed = SEED
    args.amp = False

    args.norm_stats_path = str(
        ROOT / args.norm_stats_path
    )

    assert NORMALIZATION_DOMAIN in args.domains

    print("Model size:", args.ptv3_size)
    print("Predictor dimension:", args.predictor_dim)
    print("Domains:", args.domains)
    print("Normalization:", args.norm_stats_path)
    print("Distributed:", args.distributed)

    return checkpoint, args


def load_sample(sample_path):
    """Load the validated PointWorld sample."""

    sample = torch.load(
        sample_path,
        map_location="cpu",
        weights_only=False
    )

    assert sample["__domain__"] == SOURCE_DOMAIN

    print("\nLOADED SAMPLE")
    print("-" * 60)

    print("Sample ID:", sample["__key__"])

    print(
        "Scene flows:",
        tuple(sample["scene_flows"].shape)
    )

    print(
        "Robot flows:",
        tuple(sample["robot_flows"].shape)
    )

    return sample


def get_data_info(sample):
    """Derive model feature dimensions from the sample."""

    data_info_dict = {
        "scene_features_dim":
            sample["scene_features"].shape[-1],

        "robot_features_dim":
            sample["robot_features"].shape[-1]
    }

    print("\nDATA INFORMATION")
    print(data_info_dict)

    assert data_info_dict["scene_features_dim"] == 31
    assert data_info_dict["robot_features_dim"] == 16

    return data_info_dict


def initialize_model(checkpoint, args, sample):
    """Initialize and strictly restore pretrained weights."""

    print("\nINITIALIZING POINTWORLD")
    print("-" * 60)

    data_info_dict = get_data_info(sample)

    model = BaseModel(
        args=args,
        data_info_dict=data_info_dict,
        rank=0
    )

    state_dict = checkpoint["model"]

    # Handle checkpoints saved using DDP.
    if state_dict and all(
        key.startswith("module.")
        for key in state_dict
    ):

        state_dict = {
            key.removeprefix("module."): value
            for key, value in state_dict.items()
        }

    result = model.load_state_dict(
        state_dict,
        strict=True
    )

    print("Missing keys:", result.missing_keys)

    print(
        "Unexpected keys:",
        result.unexpected_keys
    )

    assert not result.missing_keys
    assert not result.unexpected_keys

    model = model.to(DEVICE)

    model.eval()

    # Prevent accidental gradient computation.
    model.requires_grad_(False)

    print("Strict weight loading: PASSED")

    print(
        "Model parameters:",
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    print("Normalization domains:", model._domains)

    assert NORMALIZATION_DOMAIN in model._domain_to_index

    return model


def prepare_batch(sample, args):
    """Use native PointWorld batch collation."""

    inference_sample = copy.copy(sample)

    # Only the model's normalization domain is changed.
    inference_sample["__domain__"] = NORMALIZATION_DOMAIN

    batch = custom_collate_fn(
        [inference_sample],
        args
    )

    print("\nBATCH DIMENSIONS")
    print("-" * 60)

    for key, value in batch.items():

        if isinstance(value, torch.Tensor):

            print(
                f"{key:35s}",
                tuple(value.shape),
                value.dtype
            )
    num_scene_points = sample["scene_flows"].shape[1]
    assert batch["scene_flows"].shape == (
        1, 11, num_scene_points, 3
    )
    assert 0 < num_scene_points <= args.max_scene_points

    assert batch["robot_flows"].shape[0] == 1

    assert batch["__domain__"] == ["droid"]

    assert batch["scene_exists"].all()

    assert batch["robot_exists"].all()

    return batch


def get_model_inputs(batch):
    """Exclude evaluation targets from the forward pass."""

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

    model_inputs = {}

    for key, value in batch.items():

        # Keep initial camera observations.
        is_camera = key.startswith("cam")

        if key in allowed_keys or is_camera:

            if isinstance(value, torch.Tensor):

                value = value.to(DEVICE)

            model_inputs[key] = value

    # Ground truth and future visibility must not
    # be available to the model during prediction.
    assert "gt_scene_flows" not in model_inputs

    assert "scene_visibility" not in model_inputs

    assert "scene_supervised_mask" not in model_inputs

    print("\nMODEL INPUTS")
    print("-" * 60)

    print(sorted(model_inputs.keys()))

    return model_inputs


def run_inference(model, model_inputs):
    """Execute the pretrained model and measure latency."""

    print("\nRUNNING INFERENCE")
    print("-" * 60)

    torch.cuda.reset_peak_memory_stats(DEVICE)

    torch.cuda.synchronize(DEVICE)

    start = time.perf_counter()

    with torch.inference_mode():

        outputs = model(
            model_inputs,
            training=False
        )

    torch.cuda.synchronize(DEVICE)

    latency = time.perf_counter() - start

    peak_memory_gb = (
        torch.cuda.max_memory_allocated(DEVICE)
        / 1024 ** 3
    )

    print(
        f"First forward latency: {latency:.4f} seconds"
    )

    print(
        f"Peak allocated GPU memory: "
        f"{peak_memory_gb:.3f} GiB"
    )

    return outputs, latency, peak_memory_gb


def validate_outputs(outputs, batch):
    """Check output dimensions and numerical validity."""

    print("\nMODEL OUTPUTS")
    print("-" * 60)

    for key, value in outputs.items():

        if isinstance(value, torch.Tensor):

            print(
                f"{key:30s}",
                tuple(value.shape),
                value.dtype
            )

            assert torch.isfinite(value).all(), (
                f"Non-finite model output: {key}"
            )

        else:

            print(key, value)

    assert not outputs.get(
        "_has_nan_outputs",
        False
    )

    prediction = outputs["scene_flows"]

    gt = batch["gt_scene_flows"]

    assert prediction.shape == gt.shape

    assert outputs["log_var"].shape == (
        1, 11, gt.shape[2], 1
    )

    assert outputs["confidence"].shape == (
        1, 11, gt.shape[2]
    )

    # Verify coordinate reconstruction.
    initial_scene = batch["scene_flows"][
        :, 0:1
    ].to(DEVICE)

    reconstructed = (
        initial_scene
        + outputs["scene_relative"]
    )

    assert torch.allclose(
        prediction,
        reconstructed,
        atol=1e-5
    )

    print("\nOUTPUT VALIDATION")

    print("Prediction shape: PASSED")
    print("Numerical validity: PASSED")
    print("Uncertainty shape: PASSED")
    print("Coordinate reconstruction: PASSED")


def save_results(
    outputs,
    batch,
    sample,
    latency,
    peak_memory_gb,
    start_frame
):
    """Save predictions and aligned evaluation targets."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = {
        "sample_id": sample["__key__"],
        "source_domain": SOURCE_DOMAIN,
        "normalization_domain": NORMALIZATION_DOMAIN,

        "predicted_scene_flows":
            outputs["scene_flows"].detach().cpu(),

        "predicted_scene_relative":
            outputs["scene_relative"].detach().cpu(),

        "log_var":
            outputs["log_var"].detach().cpu(),

        "confidence":
            outputs["confidence"].detach().cpu(),

        "gt_scene_flows":
            batch["gt_scene_flows"].cpu(),

        "initial_scene":
            batch["scene_flows"][:, 0].cpu(),

        "robot_flows":
            batch["robot_flows"].cpu(),

        "scene_visibility":
            batch["scene_visibility"].cpu(),

        "scene_exists":
            batch["scene_exists"].cpu(),

        "scene_depth_valid_mask":
            batch["scene_depth_valid_mask"].cpu(),

        "scene_colors":
            batch["scene_colors"].cpu(),

        "scene_normals":
            batch["scene_normals"].cpu(),

        "shift_amount":
            sample["__shift_amount__"].cpu()
    }

    output_path = (
        OUTPUT_DIR
        / f"predictions_{start_frame:04d}_workspace.pt"
    )

    torch.save(results, output_path)

    metadata = {
        "sample_id": sample["__key__"],
        "source_domain": SOURCE_DOMAIN,
        "normalization_domain": NORMALIZATION_DOMAIN,
        "checkpoint": str(CHECKPOINT_PATH),
        "gpu": torch.cuda.get_device_name(DEVICE),
        "first_forward_latency_seconds": latency,
        "peak_allocated_gpu_memory_gib": peak_memory_gb,
        "model_weights_updated": False,
        "normalization_updated": False,
        "robot_conditioning": "recorded_future_motion",
        "experiment": "zero_shot_smoke_test",
        "seed": SEED
    }

    metadata_path = (
        OUTPUT_DIR / f"inference_{start_frame:04d}_workspace.json"
    )

    with metadata_path.open("w") as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\nSAVED RESULTS")
    print("-" * 60)

    print(output_path)
    print(metadata_path)


def main():

    parser = argparse.ArgumentParser(
        description="Run PointWorld zero-shot inference"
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

    sample_path = (
        OUTPUT_DIR
        / f"prepared_sample_{start_frame:04d}_workspace.pt"
    )

    if not sample_path.is_file():
        raise FileNotFoundError(
            f"Sample not found: {sample_path}"
        )

    setup_environment()

    checkpoint, args = load_checkpoint()

    sample = load_sample(sample_path)

    model = initialize_model(
        checkpoint,
        args,
        sample
    )

    del checkpoint

    batch = prepare_batch(sample, args)

    model_inputs = get_model_inputs(batch)

    outputs, latency, peak_memory_gb = (
        run_inference(
            model,
            model_inputs
        )
    )

    validate_outputs(outputs, batch)

    save_results(
        outputs,
        batch,
        sample,
        latency,
        peak_memory_gb,
        start_frame
    )

    print("\nZERO-SHOT INFERENCE COMPLETED")


if __name__ == "__main__":
    main()
import os
import sys
import json
import time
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

from pointworld.checkpoint_contract import (
    read_checkpoint_contract,
    attach_checkpoint_contract
)

from libero_dataset import (
    discover_samples,
    build_libero_dataloader,
    validate_batch
)


SEED = 42

DEVICE = "cuda:0"

CHECKPOINT_PATH = (
    ROOT
    / "pretrained_checkpoints"
    / "small-droid"
    / "model-finetune-init.pt"
)

OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "finetuning"
    / "smoke_test"
)

DATASET_ROOT = (
    ROOT / "outputs/pointworld_samples"
)


def setup_environment():

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA GPU is required for fine-tuning."
        )

    random.seed(SEED)

    np.random.seed(SEED)

    torch.manual_seed(SEED)

    torch.cuda.manual_seed_all(SEED)

    print("Python:", sys.executable)

    print("PyTorch:", torch.__version__)

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    print(
        "GPU memory (GiB):",
        torch.cuda.get_device_properties(
            0
        ).total_memory / 1024**3
    )


def load_checkpoint_configuration(
    learning_rate,
    batch_size
):

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    model_contract, data_contract = (
        read_checkpoint_contract(
            checkpoint,
            context="LIBERO fine-tuning"
        )
    )

    args = parse_args(
        skip_command_line=True
    )

    saved_args = checkpoint["args"]

    if not isinstance(saved_args, dict):

        saved_args = vars(saved_args)

    for key, value in saved_args.items():

        setattr(args, key, value)

    for key, value in model_contract.items():

        setattr(args, key, value)

    # Runtime configuration.
    args.device = DEVICE

    args.domains = ["droid"]

    args.distributed = False

    args.rank = 0

    args.batch_size = batch_size

    args.base_lr = learning_rate

    args.seed = SEED

    args.disable_compile = True

    args.deterministic_data = True

    args.deterministic_train = False

    args.update_norm_stats = False

    norm_path = Path(
        args.norm_stats_path
    )

    if not norm_path.is_absolute():

        norm_path = ROOT / norm_path

    args.norm_stats_path = str(
        norm_path
    )

    assert "droid" in data_contract["domains"]

    assert checkpoint["batch_count"] == 0

    assert checkpoint["sample_count"] == 0

    assert "optimizer" not in checkpoint

    print("\nTRAINING CONFIGURATION")

    print("Learning rate:", args.base_lr)

    print("Batch size:", args.batch_size)

    print("Normalization:", args.domains)

    print("Checkpoint:", CHECKPOINT_PATH)

    return checkpoint, args


def select_samples():

    sample_paths = discover_samples()

    # Include legacy samples exclusively
    # for this overfitting experiment.
    for start_frame in [30, 50]:

        path = (
            DATASET_ROOT
            / f"sample_{start_frame:04d}.npz"
        )

        if path.is_file():

            sample_paths.append(path)

    sample_paths = sample_paths[:3]

    if not sample_paths:

        raise RuntimeError(
            "No training samples found."
        )

    print("\nSELECTED TRAINING SAMPLES")

    for path in sample_paths:

        print(path)

    return sample_paths


def initialize_model(checkpoint, args):

    data_info_dict = {
        "scene_features_dim": 31,
        "robot_features_dim": 16
    }

    model = BaseModel(
        args,
        data_info_dict,
        rank=0
    )

    state_dict = checkpoint["model"]

    if all(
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

    print("\nMODEL INITIALIZATION")

    print(
        "Missing keys:",
        result.missing_keys
    )

    print(
        "Unexpected keys:",
        result.unexpected_keys
    )

    model = model.to(DEVICE)

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", total_params)

    print(
        "Trainable parameters:",
        trainable_params
    )

    return model


def move_batch_to_device(batch):

    return {
        key: (
            value.to(DEVICE)
            if isinstance(value, torch.Tensor)
            else value
        )
        for key, value in batch.items()
    }


def get_model_inputs(batch):
    """Expose only model inputs, not future targets."""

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

    return {
        key: value
        for key, value in batch.items()
        if key in allowed_keys
        or key.startswith("cam")
    }


@torch.no_grad()
def compute_errors(outputs, batch):

    predicted = outputs["scene_flows"]

    gt = batch["gt_scene_flows"]

    errors = torch.linalg.vector_norm(
        predicted - gt,
        dim=-1
    )

    valid = (
        batch["scene_exists"].bool()
        & batch["scene_supervised_mask"].bool()
        & ~batch["scene_context_mask"]
        .squeeze(-1).bool()
    )

    movement = torch.linalg.vector_norm(
        gt - gt[:, 0:1],
        dim=-1
    )

    valid_movement = torch.where(
        valid,
        movement,
        torch.zeros_like(movement)
    )

    moving_points = (
        valid_movement.amax(dim=1) > 0.005
    )

    moving = (
        valid
        & moving_points[:, None, :]
    )

    static = (
        valid
        & ~moving_points[:, None, :]
    )

    def masked_mean(mask):

        if not mask.any():

            return None

        return float(
            errors[mask].mean().item() * 1000
        )

    return {
        "ade_mm": masked_mean(valid),
        "moving_ade_mm": masked_mean(moving),
        "static_ade_mm": masked_mean(static)
    }


@torch.no_grad()
def evaluate(model, batches):

    model.eval()

    results = []

    for cpu_batch in batches:

        batch = move_batch_to_device(
            cpu_batch
        )

        outputs = model(
            get_model_inputs(batch),
            training=False
        )

        if outputs.get(
            "_has_nan_outputs", False
        ):

            raise RuntimeError(
                "Non-finite evaluation outputs."
            )

        loss, _ = model.loss_fn(
            outputs,
            batch,
            training=False
        )

        assert torch.isfinite(loss)

        metrics = compute_errors(
            outputs,
            batch
        )

        metrics["loss"] = float(
            loss.item()
        )

        results.append(metrics)

    averages = {}

    for key in results[0]:

        values = [
            item[key]
            for item in results
            if item[key] is not None
        ]

        averages[key] = (
            float(np.mean(values))
            if values else None
        )

    return averages


def get_gradient_norm(module):

    total_squared = 0.0

    gradient_count = 0

    for parameter in module.parameters():

        if parameter.grad is None:

            continue

        grad = parameter.grad.detach()

        if not torch.isfinite(grad).all():

            raise RuntimeError(
                "Non-finite gradients detected."
            )

        total_squared += (
            grad.float().norm().item() ** 2
        )

        gradient_count += 1

    return (
        total_squared ** 0.5,
        gradient_count
    )


def print_metrics(title, metrics):

    print("\n" + title)

    print("-" * 60)

    for key, value in metrics.items():

        if value is None:

            print(f"{key:25s}: N/A")

        else:

            print(
                f"{key:25s}: {value:.6f}"
            )


def save_checkpoint(
    model,
    optimizer,
    args,
    steps,
    samples_seen,
    dataset_size
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "args": args,
        "batch_count": steps,
        "sample_count": samples_seen,
        "epoch_count": (
            samples_seen / dataset_size
        ),
        "source_domain": "libero",
        "normalization_domain": "droid"
    }

    attach_checkpoint_contract(
        checkpoint,
        args=args,
        context="LIBERO smoke test checkpoint"
    )

    output_path = (
        OUTPUT_DIR / "model-smoke-test.pt"
    )

    torch.save(
        checkpoint,
        output_path
    )

    print("\nCheckpoint saved:", output_path)


def main():

    parser = argparse.ArgumentParser(
        description="Fine-tune PointWorld on LIBERO"
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=20
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-5
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1
    )

    cli_args = parser.parse_args()

    if (
        cli_args.steps <= 0
        or cli_args.lr <= 0
        or cli_args.batch_size <= 0
    ):

        parser.error(
            "Training arguments must be positive."
        )

    setup_environment()

    checkpoint, args = (
        load_checkpoint_configuration(
            learning_rate=cli_args.lr,
            batch_size=cli_args.batch_size
        )
    )

    sample_paths = select_samples()

    dataloader = build_libero_dataloader(
        sample_paths=sample_paths,
        args=args,
        batch_size=cli_args.batch_size,
        shuffle=False,
        num_workers=0,
        validate=True
    )

    # Cache the three preprocessed batches.
    # Avoid repeatedly running voxel sampling
    # and camera preprocessing during this test.
    batches = []

    for batch in dataloader:

        validate_batch(batch, args)

        batches.append(batch)

    assert len(batches) > 0

    print("\nCached batches:", len(batches))

    model = initialize_model(
        checkpoint,
        args
    )

    del checkpoint

    optimizer = torch.optim.AdamW(
        [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ],
        lr=cli_args.lr,
        weight_decay=0.01
    )

    # Keep an initial copy of the output head
    # to verify that optimization changes weights.
    tracked_parameter = (
        model.dynamics_predictor
        .dynamics_head[-1].weight
    )

    initial_parameter = (
        tracked_parameter.detach().clone()
    )

    uncertainty_parameter = (
        model.dynamics_predictor
        .log_var_head[-1].weight
    )

    initial_uncertainty = (
        uncertainty_parameter.detach().clone()
    )

    before = evaluate(
        model,
        batches
    )

    print_metrics(
        "BEFORE FINE-TUNING",
        before
    )

    history = []

    samples_seen = 0

    torch.cuda.reset_peak_memory_stats()

    torch.cuda.synchronize()

    start_time = time.perf_counter()

    print("\nSTARTING FINE-TUNING")

    print("=" * 70)

    for step in range(cli_args.steps):

        model.train()

        cpu_batch = batches[
            step % len(batches)
        ]

        batch = move_batch_to_device(
            cpu_batch
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        # Full precision for the initial smoke test.
        outputs = model(
            get_model_inputs(batch),
            training=True
        )

        if outputs.get(
            "_has_nan_outputs", False
        ):

            raise RuntimeError(
                f"Invalid outputs at step {step + 1}"
            )

        total_loss, loss_dict = (
            model.loss_fn(
                outputs,
                batch,
                training=True
            )
        )

        assert torch.isfinite(total_loss)

        # Backpropagation.
        total_loss.backward()

        dynamics_grad, dynamics_count = (
            get_gradient_norm(
                model.dynamics_predictor
                .dynamics_head
            )
        )

        uncertainty_grad, uncertainty_count = (
            get_gradient_norm(
                model.dynamics_predictor
                .log_var_head
            )
        )

        assert dynamics_count > 0

        assert uncertainty_count > 0

        if step == 0:

            assert dynamics_grad > 0

            assert uncertainty_grad > 0

        grad_norm = (
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
                error_if_nonfinite=True
            )
        )

        optimizer.step()

        metrics = compute_errors(
            outputs,
            batch
        )

        samples_seen += (
            batch["scene_flows"].shape[0]
        )

        record = {
            "step": step + 1,
            "sample_ids": batch["__key__"],
            "loss": float(total_loss.item()),
            "gradient_norm": float(
                grad_norm.item()
            ),
            "dynamics_gradient": dynamics_grad,
            "uncertainty_gradient": uncertainty_grad,
            **metrics
        }

        history.append(record)

        print(
            f"Step {step + 1:03d}"
            f"/{cli_args.steps:03d} | "
            f"Loss: {record['loss']:.6f} | "
            f"Grad: {record['gradient_norm']:.6f} | "
            f"ADE: {record['ade_mm']:.3f} mm"
        )

    torch.cuda.synchronize()

    elapsed = (
        time.perf_counter() - start_time
    )

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    after = evaluate(
        model,
        batches
    )

    print_metrics(
        "AFTER FINE-TUNING",
        after
    )

    parameter_change = float(
        (
            tracked_parameter.detach()
            - initial_parameter
        ).abs().max().item()
    )

    uncertainty_change = float(
        (
            uncertainty_parameter.detach()
            - initial_uncertainty
        ).abs().max().item()
    )

    assert parameter_change > 0

    assert uncertainty_change > 0

    print("\nFINAL VALIDATION")

    print("-" * 60)

    print(
        "Dynamics weight change:",
        parameter_change
    )

    print(
        "Uncertainty weight change:",
        uncertainty_change
    )

    print(
        "Training time (seconds):",
        elapsed
    )

    print(
        "Peak GPU memory (GiB):",
        peak_memory
    )

    print("Forward pass: PASSED")

    print("Loss computation: PASSED")

    print("Backward pass: PASSED")

    print("Optimizer update: PASSED")

    print("Dynamics head update: PASSED")

    print("Uncertainty head update: PASSED")

    save_checkpoint(
        model,
        optimizer,
        args,
        cli_args.steps,
        samples_seen,
        len(sample_paths)
    )

    summary = {
        "experiment": "libero_overfit_smoke_test",
        "source_domain": "libero",
        "normalization_domain": "droid",
        "learning_rate": cli_args.lr,
        "steps": cli_args.steps,
        "batch_size": cli_args.batch_size,
        "samples_seen": samples_seen,
        "training_samples": [
            str(path)
            for path in sample_paths
        ],
        "before": before,
        "after": after,
        "dynamics_weight_change": parameter_change,
        "uncertainty_weight_change": uncertainty_change,
        "training_seconds": elapsed,
        "peak_gpu_memory_gib": peak_memory,
        "history": history
    }

    with open(
        OUTPUT_DIR / "training_results.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print(
        "\nLIBERO FINE-TUNING SMOKE TEST COMPLETED"
    )


if __name__ == "__main__":
    main()
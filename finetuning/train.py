import os
import sys
import json
import math
import time
import random
import hashlib
import argparse

from pathlib import Path
from contextlib import nullcontext

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "finetuning"))

os.chdir(ROOT)


# Reuse our validated smoke-test components.
from train_libero import (
    setup_environment,
    load_checkpoint_configuration,
    initialize_model,
    get_model_inputs,
    print_metrics
)

from libero_dataset import (
    build_split_dataloader,
    validate_manifest_isolation,
    SPLIT_DIR
)

from pointworld.checkpoint_contract import (
    attach_checkpoint_contract
)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

DEVICE = "cuda:0"

MOTION_THRESHOLD = 0.005

OUTPUT_DIR = (
    ROOT / "outputs/finetuning/production"
)


# ============================================================
# UTILITIES
# ============================================================

def move_batch_to_device(batch):

    return {
        key: (
            value.to(
                DEVICE,
                non_blocking=True
            )
            if isinstance(value, torch.Tensor)
            else value
        )
        for key, value in batch.items()
    }


def autocast_context(precision):

    if precision == "bf16":

        return torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16
        )

    return nullcontext()


def safe_model_inputs(batch):
    """
    Prevent future scene normals and colors
    from being directly exposed to the model.

    Native preprocessing must also be verified
    independently for future-dependent filtering.
    """

    inputs = get_model_inputs(batch)

    for key in [
        "scene_normals",
        "scene_colors"
    ]:

        if key in inputs:

            value = inputs[key]

            inputs[key] = (
                value[:, 0:1]
                .expand_as(value)
                .contiguous()
            )

    return inputs


def atomic_json_save(data, path):

    path = Path(path)

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(temporary_path, "w") as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )

    os.replace(
        temporary_path,
        path
    )


def manifest_fingerprints():
    """Identify the exact manifests used for training."""

    fingerprints = {}

    for split in ["train", "val", "test"]:

        path = (
            SPLIT_DIR / f"{split}_samples.json"
        )

        fingerprints[split] = (
            hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        )

    return fingerprints


# ============================================================
# METRIC ACCUMULATION
# ============================================================

class MetricTracker:
    """
    Accumulate displacement errors over valid
    point-time targets across all batches.

    This avoids averaging small and large batches
    with equal importance.
    """

    def __init__(self):

        self.loss_sum = 0.0

        self.sample_count = 0

        self.batch_count = 0

        self.categories = [
            "overall",
            "moving",
            "static",
            "visible",
            "occluded"
        ]

        self.error_sums = {
            key: 0.0
            for key in self.categories
        }

        self.persistence_sums = {
            key: 0.0
            for key in self.categories
        }

        self.counts = {
            key: 0
            for key in self.categories
        }

        self.final_error_sum = 0.0

        self.final_count = 0

    @torch.no_grad()
    def update(self, outputs, batch, loss):

        predicted = (
            outputs["scene_flows"]
            .detach()
            .float()
        )

        gt = batch[
            "gt_scene_flows"
        ].float()

        assert predicted.shape == gt.shape

        if not torch.isfinite(predicted).all():

            raise RuntimeError(
                "Non-finite model predictions."
            )

        errors = torch.linalg.vector_norm(
            predicted - gt,
            dim=-1
        )

        # Persistence baseline:
        # predict no scene movement.
        baseline_errors = (
            torch.linalg.vector_norm(
                gt - gt[:, 0:1],
                dim=-1
            )
        )

        valid = (
            batch["scene_exists"].bool()

            & batch[
                "scene_supervised_mask"
            ].bool()

            & ~batch[
                "scene_context_mask"
            ].squeeze(-1).bool()
        )

        if "scene_depth_valid_mask" in batch:

            valid = (
                valid
                & batch[
                    "scene_depth_valid_mask"
                ].bool()
            )

        valid_movement = torch.where(
            valid,
            baseline_errors,
            torch.zeros_like(
                baseline_errors
            )
        )

        moving_points = (
            valid_movement.amax(dim=1)
            > MOTION_THRESHOLD
        )

        moving = (
            valid
            & moving_points[:, None, :]
        )

        static = (
            valid
            & ~moving_points[:, None, :]
        )

        visibility = batch[
            "scene_visibility"
        ].bool()

        masks = {
            "overall": valid,

            "moving": moving,

            "static": static,

            "visible": (
                valid & visibility
            ),

            "occluded": (
                valid & ~visibility
            )
        }

        for key, mask in masks.items():

            count = int(
                mask.sum().item()
            )

            if count == 0:

                continue

            self.error_sums[key] += float(
                errors[mask].sum().item()
            )

            self.persistence_sums[key] += float(
                baseline_errors[mask]
                .sum()
                .item()
            )

            self.counts[key] += count

        # Final displacement error at the
        # last prediction frame.
        final_valid = valid[:, -1]

        self.final_error_sum += float(
            errors[:, -1][final_valid]
            .sum()
            .item()
        )

        self.final_count += int(
            final_valid.sum().item()
        )

        batch_size = gt.shape[0]

        self.loss_sum += (
            float(loss.detach().item())
            * batch_size
        )

        self.sample_count += batch_size

        self.batch_count += 1

    def compute(self):

        if self.sample_count == 0:

            raise RuntimeError(
                "No samples processed."
            )

        if self.counts["overall"] == 0:

            raise RuntimeError(
                "No valid prediction targets."
            )

        metrics = {
            "loss": (
                self.loss_sum
                / self.sample_count
            ),

            "samples": self.sample_count,

            "batches": self.batch_count
        }

        for key in self.categories:

            count = self.counts[key]

            metrics[
                f"{key}_targets"
            ] = count

            if count == 0:

                metrics[
                    f"{key}_ade_mm"
                ] = None

                metrics[
                    f"{key}_persistence_mm"
                ] = None

                continue

            metrics[
                f"{key}_ade_mm"
            ] = (
                1000
                * self.error_sums[key]
                / count
            )

            metrics[
                f"{key}_persistence_mm"
            ] = (
                1000
                * self.persistence_sums[key]
                / count
            )

        metrics["fde_mm"] = (
            1000
            * self.final_error_sum
            / self.final_count

            if self.final_count > 0

            else None
        )

        metrics["moving_target_percent"] = (
            100
            * self.counts["moving"]
            / self.counts["overall"]
        )

        return metrics


# ============================================================
# LEARNING RATE SCHEDULER
# ============================================================

def build_scheduler(
    optimizer,
    total_steps,
    warmup_ratio,
    min_lr_ratio
):

    warmup_steps = int(
        total_steps * warmup_ratio
    )

    def lr_lambda(step):

        # Linear warmup.
        if step < warmup_steps:

            return (
                (step + 1)
                / max(warmup_steps, 1)
            )

        # Cosine learning rate decay.
        progress = (
            (step - warmup_steps)

            / max(
                total_steps - warmup_steps - 1,
                1
            )
        )

        progress = min(
            max(progress, 0.0),
            1.0
        )

        cosine = (
            0.5
            * (
                1.0
                + math.cos(
                    math.pi * progress
                )
            )
        )

        return (
            min_lr_ratio
            + (
                1.0 - min_lr_ratio
            ) * cosine
        )

    scheduler = (
        torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda
        )
    )

    print("\nLEARNING RATE SCHEDULE")

    print("Total steps:", total_steps)

    print("Warmup steps:", warmup_steps)

    print("Minimum LR ratio:", min_lr_ratio)

    return scheduler


# ============================================================
# MODEL FORWARD PASS
# ============================================================

def forward_and_loss(
    model,
    batch,
    precision,
    training
):

    with autocast_context(precision):

        outputs = model(
            safe_model_inputs(batch),
            training=training
        )

    if outputs.get(
        "_has_nan_outputs",
        False
    ):

        raise RuntimeError(
            "Invalid model outputs."
        )

    # Compute the loss using FP32 floating-point
    # outputs for improved numerical stability.
    loss_outputs = {
        key: (
            value.float()

            if (
                isinstance(value, torch.Tensor)
                and value.is_floating_point()
            )

            else value
        )

        for key, value in outputs.items()
    }

    loss, loss_dict = model.loss_fn(
        loss_outputs,
        batch,
        training=training
    )

    if not torch.isfinite(loss):

        raise RuntimeError(
            "Non-finite loss detected."
        )

    return outputs, loss, loss_dict


# ============================================================
# TRAINING EPOCH
# ============================================================

def train_one_epoch(
    model,
    dataloader,
    optimizer,
    scheduler,
    epoch,
    cli_args,
    global_step
):

    model.train()

    tracker = MetricTracker()

    start_time = time.perf_counter()

    torch.cuda.reset_peak_memory_stats()

    gradient_sum = 0.0

    print(
        f"\nTRAINING EPOCH "
        f"{epoch}/{cli_args.epochs}"
    )

    print("=" * 70)

    for batch_index, cpu_batch in enumerate(
        dataloader,
        start=1
    ):

        batch = move_batch_to_device(
            cpu_batch
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        current_lr = optimizer.param_groups[
            0
        ]["lr"]

        outputs, loss, _ = forward_and_loss(
            model=model,
            batch=batch,
            precision=cli_args.precision,
            training=True
        )

        # Backpropagation.
        loss.backward()

        grad_norm = (
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=cli_args.grad_clip,
                error_if_nonfinite=True
            )
        )

        grad_norm = float(
            grad_norm.item()
        )

        # Parameter update.
        optimizer.step()

        scheduler.step()

        global_step += 1

        gradient_sum += grad_norm

        tracker.update(
            outputs,
            batch,
            loss
        )

        if (
            batch_index == 1

            or batch_index
            % cli_args.log_interval == 0

            or batch_index
            == len(dataloader)
        ):

            metrics = tracker.compute()

            elapsed = (
                time.perf_counter()
                - start_time
            )

            moving_ade = metrics[
                "moving_ade_mm"
            ]

            moving_text = (
                f"{moving_ade:.3f}"

                if moving_ade is not None

                else "N/A"
            )

            print(
                f"Epoch {epoch:02d} | "

                f"Batch {batch_index:04d}"
                f"/{len(dataloader):04d} | "

                f"Loss: "
                f"{metrics['loss']:.5f} | "

                f"ADE: "
                f"{metrics['overall_ade_mm']:.3f} mm | "

                f"Moving ADE: "
                f"{moving_text} mm | "

                f"Grad: {grad_norm:.4f} | "

                f"LR: {current_lr:.3e} | "

                f"Samples/s: "
                f"{metrics['samples'] / max(elapsed, 1e-6):.2f}",

                flush=True
            )

        del outputs
        del loss
        del batch
        del cpu_batch

    torch.cuda.synchronize()

    metrics = tracker.compute()

    metrics["gradient_norm_mean"] = (
        gradient_sum
        / tracker.batch_count
    )

    metrics["seconds"] = (
        time.perf_counter()
        - start_time
    )

    metrics["samples_per_second"] = (
        tracker.sample_count
        / max(metrics["seconds"], 1e-6)
    )

    metrics["peak_gpu_memory_gib"] = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    return metrics, global_step


# ============================================================
# VALIDATION EPOCH
# ============================================================

@torch.no_grad()
def validate_one_epoch(
    model,
    dataloader,
    precision,
    log_interval
):

    model.eval()

    tracker = MetricTracker()

    start_time = time.perf_counter()

    print("\nVALIDATION")

    print("=" * 70)

    for batch_index, cpu_batch in enumerate(
        dataloader,
        start=1
    ):

        batch = move_batch_to_device(
            cpu_batch
        )

        outputs, loss, _ = forward_and_loss(
            model=model,
            batch=batch,
            precision=precision,
            training=False
        )

        tracker.update(
            outputs,
            batch,
            loss
        )

        if (
            batch_index == 1

            or batch_index % log_interval == 0

            or batch_index == len(dataloader)
        ):

            print(
                f"Validation batch "
                f"{batch_index}/{len(dataloader)}",

                flush=True
            )

        del outputs
        del loss
        del batch
        del cpu_batch

    torch.cuda.synchronize()

    metrics = tracker.compute()

    metrics["seconds"] = (
        time.perf_counter()
        - start_time
    )

    return metrics


# ============================================================
# RANDOM STATE MANAGEMENT
# ============================================================

def capture_rng_state(train_loader, val_loader):

    return {
        "python": random.getstate(),

        "numpy": np.random.get_state(),

        "torch": torch.get_rng_state(),

        "cuda": torch.cuda.get_rng_state_all(),

        "train_loader": (
            train_loader.generator.get_state()
        ),

        "val_loader": (
            val_loader.generator.get_state()
        )
    }


def restore_rng_state(
    state,
    train_loader,
    val_loader
):

    random.setstate(
        state["python"]
    )

    np.random.set_state(
        state["numpy"]
    )

    torch.set_rng_state(
        state["torch"].cpu()
    )

    torch.cuda.set_rng_state_all([
        item.cpu()
        for item in state["cuda"]
    ])

    train_loader.generator.set_state(
        state["train_loader"].cpu()
    )

    val_loader.generator.set_state(
        state["val_loader"].cpu()
    )


# ============================================================
# CHECKPOINT MANAGEMENT
# ============================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    args,
    cli_args,
    epoch,
    global_step,
    samples_seen,
    best_metric,
    best_epoch,
    epochs_without_improvement,
    history,
    train_loader,
    val_loader,
    fingerprints
):

    path = Path(path)

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    checkpoint = {
        "model": model.state_dict(),

        "optimizer": optimizer.state_dict(),

        "scheduler": scheduler.state_dict(),

        "args": args,

        "training_config": vars(cli_args),

        "epoch_count": epoch,

        "batch_count": global_step,

        "sample_count": samples_seen,

        "best_metric": best_metric,

        "best_epoch": best_epoch,

        "epochs_without_improvement": (
            epochs_without_improvement
        ),

        "history": history,

        "rng_state": capture_rng_state(
            train_loader,
            val_loader
        ),

        "manifest_fingerprints": fingerprints,

        "source_domain": "libero",

        "normalization_domain": "droid"
    }

    attach_checkpoint_contract(
        checkpoint,
        args=args,
        context="LIBERO production checkpoint"
    )

    torch.save(
        checkpoint,
        temporary_path
    )

    os.replace(
        temporary_path,
        path
    )

    print(
        "\nCheckpoint saved:",
        path,
        flush=True
    )


def load_resume_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    cli_args,
    train_loader,
    val_loader,
    fingerprints
):

    path = Path(path)

    if not path.is_file():

        raise FileNotFoundError(path)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    if checkpoint[
        "manifest_fingerprints"
    ] != fingerprints:

        raise RuntimeError(
            "Dataset manifests changed "
            "since checkpoint creation."
        )

    previous_config = checkpoint[
        "training_config"
    ]

    required_matching_parameters = [
        "epochs",
        "batch_size",
        "lr",
        "weight_decay",
        "warmup_ratio",
        "min_lr_ratio",
        "precision",
        "grad_clip",
        "num_workers",
        "patience",
        "min_delta"
    ]

    for key in required_matching_parameters:

        if (
            previous_config[key]
            != getattr(cli_args, key)
        ):

            raise ValueError(
                f"Resume configuration mismatch: "
                f"{key}"
            )

    model.load_state_dict(
        checkpoint["model"],
        strict=True
    )

    optimizer.load_state_dict(
        checkpoint["optimizer"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler"]
    )

    restore_rng_state(
        checkpoint["rng_state"],
        train_loader,
        val_loader
    )

    state = {
        "start_epoch": (
            checkpoint["epoch_count"] + 1
        ),

        "global_step": (
            checkpoint["batch_count"]
        ),

        "samples_seen": (
            checkpoint["sample_count"]
        ),

        "best_metric": (
            checkpoint["best_metric"]
        ),

        "best_epoch": (
            checkpoint["best_epoch"]
        ),

        "epochs_without_improvement": (
            checkpoint[
                "epochs_without_improvement"
            ]
        ),

        "history": checkpoint["history"]
    }

    print("\nRESUMING TRAINING")

    print("Checkpoint:", path)

    print("Next epoch:", state["start_epoch"])

    print("Global step:", state["global_step"])

    print("Best moving ADE:", state["best_metric"])

    del checkpoint

    return state


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def parse_training_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "Production PointWorld "
            "fine-tuning on LIBERO"
        )
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=4
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-5
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01
    )

    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.05
    )

    parser.add_argument(
        "--min-lr-ratio",
        type=float,
        default=0.1
    )

    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--precision",
        choices=["bf16", "fp32"],
        default="bf16"
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=3
    )

    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.01,
        help=(
            "Minimum moving ADE improvement "
            "in millimeters."
        )
    )

    parser.add_argument(
        "--log-interval",
        type=int,
        default=25
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(OUTPUT_DIR)
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None
    )

    parser.add_argument(
        "--validate-only",
        action="store_true"
    )

    parser.add_argument(
        "--preprocessing-verified",
        action="store_true",
        help=(
            "Confirm that preprocessing has "
            "been checked for future information leakage."
        )
    )
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint for evaluation."
    )
    cli_args = parser.parse_args()
    if not cli_args.validate_only:
        if cli_args.checkpoint is not None or cli_args.split != "val":
            parser.error(
                "--checkpoint and --split test require --validate-only."
            )

    if cli_args.validate_only and cli_args.resume is not None:
        parser.error(
            "Use --checkpoint instead of --resume for evaluation."
        )
    if min(
        cli_args.epochs,
        cli_args.batch_size,
        cli_args.lr,
        cli_args.grad_clip,
        cli_args.patience,
        cli_args.log_interval
    ) <= 0:

        parser.error(
            "Training parameters must be positive."
        )

    if cli_args.num_workers < 0:

        parser.error(
            "Number of workers cannot be negative."
        )

    if not 0 <= cli_args.warmup_ratio < 1:

        parser.error(
            "Invalid warmup ratio."
        )

    if not 0 < cli_args.min_lr_ratio <= 1:

        parser.error(
            "Invalid minimum LR ratio."
        )

    if (
        cli_args.weight_decay < 0
        or cli_args.min_delta < 0
    ):

        parser.error(
            "Weight decay and min delta "
            "cannot be negative."
        )

    if not cli_args.preprocessing_verified:

        parser.error(
            "Future-information leakage checks "
            "must be completed before production "
            "training or validation."
        )

    return cli_args

@torch.no_grad()
def evaluate_checkpoint(cli_args, checkpoint, args):

    print("\nCHECKPOINT EVALUATION")
    print("=" * 70)

    if cli_args.checkpoint is not None:

        checkpoint_path = Path(
            cli_args.checkpoint
        ).resolve()

        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False
        )

        model_name = "finetuned"

        print("Checkpoint:", checkpoint_path)

    else:

        model_name = "pretrained"

        print("Using original pretrained weights.")

    print("Evaluation split:", cli_args.split)

    model = initialize_model(
        checkpoint,
        args
    )

    model.eval()
    model.requires_grad_(False)

    dataloader = build_split_dataloader(
        split=cli_args.split,
        args=args,
        batch_size=cli_args.batch_size,
        num_workers=cli_args.num_workers,
        validate=False,
        seed=SEED + 1
    )

    metrics = validate_one_epoch(
        model=model,
        dataloader=dataloader,
        precision=cli_args.precision,
        log_interval=cli_args.log_interval
    )

    print("\nFINAL EVALUATION RESULTS")
    print("=" * 70)

    for key, value in metrics.items():

        if isinstance(value, (int, float)):
            print(f"{key:30s}: {value:.6f}")
        else:
            print(f"{key:30s}: {value}")

    evaluation_dir = (
        Path(cli_args.output_dir).resolve()
        / "evaluation"
    )

    evaluation_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results_path = (
        evaluation_dir
        / f"{model_name}_{cli_args.split}_metrics.json"
    )

    results = {
        "model": model_name,
        "checkpoint": cli_args.checkpoint,
        "split": cli_args.split,
        "precision": cli_args.precision,
        "metrics": metrics
    }

    atomic_json_save(
        results,
        results_path
    )

    print("\nResults saved:", results_path)

    print("\nEVALUATION COMPLETED")
# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def main():

    cli_args = parse_training_arguments()

    setup_environment()

    if (
        cli_args.precision == "bf16"

        and not torch.cuda.is_bf16_supported()
    ):

        raise RuntimeError(
            "BF16 is unsupported. "
            "Use --precision fp32."
        )

    validate_manifest_isolation()

    fingerprints = manifest_fingerprints()

    output_dir = Path(
        cli_args.output_dir
    ).resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    latest_path = (
        output_dir / "model-latest.pt"
    )

    best_path = (
        output_dir / "model-best.pt"
    )

    history_path = (
        output_dir / "training_history.json"
    )

    if (
        cli_args.resume is None

        and not cli_args.validate_only

        and (
            latest_path.exists()
            or best_path.exists()
            or history_path.exists()
        )
    ):

        raise RuntimeError(
            "An existing training run was found. "
            "Use --resume or a new --output-dir."
        )

    print("\nPRODUCTION FINE-TUNING")

    print("=" * 70)

    for key, value in vars(
        cli_args
    ).items():

        print(
            f"{key:30s}: {value}"
        )

    checkpoint, args = (
        load_checkpoint_configuration(
            learning_rate=cli_args.lr,
            batch_size=cli_args.batch_size
        )
    )

    # Outer autocast controls mixed precision.
    args.amp = False
    # Evaluation-only execution.
    if cli_args.validate_only:
        evaluate_checkpoint(
            cli_args=cli_args,
            checkpoint=checkpoint,
            args=args
        )

    return
    # Build strictly isolated dataset loaders.
    train_loader = build_split_dataloader(
        split="train",

        args=args,

        batch_size=cli_args.batch_size,

        num_workers=cli_args.num_workers,

        validate=False,

        seed=SEED
    )

    val_loader = build_split_dataloader(
        split="val",

        args=args,

        batch_size=cli_args.batch_size,

        num_workers=cli_args.num_workers,

        validate=False,

        seed=SEED + 1
    )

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

        weight_decay=cli_args.weight_decay
    )

    total_steps = (
        cli_args.epochs
        * len(train_loader)
    )

    scheduler = build_scheduler(
        optimizer=optimizer,

        total_steps=total_steps,

        warmup_ratio=cli_args.warmup_ratio,

        min_lr_ratio=cli_args.min_lr_ratio
    )

    start_epoch = 1

    global_step = 0

    samples_seen = 0

    best_metric = None

    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    # --------------------------------------------------------
    # RESUME
    # --------------------------------------------------------

    if cli_args.resume:

        resume_state = load_resume_checkpoint(
            path=cli_args.resume,

            model=model,

            optimizer=optimizer,

            scheduler=scheduler,

            cli_args=cli_args,

            train_loader=train_loader,

            val_loader=val_loader,

            fingerprints=fingerprints
        )

        start_epoch = resume_state[
            "start_epoch"
        ]

        global_step = resume_state[
            "global_step"
        ]

        samples_seen = resume_state[
            "samples_seen"
        ]

        best_metric = resume_state[
            "best_metric"
        ]

        best_epoch = resume_state[
            "best_epoch"
        ]

        epochs_without_improvement = (
            resume_state[
                "epochs_without_improvement"
            ]
        )

        history = resume_state[
            "history"
        ]

    # --------------------------------------------------------
    # INITIAL VALIDATION BASELINE
    # --------------------------------------------------------

    if (
        cli_args.resume is None
        or cli_args.validate_only
    ):

        baseline = validate_one_epoch(
            model=model,

            dataloader=val_loader,

            precision=cli_args.precision,

            log_interval=cli_args.log_interval
        )

        print_metrics(
            "INITIAL VALIDATION",
            baseline
        )

        baseline_path = (
            output_dir / "baseline_validation.json"
        )

        if cli_args.resume:

            baseline_path = (
                output_dir
                / "resumed_validation.json"
            )

        atomic_json_save(
            baseline,
            baseline_path
        )

        if cli_args.validate_only:

            print(
                "\nVALIDATION COMPLETED"
            )

            return

        best_metric = baseline[
            "moving_ade_mm"
        ]

        if best_metric is None:

            raise RuntimeError(
                "Validation split contains "
                "no valid moving targets."
            )

        # Retain the pretrained baseline as epoch 0.
        # Fine-tuned checkpoints must outperform it.
        save_checkpoint(
            path=best_path,

            model=model,

            optimizer=optimizer,

            scheduler=scheduler,

            args=args,

            cli_args=cli_args,

            epoch=0,

            global_step=0,

            samples_seen=0,

            best_metric=best_metric,

            best_epoch=0,

            epochs_without_improvement=0,

            history=history,

            train_loader=train_loader,

            val_loader=val_loader,

            fingerprints=fingerprints
        )

    # --------------------------------------------------------
    # MULTI-EPOCH TRAINING
    # --------------------------------------------------------

    run_start_time = time.perf_counter()

    for epoch in range(
        start_epoch,
        cli_args.epochs + 1
    ):

        if (
            epochs_without_improvement
            >= cli_args.patience
        ):

            print(
                "Early stopping condition "
                "already satisfied."
            )

            break

        train_metrics, global_step = (
            train_one_epoch(
                model=model,

                dataloader=train_loader,

                optimizer=optimizer,

                scheduler=scheduler,

                epoch=epoch,

                cli_args=cli_args,

                global_step=global_step
            )
        )

        samples_seen += train_metrics[
            "samples"
        ]

        val_metrics = validate_one_epoch(
            model=model,

            dataloader=val_loader,

            precision=cli_args.precision,

            log_interval=cli_args.log_interval
        )

        print_metrics(
            f"EPOCH {epoch} TRAINING RESULTS",
            train_metrics
        )

        print_metrics(
            f"EPOCH {epoch} VALIDATION RESULTS",
            val_metrics
        )

        selection_metric = val_metrics[
            "moving_ade_mm"
        ]

        if selection_metric is None:

            raise RuntimeError(
                "No moving targets in validation."
            )

        improved = (
            selection_metric < best_metric
        )

        significant_improvement = (
            selection_metric
            < best_metric - cli_args.min_delta
        )

        if improved:

            best_metric = selection_metric

            best_epoch = epoch

        if significant_improvement:

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        epoch_record = {
            "epoch": epoch,

            "global_step": global_step,

            "samples_seen": samples_seen,

            "learning_rate": (
                optimizer.param_groups[0]["lr"]
            ),

            "train": train_metrics,

            "validation": val_metrics,

            "best_metric": best_metric,

            "best_epoch": best_epoch,

            "improved": improved,

            "epochs_without_improvement": (
                epochs_without_improvement
            )
        }

        history.append(
            epoch_record
        )

        checkpoint_kwargs = {
            "model": model,

            "optimizer": optimizer,

            "scheduler": scheduler,

            "args": args,

            "cli_args": cli_args,

            "epoch": epoch,

            "global_step": global_step,

            "samples_seen": samples_seen,

            "best_metric": best_metric,

            "best_epoch": best_epoch,

            "epochs_without_improvement": (
                epochs_without_improvement
            ),

            "history": history,

            "train_loader": train_loader,

            "val_loader": val_loader,

            "fingerprints": fingerprints
        }

        # Save the most recent completed epoch.
        save_checkpoint(
            path=latest_path,
            **checkpoint_kwargs
        )

        # Save the best validation checkpoint.
        if improved:

            save_checkpoint(
                path=best_path,
                **checkpoint_kwargs
            )

            print(
                "\nNEW BEST MODEL | "
                f"Moving ADE: "
                f"{best_metric:.4f} mm"
            )

        atomic_json_save(
            history,
            history_path
        )

        print(
            "\nEpochs without significant "
            "improvement:",

            epochs_without_improvement
        )

        if (
            epochs_without_improvement
            >= cli_args.patience
        ):

            print(
                "\nEARLY STOPPING TRIGGERED"
            )

            break

    # --------------------------------------------------------
    # FINAL TRAINING SUMMARY
    # --------------------------------------------------------

    summary = {
        "source_domain": "libero",

        "normalization_domain": "droid",

        "epochs_completed": len(history),

        "global_step": global_step,

        "samples_seen": samples_seen,

        "best_epoch": best_epoch,

        "best_validation_moving_ade_mm": (
            best_metric
        ),

        "current_run_seconds": (
            time.perf_counter()
            - run_start_time
        ),

        "training_samples": len(
            train_loader.dataset
        ),

        "validation_samples": len(
            val_loader.dataset
        ),

        "best_checkpoint": str(best_path),

        "latest_checkpoint": str(latest_path),

        "manifest_fingerprints": fingerprints,

        "configuration": vars(cli_args)
    }

    atomic_json_save(
        summary,
        output_dir / "training_summary.json"
    )

    print("\nFINAL TRAINING SUMMARY")

    print("=" * 70)

    print("Epochs completed:", len(history))

    print("Global steps:", global_step)

    print("Samples seen:", samples_seen)

    print("Best epoch:", best_epoch)

    print(
        "Best validation moving ADE:",
        best_metric,
        "mm"
    )

    print("Best checkpoint:", best_path)

    print("Latest checkpoint:", latest_path)

    print(
        "\nLIBERO PRODUCTION FINE-TUNING COMPLETED"
    )


if __name__ == "__main__":

    main()
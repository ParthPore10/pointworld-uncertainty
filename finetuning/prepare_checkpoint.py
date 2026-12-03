import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from pointworld.checkpoint_contract import (
    read_checkpoint_contract
)


SOURCE_PATH = (
    ROOT
    / "pretrained_checkpoints"
    / "small-droid"
    / "model-best.pt"
)

OUTPUT_PATH = (
    ROOT
    / "pretrained_checkpoints"
    / "small-droid"
    / "model-finetune-init.pt"
)


def main():

    if not SOURCE_PATH.is_file():

        raise FileNotFoundError(SOURCE_PATH)

    print("Loading pretrained checkpoint:")

    print(SOURCE_PATH)

    checkpoint = torch.load(
        SOURCE_PATH,
        map_location="cpu",
        weights_only=False
    )

    print("\nORIGINAL CHECKPOINT")
    print("-" * 60)

    print("Checkpoint keys:", list(checkpoint.keys()))

    print("Batch count:", checkpoint.get("batch_count"))
    print("Epoch count:", checkpoint.get("epoch_count"))
    print("Sample count:", checkpoint.get("sample_count"))

    model_contract, data_contract = (
        read_checkpoint_contract(
            checkpoint,
            context="pretrained DROID checkpoint"
        )
    )

    # Preserve model weights and normalization buffers.
    assert "model" in checkpoint

    # Preserve all required architecture metadata.
    print("\nMODEL CONTRACT")

    for key, value in model_contract.items():

        print(f"{key:30s}: {value}")

    print("\nDATA CONTRACT")

    print(data_contract)

    # Remove optimizer and scheduler states.
    removed_keys = []

    for key in [
        "optimizer",
        "scheduler",
        "scaler",
        "wandb_id",
        "exp_name"
    ]:

        if key in checkpoint:

            checkpoint.pop(key)

            removed_keys.append(key)

    # Reset training counters.
    checkpoint["batch_count"] = 0
    checkpoint["epoch_count"] = 0
    checkpoint["sample_count"] = 0

    if "curr_run_batch_count" in checkpoint:

        checkpoint["curr_run_batch_count"] = 0

    # Validate that required contracts remain unchanged.
    new_model_contract, new_data_contract = (
        read_checkpoint_contract(
            checkpoint,
            context="fine-tuning initialization"
        )
    )

    assert new_model_contract == model_contract

    assert new_data_contract == data_contract

    assert "optimizer" not in checkpoint

    assert checkpoint["batch_count"] == 0

    assert checkpoint["epoch_count"] == 0

    assert checkpoint["sample_count"] == 0

    print("\nFINE-TUNING INITIALIZATION")
    print("-" * 60)

    print("Removed keys:", removed_keys)

    print("Batch count:", checkpoint["batch_count"])
    print("Epoch count:", checkpoint["epoch_count"])
    print("Sample count:", checkpoint["sample_count"])

    print("Model weights: Preserved")
    print("Normalization buffers: Preserved")
    print("Checkpoint contracts: Preserved")
    print("Optimizer state: Removed")

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        checkpoint,
        OUTPUT_PATH
    )

    print("\nSaved:", OUTPUT_PATH)

    print(
        "File size:",
        round(
            OUTPUT_PATH.stat().st_size / 1024**3,
            3
        ),
        "GiB"
    )

    print("\nCHECKPOINT PREPARATION COMPLETED")


if __name__ == "__main__":
    main()
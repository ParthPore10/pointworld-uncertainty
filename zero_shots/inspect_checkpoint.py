
import sys
import zipfile
import hashlib
import subprocess

from pathlib import Path
from pprint import pprint

import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

CHECKPOINT_PATH = (
    ROOT
    / "pretrained_checkpoints"
    / "small-droid"
    / "model-best.pt"
)


def validate_checkpoint(path):
    """Validate checkpoint existence and archive integrity."""

    print("\nCHECKPOINT VALIDATION")
    print("-" * 60)

    if not path.is_file():
        raise FileNotFoundError(path)

    size = path.stat().st_size

    print("Path:", path)
    print(f"Size: {size / 1e9:.3f} GB")

    valid_zip = zipfile.is_zipfile(path)

    print("Valid ZIP format:", valid_zip)

    if valid_zip:
        with zipfile.ZipFile(path) as archive:
            corrupted_file = archive.testzip()

        if corrupted_file is not None:
            raise RuntimeError(
                f"Corrupted archive member: {corrupted_file}"
            )

        print("Archive integrity: PASSED")


def compute_checksum(path):
    """Record checkpoint identity for reproducibility."""

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(8 * 1024 * 1024), b""
        ):
            sha256.update(chunk)

    print("SHA256:", sha256.hexdigest())


def inspect_checkpoint(path):
    """Inspect the trusted NVIDIA checkpoint on CPU."""

    print("\nLOADING CHECKPOINT")
    print("-" * 60)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    print("\nCHECKPOINT KEYS")
    pprint(list(checkpoint.keys()))

    print("\nMODEL CONTRACT")
    pprint(checkpoint.get("model_contract"))

    print("\nDATA CONTRACT")
    pprint(checkpoint.get("data_contract"))

    print("\nORIGINAL TRAINING ARGUMENTS")
    pprint(checkpoint.get("args"))

    print("\nSCHEMA VERSION")
    print(
        checkpoint.get("checkpoint_schema_version")
    )

    return checkpoint


def locate_normalization_stats(checkpoint):
    """Locate original normalization files."""

    print("\nNORMALIZATION STATISTICS")
    print("-" * 60)

    contract = checkpoint.get("model_contract") or {}

    norm_path = contract.get("norm_stats_path")

    if norm_path is None:

        args = checkpoint.get("args")

        if isinstance(args, dict):
            norm_path = args.get("norm_stats_path")
        elif args is not None:
            norm_path = getattr(
                args, "norm_stats_path", None
            )

    print("Checkpoint normalization path:", norm_path)

    if norm_path:

        path = Path(norm_path)

        if not path.is_absolute():
            path = ROOT / path

        print("Resolved path:", path)
        print("Exists:", path.exists())

    print("\nAvailable normalization files:")

    for path in ROOT.rglob("*norm*stats*"):

        if ".git" not in path.parts:
            print(path.relative_to(ROOT))


def inspect_environment():
    """Report the current runtime environment."""

    print("\nRUNTIME ENVIRONMENT")
    print("-" * 60)

    print("Python:", sys.version)
    print("PyTorch:", torch.__version__)
    print("CUDA build:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())

    print("\nGPU PARTITIONS")
    print("-" * 60)

    try:
        subprocess.run(
            ["sinfo", "-p", "h200,h100,a30"],
            check=False
        )

    except FileNotFoundError:
        print("SLURM sinfo command unavailable.")


def main():

    validate_checkpoint(CHECKPOINT_PATH)

    compute_checksum(CHECKPOINT_PATH)

    checkpoint = inspect_checkpoint(
        CHECKPOINT_PATH
    )

    locate_normalization_stats(checkpoint)

    inspect_environment()

    print("\nCHECKPOINT INSPECTION COMPLETED")


if __name__ == "__main__":
    main()
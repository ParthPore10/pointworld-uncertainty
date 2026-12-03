import sys
import os
import json
import argparse
import random

from contextlib import redirect_stdout
from pathlib import Path
from functools import partial

import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "zero_shots"))

os.chdir(ROOT)


from prepare_sample import (
    load_configuration,
    load_sample,
    sample_robot_points,
    fuse_cameras,
    preprocess,
    validate_sample
)

from workspace import crop_workspace

from dataset_components.collate import (
    custom_collate_fn
)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

SOURCE_DOMAIN = "libero"

NORMALIZATION_DOMAIN = "droid"

DATASET_ROOT = ROOT / "outputs/pointworld_samples"

SPLIT_DIR = ROOT / "outputs/finetuning/splits"

VALID_SPLITS = (
    "train",
    "val",
    "test"
)

EXPECTED_SPLIT_SIZES = {
    "train": 4316,
    "val": 528,
    "test": 552
}


# ============================================================
# LIBERO DATASET
# ============================================================

class LiberoDataset(Dataset):
    """PointWorld-compatible LIBERO dataset."""

    def __init__(
        self,
        sample_paths,
        args,
        workspace_crop=True,
        validate=True
    ):

        self.args = args

        self.workspace_crop = workspace_crop

        self.validate = validate

        self.sample_paths = [
            Path(path).resolve()
            for path in sample_paths
        ]

        if not self.sample_paths:

            raise ValueError(
                "No LIBERO samples provided."
            )

        for path in self.sample_paths:

            if not path.is_file():

                raise FileNotFoundError(path)

        if len(set(self.sample_paths)) != len(
            self.sample_paths
        ):

            raise ValueError(
                "Duplicate sample paths detected."
            )

        print("\nLIBERO DATASET INITIALIZED")

        print("Samples:", len(self.sample_paths))

        print("Workspace crop:", self.workspace_crop)

        print("Source domain:", SOURCE_DOMAIN)

        print(
            "Normalization domain:",
            NORMALIZATION_DOMAIN
        )

    def __len__(self):

        return len(self.sample_paths)

    def __getitem__(self, index):
        """Load a sample with optional diagnostic output."""

        if self.validate:

            return self._prepare_item(index)

        # Suppress verbose preprocessing logs
        # during production training.
        with open(os.devnull, "w") as sink:

            with redirect_stdout(sink):

                return self._prepare_item(index)

    def _prepare_item(self, index):
        """Execute the PointWorld preprocessing pipeline."""

        sample_path = self.sample_paths[index]

        # Load the raw LIBERO sample.
        sample = load_sample(sample_path)

        sample_id = sample["__key__"]

        assert sample["__domain__"] == SOURCE_DOMAIN

        # Preserve temporal point correspondences.
        sample = sample_robot_points(
            sample,
            self.args.max_robot_points
        )

        # Native PointWorld camera fusion.
        sample = fuse_cameras(sample)

        # Remove irrelevant background geometry.
        if self.workspace_crop:

            sample = crop_workspace(sample)

        # Deterministic native preprocessing.
        prepared = preprocess(
            sample,
            self.args
        )

        if self.validate:

            validate_sample(
                prepared,
                self.args
            )

        # Ensure future ground truth exists.
        assert "gt_scene_flows" in prepared

        assert "gt_scene_flows_relative" in prepared

        assert "scene_supervised_mask" in prepared

        # Preserve actual sample identity.
        prepared["__key__"] = sample_id

        # Use pretrained DROID normalization buffers.
        # This does not change LIBERO robot geometry.
        prepared["__domain__"] = NORMALIZATION_DOMAIN

        return prepared


# ============================================================
# SAMPLE DISCOVERY
# ============================================================

def discover_samples(dataset_root=DATASET_ROOT):
    """
    Discover available samples.

    Intended only for debugging and compatibility tests.
    Production training must use fixed manifests.
    """

    dataset_root = Path(dataset_root)

    sample_paths = sorted(
        dataset_root.glob(
            "task_*/demo_*/sample_*.npz"
        )
    )

    return sample_paths


# ============================================================
# MANIFEST LOADING
# ============================================================

def load_split_manifest(split):
    """Load and validate a fixed dataset manifest."""

    if split not in VALID_SPLITS:

        raise ValueError(
            f"Invalid dataset split: {split}"
        )

    manifest_path = (
        SPLIT_DIR / f"{split}_samples.json"
    )

    if not manifest_path.is_file():

        raise FileNotFoundError(
            manifest_path
        )

    with open(manifest_path, "r") as file:

        samples = json.load(file)

    if len(samples) != EXPECTED_SPLIT_SIZES[split]:

        raise ValueError(
            f"Unexpected manifest size for {split}: "
            f"{len(samples)} instead of "
            f"{EXPECTED_SPLIT_SIZES[split]}"
        )

    sample_ids = set()

    sample_paths = set()

    for sample in samples:

        assert sample["split"] == split

        task_id = sample["task_id"]

        demo_id = sample["demo_id"]

        start_frame = sample["start_frame"]

        sample_id = sample["sample_id"]

        expected_id = (
            f"libero_task{task_id}"
            f"_demo{demo_id}_{start_frame}"
        )

        assert sample_id == expected_id, (
            f"Invalid sample ID: {sample_id}"
        )

        sample_path = (
            ROOT / sample["sample_path"]
        ).resolve()

        assert sample_id not in sample_ids, (
            f"Duplicate sample ID: {sample_id}"
        )

        assert sample_path not in sample_paths, (
            f"Duplicate sample path: {sample_path}"
        )

        expected_path = (
            DATASET_ROOT
            / f"task_{task_id:02d}"
            / f"demo_{demo_id:03d}"
            / f"sample_{start_frame:04d}.npz"
        ).resolve()

        assert sample_path == expected_path, (
            f"Unexpected sample path: {sample_path}"
        )

        expected_frames = [
            start_frame + step * 2
            for step in range(11)
        ]

        assert sample["frame_indices"] == (
            expected_frames
        )

        sample_ids.add(sample_id)

        sample_paths.add(sample_path)

    return samples


def validate_manifest_isolation():
    """Prevent demonstration and sample overlap."""

    seen_demos = set()

    seen_samples = set()

    print("\nMANIFEST VALIDATION")

    print("-" * 60)

    for split in VALID_SPLITS:

        manifest = load_split_manifest(split)

        demos = {
            (
                sample["task_id"],
                sample["demo_id"]
            )
            for sample in manifest
        }

        samples = {
            sample["sample_id"]
            for sample in manifest
        }

        assert seen_demos.isdisjoint(demos), (
            f"Demonstration leakage in {split}"
        )

        assert seen_samples.isdisjoint(samples), (
            f"Sample leakage in {split}"
        )

        seen_demos.update(demos)

        seen_samples.update(samples)

        print(
            f"{split.upper():10s} | "
            f"Demonstrations: {len(demos):3d} | "
            f"Samples: {len(samples):4d}"
        )

    assert len(seen_demos) == 500

    assert len(seen_samples) == 5396

    print("Demonstration isolation: PASSED")

    print("Sample isolation: PASSED")

    print("Manifest coverage: PASSED")


def load_split_samples(split):
    """Return sample paths from a fixed dataset split."""

    manifest = load_split_manifest(split)

    sample_paths = []

    missing_paths = []

    for sample in manifest:

        path = (
            ROOT / sample["sample_path"]
        ).resolve()

        if not path.is_file():

            missing_paths.append(path)

        else:

            sample_paths.append(path)

    # Production training requires complete splits.
    if missing_paths:

        raise FileNotFoundError(
            f"{split}: {len(missing_paths)} "
            f"of {len(manifest)} samples are missing. "
            f"First missing file: {missing_paths[0]}"
        )

    print(f"\n{split.upper()} DATASET")

    print("Manifest samples:", len(manifest))

    print("Available samples:", len(sample_paths))

    return sample_paths


# ============================================================
# DATA WORKER INITIALIZATION
# ============================================================

def seed_worker(worker_id):
    """Initialize reproducible data worker seeds."""

    worker_seed = torch.initial_seed() % (2**32)

    np.random.seed(worker_seed)

    random.seed(worker_seed)

    # Prevent CPU thread oversubscription when
    # using multiple data-loading workers.
    torch.set_num_threads(1)


# ============================================================
# DATALOADER CONSTRUCTION
# ============================================================

def build_libero_dataloader(
    sample_paths,
    args,
    batch_size=1,
    shuffle=False,
    num_workers=0,
    validate=True,
    seed=SEED
):
    """Construct a native PointWorld-compatible loader."""

    if batch_size <= 0:

        raise ValueError(
            "Batch size must be positive."
        )

    if num_workers < 0:

        raise ValueError(
            "Number of workers cannot be negative."
        )

    dataset = LiberoDataset(
        sample_paths=sample_paths,
        args=args,
        workspace_crop=True,
        validate=validate
    )

    generator = torch.Generator()

    generator.manual_seed(seed)

    loader_kwargs = {
        "dataset": dataset,

        "batch_size": batch_size,

        "shuffle": shuffle,

        "num_workers": num_workers,

        "collate_fn": partial(
            custom_collate_fn,
            args=args
        ),

        "generator": generator,

        "worker_init_fn": seed_worker,

        "pin_memory": torch.cuda.is_available(),

        "drop_last": False
    }

    if num_workers > 0:

        loader_kwargs.update({

            "persistent_workers": True,

            "prefetch_factor": 2,

            # Avoid forking a process after
            # CUDA has already been initialized.
            "multiprocessing_context": "spawn"
        })

    dataloader = DataLoader(
        **loader_kwargs
    )

    print("\nDATALOADER CONFIGURATION")

    print("Batch size:", batch_size)

    print("Shuffle:", shuffle)

    print("Workers:", num_workers)

    print("Seed:", seed)

    print(
        "Persistent workers:",
        num_workers > 0
    )

    print(
        "Pin memory:",
        loader_kwargs["pin_memory"]
    )

    print("Total batches:", len(dataloader))

    return dataloader


def build_split_dataloader(
    split,
    args,
    batch_size=4,
    num_workers=4,
    validate=False,
    seed=SEED
):
    """Construct a production split-specific dataloader."""

    sample_paths = load_split_samples(split)

    return build_libero_dataloader(
        sample_paths=sample_paths,
        args=args,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        validate=validate,
        seed=seed
    )


# ============================================================
# BATCH VALIDATION
# ============================================================

def validate_batch(batch, args):
    """Check that a batch is suitable for native training."""

    print("\nBATCH VALIDATION")

    print("-" * 60)

    required_keys = [
        "scene_flows",
        "robot_flows",
        "scene_features",
        "robot_features",
        "gt_scene_flows",
        "gt_scene_flows_relative",
        "scene_context_mask",
        "scene_exists",
        "robot_exists",
        "scene_moved_mask",
        "scene_static_mask",
        "scene_supervised_mask",
        "point_weights",
        "__domain__"
    ]

    for key in required_keys:

        assert key in batch, (
            f"Missing required key: {key}"
        )

    for key, value in batch.items():

        if isinstance(value, torch.Tensor):

            print(
                f"{key:35s}",
                tuple(value.shape),
                value.dtype
            )

            if value.is_floating_point():

                assert torch.isfinite(value).all(), (
                    f"Non-finite values in {key}"
                )

    scene = batch["scene_flows"]

    robot = batch["robot_flows"]

    gt = batch["gt_scene_flows"]

    weights = batch["point_weights"]

    context = batch["scene_context_mask"]

    exists = batch["scene_exists"].bool()

    supervised = (
        batch["scene_supervised_mask"].bool()
    )

    B, T, NS, _ = scene.shape

    NR = robot.shape[2]

    assert T == 11

    assert scene.shape == gt.shape

    assert NS <= args.max_scene_points

    assert NR <= args.max_robot_points

    assert batch["scene_features"].shape == (
        B, 1, NS, 31
    )

    assert batch["robot_features"].shape == (
        B, T, NR, 16
    )

    assert all(
        domain == NORMALIZATION_DOMAIN
        for domain in batch["__domain__"]
    )

    # Validate loss supervision.
    assert weights.shape == (B, T, NS)

    assert torch.isfinite(weights).all()

    assert torch.all(weights >= 0)

    assert weights.sum() > 0

    valid_targets = (
        exists
        & supervised
        & ~context.squeeze(-1).bool()
    )

    assert valid_targets.any()

    # No loss should be assigned to context,
    # padding or unsupervised points.
    assert torch.all(
        weights[~valid_targets] == 0
    )

    # Future scene inputs must not contain
    # ground-truth future scene coordinates.
    expected = scene[:, 0:1].expand_as(scene)

    assert torch.allclose(
        scene[exists],
        expected[exists]
    )

    assert torch.allclose(
        scene[:, 0][exists[:, 0]],
        gt[:, 0][exists[:, 0]]
    )

    print("\nVALIDATION RESULTS")

    print("Batch size:", B)

    print("Temporal frames:", T)

    print("Scene points:", NS)

    print("Robot points:", NR)

    print(
        "Valid supervised targets:",
        valid_targets.sum().item()
    )

    print(
        "Total point weight:",
        weights.sum().item()
    )

    print("Feature dimensions: PASSED")

    print("Normalization domain: PASSED")

    print("Numerical validity: PASSED")

    print("Context masking: PASSED")

    print("Loss supervision: PASSED")

    print("\nSample IDs:", batch["__key__"])


# ============================================================
# COMPATIBILITY TEST
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Validate LIBERO training dataset"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=4
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0
    )

    parser.add_argument(
        "--split",
        choices=[
            "train",
            "val",
            "test",
            "debug"
        ],
        default="debug"
    )

    parser.add_argument(
        "--partial",
        action="store_true",
        help=(
            "Allow incomplete manifests exclusively "
            "for dataloader testing."
        )
    )

    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Validate manifests without loading samples."
    )

    cli_args = parser.parse_args()

    if min(
        cli_args.batch_size,
        cli_args.max_samples
    ) <= 0:

        parser.error(
            "Arguments must be positive."
        )

    if cli_args.num_workers < 0:

        parser.error(
            "Number of workers cannot be negative."
        )

    random.seed(SEED)

    np.random.seed(SEED)

    torch.manual_seed(SEED)

    print("Python:", sys.executable)

    print("PyTorch:", torch.__version__)

    validate_manifest_isolation()

    if cli_args.manifest_only:

        print("\nMANIFEST VALIDATION COMPLETED")

        return

    args = load_configuration()

    args.domains = [NORMALIZATION_DOMAIN]

    args.batch_size = cli_args.batch_size

    args.distributed = False

    args.update_norm_stats = False

    if cli_args.split == "debug":

        # Discover generated samples exclusively
        # for compatibility testing.
        sample_paths = discover_samples()

        # Include existing legacy zero-shot samples.
        for start_frame in [30, 50]:

            legacy_path = (
                DATASET_ROOT
                / f"sample_{start_frame:04d}.npz"
            )

            if legacy_path.is_file():

                sample_paths.append(legacy_path)

    elif cli_args.partial:

        # Partial loading is exclusively available
        # through the diagnostic command-line entry.
        manifest = load_split_manifest(
            cli_args.split
        )

        sample_paths = [
            (ROOT / sample["sample_path"]).resolve()

            for sample in manifest

            if (
                ROOT / sample["sample_path"]
            ).is_file()
        ]

        print("\nPARTIAL DATASET TEST")

        print(
            "Expected samples:",
            len(manifest)
        )

        print(
            "Available samples:",
            len(sample_paths)
        )

    else:

        # Complete fixed manifest.
        sample_paths = load_split_samples(
            cli_args.split
        )

    sample_paths = sample_paths[
        :cli_args.max_samples
    ]

    if not sample_paths:

        raise RuntimeError(
            "No available samples to validate."
        )

    print("\nSELECTED SAMPLES")

    for path in sample_paths:

        print(path)

    dataloader = build_libero_dataloader(
        sample_paths=sample_paths,
        args=args,
        batch_size=cli_args.batch_size,
        shuffle=False,
        num_workers=cli_args.num_workers,
        validate=True
    )

    for index, batch in enumerate(dataloader):

        print(f"\nPROCESSING BATCH {index + 1}")

        validate_batch(
            batch,
            args
        )

    print(
        "\nLIBERO TRAINING DATALOADER COMPLETED"
    )


if __name__ == "__main__":

    main()
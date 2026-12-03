
import os
import sys
import json

from pathlib import Path
import argparse
import numpy as np
import torch
from workspace import crop_workspace

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dataset_components.cameras import sample_cameras

from dataset_components.pipeline import (
    apply_release_pipeline_to_sample
)

from pointworld.checkpoint_contract import (
    read_checkpoint_contract
)


CHECKPOINT_PATH = (
    ROOT
    / "pretrained_checkpoints/small-droid/model-best.pt"
)


OUTPUT_DIR = ROOT / "outputs/zero_shots"

SEED = 42

SOURCE_DOMAIN = "libero"

NORMALIZATION_DOMAIN = "droid"


def load_configuration():
    """Load the original checkpoint configuration."""

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    model_contract, data_contract = (
        read_checkpoint_contract(
            checkpoint,
            context="zero-shot checkpoint"
        )
    )

    args = checkpoint["args"]

    for key, value in model_contract.items():
        setattr(args, key, value)

    args.deterministic_train = False
    args.deterministic_data = True
    args.update_norm_stats = False
    args.seed = SEED

    norm_path = Path(args.norm_stats_path)

    if not norm_path.is_absolute():
        norm_path = ROOT / norm_path

    args.norm_stats_path = str(norm_path)

    assert (norm_path / "norm_stats.json").is_file()

    assert NORMALIZATION_DOMAIN in data_contract["domains"]

    assert args.context_horizon == 1
    assert args.pred_horizon == 10

    print("\nCHECKPOINT CONFIGURATION")

    print("Training domains:", data_contract["domains"])
    print("Source domain:", SOURCE_DOMAIN)
    print("Normalization domain:", NORMALIZATION_DOMAIN)
    print("Normalization path:", args.norm_stats_path)

    print("Grid size:", args.grid_size)
    print("Max scene points:", args.max_scene_points)
    print("Max robot points:", args.max_robot_points)

    del checkpoint

    return args


def load_sample(sample_path):
    """Load the intermediate LIBERO sample."""

    with np.load(
        sample_path,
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

    assert sample["__domain__"] == SOURCE_DOMAIN

    print("\nRAW SAMPLE")

    print("Sample ID:", sample["__key__"])
    print("Frame indices:", sample["frame_indices"])
    print("Robot flows:", sample["robot_flows"].shape)

    return sample


def sample_robot_points(sample, max_points):
    """Apply a deterministic robot surface-point budget."""

    count = sample["robot_flows"].shape[1]

    if count <= max_points:
        return sample

    rng = np.random.default_rng(SEED)

    indices = np.sort(
        rng.choice(
            count,
            size=max_points,
            replace=False
        )
    )

    for key in [
        "robot_flows",
        "robot_normals",
        "robot_colors"
    ]:

        sample[key] = sample[key][:, indices].copy()

    print("\nROBOT POINT SAMPLING")

    print("Before:", count)
    print("After:", len(indices))

    return sample


def fuse_cameras(sample):
    """Use PointWorld's native multi-camera fusion."""

    sample = sample_cameras(
        sample,
        min_num_cameras=2,
        max_num_cameras=2,
        deterministic=True,
        seed=SEED
    )

    print("\nCAMERA FUSION")

    print("Scene flows:", sample["scene_flows"].shape)
    print("Scene normals:", sample["scene_normals"].shape)
    print("Scene colors:", sample["scene_colors"].shape)

    print("Visibility:", sample["scene_visibility"].shape)

    return sample


def preprocess(sample, args):
    """Apply the official PointWorld test-time pipeline."""

    prepared = apply_release_pipeline_to_sample(
        sample=sample,
        domain=SOURCE_DOMAIN,
        mode="test",
        args=args,
        has_bimanual_robot=False,
        rank=0,
        include_scene_data=True,
        skip_scene_sampling=False
    )

    return prepared


def validate_sample(sample, args):
    """Validate dimensions, numerical values and context masks."""

    print("\nPREPROCESSED SAMPLE")

    for key, value in sample.items():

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

        else:

            print(f"{key:35s}", value)

    scene = sample["scene_flows"]
    robot = sample["robot_flows"]

    gt = sample["gt_scene_flows"]

    context = sample["scene_context_mask"]

    num_frames = (
        args.context_horizon + args.pred_horizon
    )

    assert scene.shape[0] == num_frames
    assert robot.shape[0] == num_frames

    assert 0 < scene.shape[1] <= args.max_scene_points

    assert 0 < robot.shape[1] <= args.max_robot_points

    assert scene.shape == gt.shape

    assert sample["scene_features"].shape == (
        1, scene.shape[1], 31
    )

    assert sample["robot_features"].shape == (
        num_frames, robot.shape[1], 16
    )

    assert torch.all(context[0] == 1)

    assert torch.all(context[1:] == 0)

    # Future scene observations must remain hidden.
    expected = scene[0:1].expand_as(scene)

    assert torch.allclose(scene, expected)

    # Ground truth at the initial frame must agree.
    assert torch.allclose(scene[0], gt[0])

    print("\nVALIDATION RESULTS")

    print("Temporal dimensions: PASSED")
    print("Point budgets: PASSED")
    print("Feature dimensions: PASSED")
    print("Numerical validity: PASSED")
    print("Context masking: PASSED")

    movement = torch.linalg.vector_norm(
        gt - gt[0:1],
        dim=-1
    )

    moved = movement.amax(dim=0) > 0.005

    print("Scene points:", scene.shape[1])
    print("Robot points:", robot.shape[1])

    print("Moving points (>5 mm):", moved.sum().item())

    print(
        "Maximum scene displacement (m):",
        movement.max().item()
    )


def save_sample(sample, args, frame_indices,sample_path,start_frame):
    """Save tensors and reproducibility metadata."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / f"prepared_sample_{start_frame:04d}_workspace.pt"
    )

    torch.save(sample, output_path)

    metadata = {
        "source_domain": SOURCE_DOMAIN,
        "normalization_domain": NORMALIZATION_DOMAIN,
        "checkpoint": str(CHECKPOINT_PATH),
        "normalization_path": args.norm_stats_path,
        "source_sample": str(sample_path),
        "frame_indices": frame_indices,
        "seed": SEED,
        "context_horizon": args.context_horizon,
        "prediction_horizon": args.pred_horizon,
        "grid_size": args.grid_size,
        "max_scene_points": args.max_scene_points,
        "max_robot_points": args.max_robot_points,
        "normalization_updated": False,
        "model_weights_updated": False,
        "experiment": "compatibility_smoke_test"
    }

    metadata_path = (
        OUTPUT_DIR / f"prepared_sample_{start_frame:04d}_workspace.json"
    )

    with open(metadata_path, "w") as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\nSAVED OUTPUTS")

    print(output_path)
    print(metadata_path)


def main():

    parser = argparse.ArgumentParser(
        description="Prepare LIBERO samples for PointWorld"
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
        ROOT
        / "outputs/pointworld_samples"
        / f"sample_{start_frame:04d}.npz"
    )

    if not sample_path.is_file():
        raise FileNotFoundError(
            f"Sample not found: {sample_path}"
        )

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print("Python executable:", sys.executable)
    print("Python version:", sys.version)
    print("PyTorch:", torch.__version__)

    print("Start frame:", start_frame)
    print("Input sample:", sample_path)

    args = load_configuration()

    sample = load_sample(sample_path)

    frame_indices = sample["frame_indices"].tolist()

    assert frame_indices[0] == start_frame

    sample = sample_robot_points(
        sample,
        args.max_robot_points
    )

    sample = fuse_cameras(sample)

    sample = crop_workspace(sample)

    prepared = preprocess(sample, args)

    validate_sample(prepared, args)

    save_sample(
        prepared,
        args,
        frame_indices,
        sample_path,
        start_frame
    )

    print("\nSAMPLE PREPARATION COMPLETED")


if __name__ == "__main__":
    main()
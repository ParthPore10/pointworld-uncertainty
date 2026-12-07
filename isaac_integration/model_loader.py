"""
PointWorld - Isaac Sim Model Loader.

Loads the fine-tuned PointWorld checkpoint
using the existing inference pipeline.
"""

import sys
import gc
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))


from zero_shots.run_inference import (
    setup_environment,
    load_checkpoint,
    initialize_model
)

from ptv3.attention_backend import ATTENTION_BACKEND


CHECKPOINT_PATH = (
    ROOT
    / "checkpoints"
    / "pointworld"
    / "model-best.pt"
)

NORM_STATS_PATH = (
    ROOT
    / "stats"
    / "droid"
)


class IsaacPointWorldModel:

    def __init__(self):

        self.device = torch.device("cuda:0")

        self.model = None

        self.args = None

    # ========================================================
    # MODEL INITIALIZATION
    # ========================================================

    def setup(self):

        setup_environment()

        print("\nAttention backend:", ATTENTION_BACKEND)

        checkpoint, self.args = load_checkpoint(
            CHECKPOINT_PATH
        )

        # Override the Linux normalization path
        # stored in the checkpoint.

        self.args.norm_stats_path = str(
            NORM_STATS_PATH
        )

        print("\nMODEL CONFIGURATION")

        print("Backbone:", self.args.ptv3_size)

        print("Patch size:", self.args.ptv3_patch_size)

        print("Prediction horizon:", self.args.pred_horizon)

        print("Max scene points:", self.args.max_scene_points)

        print("Max robot points:", self.args.max_robot_points)

        print("Grid size:", self.args.grid_size)

        print("Normalization path:", self.args.norm_stats_path)

        # ====================================================
        # VALIDATE NORMALIZATION STATISTICS
        # ====================================================

        norm_file = (
            Path(self.args.norm_stats_path)
            / "norm_stats.json"
        )

        if not norm_file.is_file():

            raise FileNotFoundError(
                f"Normalization file not found: {norm_file}"
            )

        print(
            "Normalization file verified:",
            norm_file
        )

        # ====================================================
        # MODEL FEATURE DIMENSIONS
        # ====================================================

        # Feature dimension descriptors.
        # Used only for model initialization.
        # These are NOT inference observations.

        feature_metadata = {

            "scene_features": torch.empty(
                (1, 31)
            ),

            "robot_features": torch.empty(
                (1, 16)
            )
        }

        # ====================================================
        # LOAD TRAINED POINTWORLD MODEL
        # ====================================================

        self.model = initialize_model(

            checkpoint,

            self.args,

            feature_metadata
        )

        # Release checkpoint from CPU memory.

        del checkpoint

        gc.collect()

        torch.cuda.empty_cache()

        torch.cuda.synchronize()

        # ====================================================
        # MODEL DIAGNOSTICS
        # ====================================================

        print("\n" + "=" * 60)

        print("POINTWORLD MODEL READY")

        print("Checkpoint:", CHECKPOINT_PATH)

        print("Device:", self.device)

        print(
            "Parameters:",
            f"{sum(p.numel() for p in self.model.parameters()):,}"
        )

        print(
            "Training mode:",
            self.model.training
        )

        print(
            "GPU allocated (GiB):",
            round(
                torch.cuda.memory_allocated()
                / 1024 ** 3,
                3
            )
        )

        free, total = torch.cuda.mem_get_info()

        print(
            "GPU free (GiB):",
            round(free / 1024 ** 3, 3)
        )

        print(
            "GPU total (GiB):",
            round(total / 1024 ** 3, 3)
        )

        print("=" * 60)

        return self.model, self.args

    # ========================================================
    # INFERENCE
    # ========================================================

    @torch.inference_mode()
    def predict(self, batch):

        if self.model is None:

            raise RuntimeError(
                "Initialize PointWorld first"
            )

        model_inputs = {}

        # Transfer input tensors to the GPU.

        for key, value in batch.items():

            if isinstance(value, torch.Tensor):

                value = value.to(self.device)

            model_inputs[key] = value

        # Execute PointWorld inference.

        outputs = self.model(

            model_inputs,

            training=False
        )

        # Validate numerical stability.

        if outputs.get("_has_nan_outputs", False):

            raise RuntimeError(
                "PointWorld produced NaN outputs"
            )

        for key, value in outputs.items():

            if isinstance(value, torch.Tensor):

                if not torch.isfinite(value).all():

                    raise RuntimeError(
                        f"Invalid model output: {key}"
                    )

        return outputs


# ============================================================
# MAIN
# ============================================================

def main():

    pointworld = IsaacPointWorldModel()

    pointworld.setup()

    print("\nMODEL LOADING TEST: PASSED")


if __name__ == "__main__":

    main()
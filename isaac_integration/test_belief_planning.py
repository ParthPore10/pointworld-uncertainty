"""Test PointWorld POMDP planning with reconstructed hidden geometry."""

import sys
import json

from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "zero_shots"))

from planning.belief import ParticleBelief

from batch_builder import IsaacBatchBuilder

from pomdp_adapter import run_isaac_pomdp

from run_inference import (
    setup_environment,
    load_checkpoint,
    initialize_model
)


INPUT_PATH = (
    ROOT
    / "outputs/isaac/belief_test"
    / "belief_conditioned_observation.npz"
)

CHECKPOINT_PATH = (
    ROOT
    / "checkpoints/pointworld/model-best.pt"
)

OUTPUT_PATH = (
    ROOT
    / "outputs/isaac/belief_test"
    / "pomdp_result.json"
)


def main():

    setup_environment()

    if not INPUT_PATH.exists():

        raise FileNotFoundError(INPUT_PATH)

    with np.load(
        INPUT_PATH,
        allow_pickle=False
    ) as data:

        sample = {
            key: data[key].copy()
            for key in data.files
        }

    object_points = sample.pop(
        "observed_object_points"
    )

    particles = sample.pop(
        "belief_particles"
    )

    weights = sample.pop(
        "belief_weights"
    )

    belief_mean = sample.pop(
        "belief_mean"
    )

    sample.pop(
        "belief_covariance",
        None
    )

    for key in ("__key__", "__domain__"):

        sample[key] = str(
            sample[key].item()
        )

    belief = ParticleBelief(
        initial_position=belief_mean,
        num_particles=len(particles),
        seed=42
    )

    belief.particles = particles.copy()

    belief.weights = weights.copy()

    print("\nRESTORED PARTICLE BELIEF")

    print("-" * 60)

    print("Belief mean:", belief.mean)

    print(
        "Uncertainty (mm):",
        belief.uncertainty * 1000
    )

    print(
        "Reconstructed object points:",
        len(object_points)
    )

    # Use the original visually estimated pick position
    # to define the transport destination.

    initial_path = (
        INPUT_PATH.parent
        / "initial_observation.npz"
    )

    with np.load(
        initial_path,
        allow_pickle=False
    ) as initial_data:

        initial_points = initial_data[
            "observed_object_points"
        ]

        initial_center = (
            initial_points.min(axis=0)
            + initial_points.max(axis=0)
        ) / 2.0

    goal = belief.mean.copy()

    goal[0] = initial_center[0]

    goal[1] = initial_center[1] + 0.20

    # Maintain the current estimated lift height.

    print("Transport goal:", goal)

    # Load fine-tuned PointWorld.

    checkpoint, args = load_checkpoint(
        str(CHECKPOINT_PATH)
    )

    args.norm_stats_path = str(
        ROOT / "stats/droid"
    )

    builder = IsaacBatchBuilder(
        observation=sample,
        args=args,
        object_points=object_points,
        device="cuda:0",
        action_scale=0.5,
        frames_per_action=5
    )

    model = initialize_model(
        checkpoint,
        args,
        builder.reference
    )

    model.eval()

    del checkpoint

    # ========================================================
    # PLAN UNDER MISSING OBSERVATIONS
    # ========================================================

    action, motion, metrics = run_isaac_pomdp(
        model=model,
        builder=builder,
        belief=belief,
        goal=goal,
        currently_visible=False,
        horizon=2,
        max_evaluations=64
    )

    result = {

        "object_visible": False,

        "belief_mean":
            belief.mean.tolist(),

        "belief_uncertainty_mm":
            belief.uncertainty * 1000,

        "goal":
            goal.tolist(),

        "selected_action":
            action,

        "predicted_motion_mm":
            (motion * 1000).tolist(),

        "planning_metrics":
            metrics
    }

    with open(OUTPUT_PATH, "w") as file:

        json.dump(
            result,
            file,
            indent=4
        )

    print("\n" + "=" * 60)

    print("BELIEF-CONDITIONED PLANNING RESULTS")

    print("=" * 60)

    print("Object visible: False")

    print("Selected action:", action)

    print(
        "Predicted motion (mm):",
        motion * 1000
    )

    print(
        "Selected object points:",
        builder.point_mask.sum().item()
    )

    print("Results:", OUTPUT_PATH)

    if not metrics:

        raise RuntimeError(
            "No feasible PointWorld planning result."
        )

    print("BELIEF-CONDITIONED PLANNING TEST: PASSED")


if __name__ == "__main__":

    main()
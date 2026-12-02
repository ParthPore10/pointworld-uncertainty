"""PointWorld deterministic, uncertainty and belief-aware planning."""

import sys
import time
import copy
import argparse

from pathlib import Path
from contextlib import redirect_stdout

import os
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "zero_shots"))


from prepare_sample import load_sample

from run_inference import (
    setup_environment,
    load_checkpoint,
    initialize_model
)

from planning.actions import propose_actions
from planning.batch_builder import PointWorldBatchBuilder
from planning.pointworld import PointWorldEvaluator
from planning.belief import ParticleBelief

from planning.search import (
    Evaluation,
    SearchConfig,
    beam_search
)


class UncertaintyAwareGoal:

    def __init__(
        self,
        target,
        point_mask,
        initial_scene,
        belief=None,
        process_std=0.005
    ):

        self.target = target
        self.point_mask = point_mask
        self.belief = belief
        self.process_std = process_std

        self.initial_centroid = (
            initial_scene[point_mask]
            .mean(dim=0)
            .detach()
            .cpu()
            .numpy()
        )

        self.metrics = {}

    def __call__(
        self,
        prefix,
        output,
        batch,
        endpoint
    ):

        prediction = output["scene_flows"][
            0, endpoint
        ]

        mask = self.point_mask

        if prediction.shape != self.target.shape:

            raise ValueError(
                "Scene correspondence mismatch"
            )

        if not batch["scene_exists"][0, 0, mask].all():

            return Evaluation(
                heuristic=0.0,
                feasible=False
            )

        predicted_points = prediction[mask]
        target_points = self.target[mask]

        # Nominal PointWorld goal distance.
        nominal_distance = torch.linalg.vector_norm(
            predicted_points - target_points,
            dim=-1
        ).mean().item()

        distance = nominal_distance

        belief_uncertainty = None

        # Native PointWorld uncertainty.
        log_var = output["log_var"][
            0, endpoint, mask
        ].float()

        if not torch.isfinite(log_var).all():

            return Evaluation(
                heuristic=0.0,
                feasible=False
            )

        uncertainty = torch.exp(
            0.5 * log_var.clamp(-20, 20)
        ).mean().item()

        # Belief-aware candidate evaluation.
        if self.belief is not None:

            predicted_centroid = (
                predicted_points
                .mean(dim=0)
                .detach()
                .cpu()
                .numpy()
            )

            displacement = (
                predicted_centroid
                - self.initial_centroid
            )

            # Candidate evaluation must not alter
            # the persistent belief.
            candidate_belief = copy.deepcopy(
                self.belief
            )

            # Propagate particles using PointWorld
            # predicted displacement.
            candidate_belief.predict(
                displacement=displacement,
                process_std=(
                    self.process_std
                    * np.sqrt(endpoint)
                )
            )

            # Each particle represents a plausible
            # location of the predicted region.
            offsets = (
                candidate_belief.particles
                - predicted_centroid
            )

            offsets = torch.as_tensor(
                offsets,
                dtype=predicted_points.dtype,
                device=prediction.device
            )

            weights = torch.as_tensor(
                candidate_belief.weights,
                dtype=predicted_points.dtype,
                device=prediction.device
            )

            # Translate the predicted geometry
            # according to each particle hypothesis.
            #
            # Shape:
            # (particles, selected_points, 3)
            particle_predictions = (
                predicted_points.unsqueeze(0)
                + offsets.unsqueeze(1)
            )

            particle_distances = (
                torch.linalg.vector_norm(
                    particle_predictions
                    - target_points.unsqueeze(0),
                    dim=-1
                ).mean(dim=1)
            )

            # Expected goal distance under belief.
            distance = torch.sum(
                weights * particle_distances
            ).item()

            belief_uncertainty = (
                candidate_belief.uncertainty
            )

        self.metrics[tuple(prefix)] = {
            "nominal_distance": nominal_distance,
            "expected_distance": distance,
            "uncertainty": uncertainty,
            "belief_uncertainty": belief_uncertainty
        }

        return Evaluation(
            heuristic=distance,
            path_cost=0.001 * len(prefix),
            risk=uncertainty,
            feasible=True,
            reached_goal=False
        )


def run_planning(
    evaluator,
    scorer,
    risk_weight,
    horizon,
    beam_width
):

    config = SearchConfig(
        horizon=horizon,
        beam_width=beam_width,
        max_evaluations=64,
        heuristic_weight=1.0,
        risk_weight=risk_weight
    )

    torch.cuda.synchronize()

    start = time.perf_counter()

    result = beam_search(
        propose_actions=propose_actions,
        evaluate=evaluator,
        config=config
    )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    print("\nPLANNING RESULTS")
    print("-" * 60)

    print("Risk weight:", risk_weight)

    print("Status:", result.status)

    print("Evaluations:", result.evaluations)

    print(f"Planning latency: {elapsed:.3f}s")

    if result.best is None:

        print("No feasible candidate")

        return result

    print("Selected sequence:", result.best.actions)

    print("First action:", result.first_action)

    metrics = scorer.metrics[
        tuple(result.best.actions)
    ]

    print(
        "Nominal goal distance (mm):",
        metrics["nominal_distance"] * 1000
    )

    print(
        "Expected goal distance (mm):",
        metrics["expected_distance"] * 1000
    )

    print(
        "Uncertainty proxy:",
        metrics["uncertainty"]
    )

    if metrics["belief_uncertainty"] is not None:

        print(
            "Belief uncertainty (mm):",
            metrics["belief_uncertainty"] * 1000
        )

    print("Score:", result.best.score)

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sample",
        default=(
            "outputs/pointworld_samples/"
            "task_05/demo_020/sample_0050.npz"
        )
    )

    parser.add_argument(
        "--horizon",
        type=int,
        default=2
    )

    parser.add_argument(
        "--beam-width",
        type=int,
        default=3
    )

    parser.add_argument(
        "--risk-weight",
        type=float,
        default=0.01
    )

    parser.add_argument(
        "--particles",
        type=int,
        default=128
    )

    parser.add_argument(
        "--initial-std",
        type=float,
        default=0.005
    )

    parser.add_argument(
        "--process-std",
        type=float,
        default=0.005
    )

    cli = parser.parse_args()

    setup_environment()

    checkpoint, args = load_checkpoint(cli_args.checkpoint)

    observation = load_sample(
        ROOT / cli.sample
    )

    builder = PointWorldBatchBuilder(
        observation=observation,
        args=args,
        device="cuda:0",
        step_size=0.02
    )

    # Reference observation.
    reference, _ = builder(("hold",))

    model = initialize_model(
        checkpoint,
        args,
        reference
    )

    del checkpoint

    model.eval()

    initial_scene = reference[
        "scene_flows"
    ][0, 0].clone()

    robot_points = reference[
        "robot_flows"
    ][0, 0]

    # Select scene points near the gripper.
    distances = torch.cdist(
        initial_scene,
        robot_points
    ).amin(dim=1)

    valid = reference[
        "scene_exists"
    ][0, 0].bool()

    point_mask = (
        (distances < 0.08) & valid
    )

    if not point_mask.any():

        raise RuntimeError(
            "No scene points near the gripper"
        )

    print(
        "\nSelected scene points:",
        point_mask.sum().item()
    )

    # Synthetic target: translate selected
    # scene points by 4 cm along X.
    target = initial_scene.clone()

    target[point_mask, 0] += 0.04

    initial_centroid = (
        initial_scene[point_mask]
        .mean(dim=0)
        .detach()
        .cpu()
        .numpy()
    )

    # Initialize persistent particle belief.
    belief = ParticleBelief(
        initial_position=initial_centroid,
        num_particles=cli.particles,
        initial_std=cli.initial_std,
        seed=42
    )

    print("\nINITIAL BELIEF")
    print("-" * 60)

    print("Particles:", belief.num_particles)

    print("Belief mean:", belief.mean)

    print(
        "Initial belief uncertainty (mm):",
        belief.uncertainty * 1000
    )

    def build_checked_batch(prefix):

        # Suppress repetitive preprocessing logs.
        with open(os.devnull, "w") as devnull:

            with redirect_stdout(devnull):

                batch, endpoint = builder(prefix)

        torch.testing.assert_close(
            batch["scene_flows"][0, 0],
            initial_scene,
            rtol=0,
            atol=1e-6
        )

        return batch, endpoint

    def make_evaluator(active_belief=None):

        scorer = UncertaintyAwareGoal(
            target=target,
            point_mask=point_mask,
            initial_scene=initial_scene,
            belief=active_belief,
            process_std=cli.process_std
        )

        evaluator = PointWorldEvaluator(
            model=model,
            build_batch=build_checked_batch,
            score=scorer
        )

        return evaluator, scorer

    # Configuration 1:
    # Deterministic planning.

    print("\nDETERMINISTIC PLANNING")

    evaluator, scorer = make_evaluator()

    deterministic = run_planning(
        evaluator=evaluator,
        scorer=scorer,
        risk_weight=0.0,
        horizon=cli.horizon,
        beam_width=cli.beam_width
    )

    # Configuration 2:
    # Uncertainty-aware planning.

    print("\nUNCERTAINTY-AWARE PLANNING")

    evaluator, scorer = make_evaluator()

    uncertainty_aware = run_planning(
        evaluator=evaluator,
        scorer=scorer,
        risk_weight=cli.risk_weight,
        horizon=cli.horizon,
        beam_width=cli.beam_width
    )

    # Configuration 3:
    # Belief and uncertainty-aware planning.

    print("\nBELIEF-AWARE PLANNING")

    evaluator, scorer = make_evaluator(
        active_belief=belief
    )

    belief_aware = run_planning(
        evaluator=evaluator,
        scorer=scorer,
        risk_weight=cli.risk_weight,
        horizon=cli.horizon,
        beam_width=cli.beam_width
    )

    print("\nCOMPARISON")
    print("=" * 60)

    print(
        "Deterministic action:",
        deterministic.first_action
    )

    print(
        "Uncertainty-aware action:",
        uncertainty_aware.first_action
    )

    print(
        "Belief-aware action:",
        belief_aware.first_action
    )

    print(
        "Belief changes action:",
        belief_aware.first_action
        != uncertainty_aware.first_action
    )


if __name__ == "__main__":
    main()
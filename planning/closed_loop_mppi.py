"""MPPI integration with the existing PointWorld closed-loop planner."""

import sys
import time
import argparse

from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "zero_shots"))

from planning import closed_loop as base

from planning.mppi import MPPIConfig, mppi_search

from planning.actions import propose_actions

from planning.pointworld import PointWorldEvaluator


# ============================================================
# PRESERVE EXISTING IMPLEMENTATION
# ============================================================

original_plan_action = base.plan_action

original_parse_arguments = base.parse_arguments


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        add_help=False
    )

    parser.add_argument(
        "--planner",
        choices=["beam", "pomdp", "mppi"],
        default="mppi"
    )

    parser.add_argument(
        "--mppi-samples",
        type=int,
        default=64
    )

    parser.add_argument(
        "--mppi-iterations",
        type=int,
        default=3
    )

    parser.add_argument(
        "--mppi-temperature",
        type=float,
        default=0.05
    )

    parser.add_argument(
        "--mppi-max-evaluations",
        type=int,
        default=64
    )

    extra, remaining = parser.parse_known_args()

    original_argv = sys.argv.copy()

    try:

        sys.argv = [
            original_argv[0],
            *remaining,
            "--planner",
            (
                "beam"
                if extra.planner == "mppi"
                else extra.planner
            )
        ]

        args = original_parse_arguments()

    finally:

        sys.argv = original_argv

    args.planner = extra.planner

    args.mppi_samples = extra.mppi_samples

    args.mppi_iterations = extra.mppi_iterations

    args.mppi_temperature = extra.mppi_temperature

    args.mppi_max_evaluations = (
        extra.mppi_max_evaluations
    )

    # Validate MPPI configuration.

    MPPIConfig(
        horizon=args.horizon,
        num_samples=args.mppi_samples,
        iterations=args.mppi_iterations,
        temperature=args.mppi_temperature,
        max_evaluations=args.mppi_max_evaluations
    )

    return args


# ============================================================
# UNIFIED PLANNING INTERFACE
# ============================================================

def plan_action(
    model,
    builder,
    reference,
    point_mask,
    goal_world,
    shift,
    belief,
    args,
    object_center_world,
    forced_action=None,
    current_stage=None,
    currently_visible=True
):

    use_mppi = (
        args.planner == "mppi"
        and current_stage == "TRANSPORT"
        and forced_action is None
    )

    # Preserve existing beam, POMDP and forced-action logic.

    if not use_mppi:

        return original_plan_action(
            model=model,
            builder=builder,
            reference=reference,
            point_mask=point_mask,
            goal_world=goal_world,
            shift=shift,
            belief=belief,
            args=args,
            object_center_world=object_center_world,
            forced_action=forced_action,
            current_stage=current_stage,
            currently_visible=currently_visible
        )

    # ========================================================
    # INITIAL SCENE
    # ========================================================

    initial_scene = reference[
        "scene_flows"
    ][0, 0].clone()

    surface_centroid = initial_scene[
        point_mask
    ].mean(dim=0)

    object_center_model = torch.as_tensor(
        np.asarray(object_center_world) + shift,
        dtype=initial_scene.dtype,
        device=initial_scene.device
    )

    goal_model = torch.as_tensor(
        np.asarray(goal_world) + shift,
        dtype=initial_scene.dtype,
        device=initial_scene.device
    )

    surface_offset = (
        surface_centroid - object_center_model
    )

    required_displacement = (
        goal_model - object_center_model
    )

    target = initial_scene.clone()

    target[point_mask] += required_displacement

    # ========================================================
    # OPTIONAL BELIEF STATE
    # ========================================================

    active_belief = None

    if args.mode == "belief":

        active_belief = base.copy.deepcopy(
            belief
        )

        offset_numpy = (
            surface_offset
            .detach()
            .cpu()
            .numpy()
        )

        active_belief.particles += (
            shift + offset_numpy
        )

    # ========================================================
    # POINTWORLD BATCH CONSTRUCTION
    # ========================================================

    def build_checked_batch(prefix):

        with open(base.os.devnull, "w") as devnull:

            with base.redirect_stdout(devnull):

                batch, endpoint = builder(
                    prefix
                )

        torch.testing.assert_close(
            batch["scene_flows"][0, 0],
            initial_scene,
            rtol=0,
            atol=1e-6
        )

        return batch, endpoint

    # ========================================================
    # TRAJECTORY COST FUNCTION
    # ========================================================

    scorer = base.ClosedLoopGoal(
        target=target,
        point_mask=point_mask,
        initial_scene=initial_scene,
        belief=active_belief,
        process_std=args.process_std
    )

    evaluator = PointWorldEvaluator(
        model=model,
        build_batch=build_checked_batch,
        score=scorer
    )

    risk_weight = (
        0.0
        if args.mode == "deterministic"
        else args.risk_weight
    )

    # ========================================================
    # ACTION SPACE
    # ========================================================

    def available_actions(prefix):

        actions = tuple(
            propose_actions(prefix)
        )

        if currently_visible:

            return actions

        allowed = {
            "forward",
            "backward",
            "left",
            "right",
            "hold"
        }

        return tuple(
            action
            for action in actions
            if action in allowed
        )

    # ========================================================
    # MPPI CONFIGURATION
    # ========================================================

    config = MPPIConfig(
        horizon=args.horizon,
        num_samples=args.mppi_samples,
        iterations=args.mppi_iterations,
        temperature=args.mppi_temperature,
        momentum=0.9,
        exploration=0.1,
        max_evaluations=args.mppi_max_evaluations,
        risk_weight=risk_weight,
        seed=42
    )

    # ========================================================
    # MPPI OPTIMIZATION
    # ========================================================

    if torch.cuda.is_available():

        torch.cuda.synchronize()

    start_time = time.perf_counter()

    result = mppi_search(
        propose_actions=available_actions,
        evaluate=evaluator,
        config=config
    )

    if torch.cuda.is_available():

        torch.cuda.synchronize()

    latency = (
        time.perf_counter() - start_time
    )

    # ========================================================
    # FAILURE HANDLING
    # ========================================================

    if result.best is None:

        print(
            "MPPI found no feasible trajectory"
        )

        return (
            "hold",
            np.zeros(3, dtype=np.float32),
            {}
        )

    # ========================================================
    # SELECT OPTIMAL TRAJECTORY
    # ========================================================

    sequence = tuple(
        result.best.actions
    )

    action = result.first_action

    predicted_motion = np.asarray(
        scorer.first_step_motion[sequence],
        dtype=np.float32
    )

    # ========================================================
    # METRICS
    # ========================================================

    metrics = dict(
        scorer.metrics[sequence]
    )

    metrics.update({

        "planner": "mppi",

        "status": result.status,

        "selected_action": action,

        "selected_sequence": list(sequence),

        "planning_latency": float(latency),

        "transition_evaluations": int(
            result.evaluations
        ),

        "pointworld_inference_calls": int(
            result.evaluations
        ),

        "score": float(
            result.best.score
        ),

        "horizon": args.horizon,

        "num_samples": args.mppi_samples,

        "iterations": args.mppi_iterations,

        "temperature": args.mppi_temperature,

        "currently_visible": bool(
            currently_visible
        ),

        "predicted_motion": (
            predicted_motion.tolist()
        )
    })

    # ========================================================
    # LOGGING
    # ========================================================

    print("\nMPPI PLANNING RESULTS")

    print("-" * 60)

    print(
        "Selected sequence:",
        sequence
    )

    print(
        "Selected action:",
        action
    )

    print(
        "Trajectory cost:",
        result.best.score
    )

    print(
        "Unique PointWorld evaluations:",
        result.evaluations
    )

    print(
        f"Planning latency: {latency:.3f}s"
    )

    print(
        "Predicted object motion (mm):",
        predicted_motion * 1000
    )

    return (
        action,
        predicted_motion,
        metrics
    )


# ============================================================
# MAIN
# ============================================================

def main():

    base.parse_arguments = parse_arguments

    base.plan_action = plan_action

    try:

        base.main()

    finally:

        base.parse_arguments = (
            original_parse_arguments
        )

        base.plan_action = (
            original_plan_action
        )


if __name__ == "__main__":

    main()
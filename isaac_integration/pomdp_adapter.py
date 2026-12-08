"""Reliability-aware PointWorld POMDP transitions for Isaac."""

import sys
import time

from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from planning.pomdp_adapter import (
    PointWorldTransitionAdapter,
    make_action_proposal,
    synchronize_model
)

from planning.pomdp import (
    POMDPConfig,
    Transition,
    ScenarioPOMDP
)

from planning.search import Evaluation


# ============================================================
# RELIABILITY-AWARE TRANSITION ADAPTER
# ============================================================

class IsaacTransitionAdapter(PointWorldTransitionAdapter):

    def __init__(
        self,
        model,
        build_batch,
        point_mask,
        frames_per_action=5,
        proprioception_weight=0.7
    ):

        self.frames_per_action = int(
            frames_per_action
        )

        self.proprioception_weight = float(
            proprioception_weight
        )

        if not 0 <= self.proprioception_weight <= 1:

            raise ValueError(
                "Invalid proprioception weight"
            )

        # Preserve raw PointWorld predictions separately.
        #
        # The execution filter must receive the original
        # prediction, not the already-fused transition.

        self.raw_predictions = {}

        super().__init__(
            model=model,
            build_batch=build_batch,
            point_mask=point_mask
        )


    # ========================================================
    # SCORE CANDIDATE TRANSITION
    # ========================================================

    def score_transition(
        self,
        prefix,
        output,
        batch,
        endpoint
    ):

        prefix = tuple(prefix)

        expected_endpoint = (
            len(prefix) * self.frames_per_action
        )

        if endpoint != expected_endpoint:

            raise ValueError(
                "Incorrect Isaac action endpoint"
            )

        scene = output["scene_flows"]

        mask = self.point_mask.to(
            scene.device
        )

        exists = batch[
            "scene_exists"
        ][0, 0].to(scene.device).bool()

        if not exists[mask].all():

            return Evaluation(
                0.0,
                feasible=False
            )

        # ====================================================
        # POINTWORLD OBJECT MOTION
        # ====================================================

        initial_points = batch[
            "scene_flows"
        ][0, 0, mask].float()

        previous_endpoint = (
            endpoint - self.frames_per_action
        )

        if previous_endpoint == 0:

            previous_points = initial_points

        else:

            previous_points = scene[
                0,
                previous_endpoint,
                mask
            ].float()

        predicted_points = scene[
            0,
            endpoint,
            mask
        ].float()

        raw_displacement = (

            predicted_points - previous_points

        ).mean(dim=0)

        cumulative_displacement = (

            predicted_points - initial_points

        ).mean(dim=0)

        # ====================================================
        # EXPECTED GRIPPER MOTION
        # ====================================================

        robot = batch["robot_flows"]

        previous_robot_points = robot[
            0,
            previous_endpoint
        ].float()

        current_robot_points = robot[
            0,
            endpoint
        ].float()

        previous_robot_exists = batch[
            "robot_exists"
        ][0, previous_endpoint].bool()

        current_robot_exists = batch[
            "robot_exists"
        ][0, endpoint].bool()

        robot_mask = (
            previous_robot_exists
            & current_robot_exists
        )

        if not robot_mask.any():

            return Evaluation(
                0.0,
                feasible=False
            )

        expected_gripper_motion = (

            current_robot_points[robot_mask]

            - previous_robot_points[robot_mask]

        ).mean(dim=0)

        # ====================================================
        # CONSISTENT PLANNING TRANSITION
        # ====================================================

        alpha = self.proprioception_weight

        fused_displacement = (

            (1.0 - alpha)
            * raw_displacement

            + alpha
            * expected_gripper_motion
        )

        disagreement = (

            raw_displacement

            - expected_gripper_motion
        )

        # ====================================================
        # MODEL UNCERTAINTY
        # ====================================================

        log_var = output[
            "log_var"
        ][0, endpoint, mask].float()

        if (

            not torch.isfinite(
                raw_displacement
            ).all()

            or not torch.isfinite(
                expected_gripper_motion
            ).all()

            or not torch.isfinite(
                fused_displacement
            ).all()

            or not torch.isfinite(
                log_var
            ).all()
        ):

            return Evaluation(
                0.0,
                feasible=False
            )

        # Retain PointWorld's original uncertainty proxy.
        # This is not a calibrated metric variance.

        model_risk = torch.exp(

            0.5 * log_var.clamp(-20, 20)

        ).mean().item()

        if not np.isfinite(model_risk):

            return Evaluation(
                0.0,
                feasible=False
            )

        # ====================================================
        # CONVERT TO NUMPY
        # ====================================================

        raw_numpy = (

            raw_displacement
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        expected_numpy = (

            expected_gripper_motion
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        fused_numpy = (

            fused_displacement
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        disagreement_numpy = (

            disagreement
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        # ====================================================
        # STORE RAW WORLD MODEL PREDICTION
        # ====================================================

        self.raw_predictions[prefix] = (
            raw_numpy.copy()
        )

        # ====================================================
        # STORE FUSED POMDP TRANSITION
        # ====================================================

        self.transitions[prefix] = Transition(

            displacement=fused_numpy,

            model_risk=float(model_risk),

            feasible=True
        )

        # ====================================================
        # DIAGNOSTICS
        # ====================================================

        self.metrics[prefix] = {

            "prefix":
                list(prefix),

            "endpoint":
                endpoint,

            "previous_endpoint":
                previous_endpoint,

            "incremental_displacement":
                fused_numpy.tolist(),

            "raw_pointworld_displacement":
                raw_numpy.tolist(),

            "expected_gripper_displacement":
                expected_numpy.tolist(),

            "fused_planning_displacement":
                fused_numpy.tolist(),

            "motion_disagreement":
                disagreement_numpy.tolist(),

            "motion_disagreement_mm":
                float(
                    np.linalg.norm(
                        disagreement_numpy
                    ) * 1000
                ),

            "cumulative_displacement":
                cumulative_displacement
                .detach()
                .cpu()
                .numpy()
                .tolist(),

            "proprioception_weight":
                alpha,

            "model_risk":
                float(model_risk),

            "selected_points":
                int(mask.sum().item())
        }

        return Evaluation(

            heuristic=0.0,

            risk=float(model_risk),

            feasible=True,

            reached_goal=False
        )


# ============================================================
# DETERMINE CURRENT PLANNING RELIABILITY
# ============================================================

def get_planning_weight(belief):

    diagnostics = getattr(
        belief,
        "last_prediction",
        {}
    ) or {}

    grasp_valid = bool(
        diagnostics.get(
            "grasp_valid",
            False
        )
    )

    if not grasp_valid:

        return 0.0

    reliability = float(
        diagnostics.get(
            "grasp_reliability",
            0.0
        )
    )

    if not np.isfinite(reliability):

        reliability = 0.0

    reliability = float(
        np.clip(
            reliability,
            0.0,
            1.0
        )
    )

    # Use the same reliability-dependent weighting
    # rule as the execution-side particle filter.

    base_weight = 0.70

    max_weight = 0.95

    planning_weight = (

        base_weight

        + (
            max_weight - base_weight
        ) * reliability
    )

    return float(planning_weight)


# ============================================================
# ISAAC POMDP PLANNING
# ============================================================

def run_isaac_pomdp(
    model,
    builder,
    belief,
    goal,
    currently_visible=False,
    horizon=2,
    max_evaluations=64,
    process_std=0.005,
    observation_std=0.005,
    max_blind_uncertainty=0.030,
    missing_probability=0.3
):

    goal = np.asarray(
        goal,
        dtype=np.float64
    ).reshape(3)

    if not np.isfinite(goal).all():

        raise ValueError("Invalid planning goal")

    # ========================================================
    # RELIABILITY-AWARE PLANNING WEIGHT
    # ========================================================

    planning_weight = get_planning_weight(
        belief
    )

    print("\nPLANNING RELIABILITY")

    print("-" * 60)

    print(
        "Expected proprioception weight:",
        planning_weight
    )

    print(
        "PointWorld weight:",
        1.0 - planning_weight
    )

    print(
        "Action scale:",
        builder.action_scale
    )

    # ========================================================
    # BUILD TRANSITION ADAPTER
    # ========================================================

    adapter = IsaacTransitionAdapter(

        model=model,

        build_batch=builder,

        point_mask=builder.point_mask,

        frames_per_action=(
            builder.frames_per_action
        ),

        proprioception_weight=(
            planning_weight
        )
    )

    # ========================================================
    # POMDP CONFIGURATION
    # ========================================================

    config = POMDPConfig(

        horizon=horizon,

        observation_samples=3,

        max_evaluations=max_evaluations,

        discount=0.95,

        process_std=process_std,

        observation_std=observation_std,

        missing_probability=missing_probability,

        action_cost=0.001,

        uncertainty_weight=0.1,

        model_risk_weight=0.01,

        max_blind_uncertainty=(
            max_blind_uncertainty
        ),

        seed=42
    )

    allowed_actions = (

        "forward",

        "backward",

        "left",

        "right",

        "hold"
    )

    planner = ScenarioPOMDP(

        transition_model=adapter,

        propose_actions=make_action_proposal(
            allowed_actions
        ),

        config=config
    )

    # ========================================================
    # BELIEF-TREE SEARCH
    # ========================================================

    synchronize_model(model)

    start = time.perf_counter()

    result = planner.plan(

        belief=belief,

        goal=goal,

        currently_visible=currently_visible
    )

    synchronize_model(model)

    latency = (
        time.perf_counter() - start
    )

    action = result.first_action

    if action is None:

        return (

            "hold",

            np.zeros(
                3,
                dtype=np.float32
            ),

            {}
        )

    transition = adapter.transitions.get(
        (action,)
    )

    raw_prediction = adapter.raw_predictions.get(
        (action,)
    )

    if (

        transition is None

        or not transition.feasible

        or raw_prediction is None
    ):

        return (

            "hold",

            np.zeros(
                3,
                dtype=np.float32
            ),

            {}
        )

    # ========================================================
    # KEEP PLANNING AND EXECUTION MOTION SEPARATE
    # ========================================================

    fused_planning_motion = (

        transition.displacement
        .astype(np.float32)
        .copy()
    )

    raw_predicted_motion = (

        raw_prediction
        .astype(np.float32)
        .copy()
    )

    selected_metrics = adapter.metrics.get(
        (action,),
        {}
    )

    # ========================================================
    # PLANNING METRICS
    # ========================================================

    metrics = {

        "planner":
            "isaac_reliability_aware_pomdp",

        "status":
            result.status,

        "selected_action":
            action,

        "expected_cost":
            float(result.expected_cost),

        "transition_evaluations":
            int(result.evaluations),

        "inference_calls":
            adapter.inference_calls,

        "belief_nodes":
            int(result.belief_nodes),

        "observation_branches":
            int(result.observation_branches),

        "planning_latency":
            float(latency),

        "planning_proprioception_weight":
            planning_weight,

        "predicted_motion":
            raw_predicted_motion.tolist(),

        "fused_planning_motion":
            fused_planning_motion.tolist(),

        "model_risk":
            float(transition.model_risk),

        "first_action_transition":
            selected_metrics,

        "root_action_values": {

            key: float(value)

            for key, value
            in result.root_action_values.items()
        }
    }

    # ========================================================
    # LOGGING
    # ========================================================

    print("\nISAAC RELIABILITY-AWARE POMDP RESULTS")

    print("-" * 60)

    print(
        "Selected action:",
        action
    )

    print(
        "Raw PointWorld motion (mm):",
        raw_predicted_motion * 1000
    )

    print(
        "Expected gripper motion (mm):",
        np.asarray(
            selected_metrics[
                "expected_gripper_displacement"
            ]
        ) * 1000
    )

    print(
        "Fused planning motion (mm):",
        fused_planning_motion * 1000
    )

    print(
        "Planning proprioception weight:",
        planning_weight
    )

    print(
        "Inference calls:",
        adapter.inference_calls
    )

    print(
        "Belief nodes:",
        result.belief_nodes
    )

    print(
        "Observation branches:",
        result.observation_branches
    )

    print(
        f"Planning latency: {latency:.3f}s"
    )

    # IMPORTANT:
    #
    # Return RAW PointWorld motion to the execution
    # filter. It will fuse this prediction with actual
    # measured gripper displacement.
    #
    # Returning fused motion here would double-count
    # the proprioceptive contribution.

    return (

        action,

        raw_predicted_motion,

        metrics
    )
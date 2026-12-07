"""Five-frame PointWorld transitions for Isaac POMDP planning."""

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


class IsaacTransitionAdapter(PointWorldTransitionAdapter):

    def __init__(
        self,
        model,
        build_batch,
        point_mask,
        frames_per_action=5
    ):

        self.frames_per_action = frames_per_action

        super().__init__(
            model=model,
            build_batch=build_batch,
            point_mask=point_mask
        )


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
                "Incorrect Isaac action endpoint."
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

        # Current object geometry.

        initial_points = batch[
            "scene_flows"
        ][0, 0, mask].float()

        # Previous action endpoint.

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

        # Predicted object geometry after the action.

        predicted_points = scene[
            0,
            endpoint,
            mask
        ].float()

        displacement = (
            predicted_points - previous_points
        ).mean(dim=0)

        cumulative_displacement = (
            predicted_points - initial_points
        ).mean(dim=0)

        log_var = output[
            "log_var"
        ][0, endpoint, mask].float()

        if (
            not torch.isfinite(displacement).all()
            or not torch.isfinite(log_var).all()
        ):

            return Evaluation(
                0.0,
                feasible=False
            )

        # Uncalibrated model uncertainty proxy.

        model_risk = torch.exp(
            0.5 * log_var.clamp(-20, 20)
        ).mean().item()

        if not np.isfinite(model_risk):

            return Evaluation(
                0.0,
                feasible=False
            )

        displacement_numpy = (
            displacement.detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        self.transitions[prefix] = Transition(
            displacement=displacement_numpy,
            model_risk=float(model_risk),
            feasible=True
        )

        self.metrics[prefix] = {

            "prefix": list(prefix),

            "endpoint": endpoint,

            "previous_endpoint":
                previous_endpoint,

            "incremental_displacement":
                displacement_numpy.tolist(),

            "cumulative_displacement":
                cumulative_displacement
                .detach()
                .cpu()
                .numpy()
                .tolist(),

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

    adapter = IsaacTransitionAdapter(
        model=model,
        build_batch=builder,
        point_mask=builder.point_mask,
        frames_per_action=builder.frames_per_action
    )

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
        max_blind_uncertainty=max_blind_uncertainty,
        seed=42
    )

    # Horizontal transport only.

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

    synchronize_model(model)

    start = time.perf_counter()

    result = planner.plan(
        belief=belief,
        goal=np.asarray(goal, dtype=np.float64),
        currently_visible=currently_visible
    )

    synchronize_model(model)

    latency = time.perf_counter() - start

    action = result.first_action

    if action is None:

        return (
            "hold",
            np.zeros(3, dtype=np.float32),
            {}
        )

    transition = adapter.transitions.get(
        (action,)
    )

    if transition is None or not transition.feasible:

        return (
            "hold",
            np.zeros(3, dtype=np.float32),
            {}
        )

    predicted_motion = (
        transition.displacement
        .astype(np.float32)
        .copy()
    )

    metrics = {

        "planner": "isaac_pomdp",

        "status": result.status,

        "selected_action": action,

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

        "predicted_motion":
            predicted_motion.tolist(),

        "model_risk":
            float(transition.model_risk),

        "first_action_transition":
            adapter.metrics.get((action,), {}),

        "root_action_values": {
            key: float(value)
            for key, value
            in result.root_action_values.items()
        }
    }

    print("\nISAAC POMDP RESULTS")

    print("-" * 60)

    print("Selected action:", action)

    print(
        "Predicted object displacement (mm):",
        predicted_motion * 1000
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

    return action, predicted_motion, metrics
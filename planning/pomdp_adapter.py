"""Bridge between PointWorld and scenario-based POMDP planning."""

import time

import numpy as np
import torch

from planning.actions import propose_actions
from planning.pointworld import PointWorldEvaluator
from planning.search import Evaluation

from planning.pomdp import (
    POMDPConfig,
    Transition,
    ScenarioPOMDP
)


# ============================================================
# POINTWORLD TRANSITION ADAPTER
# ============================================================

class PointWorldTransitionAdapter:
    """
    Convert PointWorld scene predictions into incremental
    object motion for POMDP belief propagation.

    PointWorld predicts absolute scene coordinates.

    The POMDP requires displacement between consecutive
    timesteps, rather than absolute positions.
    """

    def __init__(
        self,
        model,
        build_batch,
        point_mask
    ):

        if model.training:

            raise ValueError(
                "Call model.eval() before planning"
            )

        if (
            point_mask.ndim != 1
            or point_mask.dtype != torch.bool
        ):

            raise ValueError(
                "Invalid object point mask"
            )

        if not point_mask.any():

            raise ValueError(
                "No object points selected"
            )

        self.model = model

        self.point_mask = (
            point_mask.detach().clone()
        )

        self.transitions = {}

        self.metrics = {}

        self.inference_calls = 0

        self.evaluator = PointWorldEvaluator(
            model=model,
            build_batch=build_batch,
            score=self.score_transition
        )

    # ========================================================
    # INVALID TRANSITION
    # ========================================================

    @staticmethod
    def invalid_transition():

        return Transition(
            displacement=np.zeros(
                3,
                dtype=np.float64
            ),
            model_risk=0.0,
            feasible=False
        )

    # ========================================================
    # EXTRACT POINTWORLD TRANSITION
    # ========================================================

    def score_transition(
        self,
        prefix,
        output,
        batch,
        endpoint
    ):

        prefix = tuple(prefix)

        # One action corresponds to one future frame.

        if endpoint != len(prefix):

            raise ValueError(
                "Action prefix and endpoint mismatch"
            )

        scene = output["scene_flows"]

        mask = self.point_mask.to(
            scene.device
        )

        if mask.shape[0] != scene.shape[2]:

            raise ValueError(
                "Object mask and scene mismatch"
            )

        exists = batch[
            "scene_exists"
        ][0, 0].bool()

        exists = exists.to(scene.device)

        if not exists[mask].all():

            return Evaluation(
                heuristic=0.0,
                feasible=False
            )

        # ====================================================
        # CURRENT OBJECT POINTS
        # ====================================================

        initial_points = batch[
            "scene_flows"
        ][0, 0, mask].float()

        # ====================================================
        # PREVIOUS OBJECT POINTS
        # ====================================================

        if endpoint == 1:

            previous_points = initial_points

        else:

            previous_points = scene[
                0, endpoint - 1, mask
            ].float()

        # ====================================================
        # PREDICTED OBJECT POINTS
        # ====================================================

        predicted_points = scene[
            0, endpoint, mask
        ].float()

        # Incremental motion for the latest action.

        point_displacements = (
            predicted_points
            - previous_points
        )

        displacement = (
            point_displacements
            .mean(dim=0)
        )

        # Total predicted motion from the root observation.
        # Retained for diagnostics.

        cumulative_displacement = (
            predicted_points
            - initial_points
        ).mean(dim=0)

        if not torch.isfinite(displacement).all():

            return Evaluation(
                heuristic=0.0,
                feasible=False
            )

        # ====================================================
        # POINTWORLD MODEL UNCERTAINTY
        # ====================================================

        log_var = output[
            "log_var"
        ][0, endpoint, mask].float()

        if not torch.isfinite(log_var).all():

            return Evaluation(
                heuristic=0.0,
                feasible=False
            )

        # Preserve the uncertainty proxy used by
        # the existing heuristic planner.
        #
        # This is not assumed to be a calibrated
        # probability or metric displacement variance.

        model_risk = torch.exp(
            0.5 * log_var.clamp(
                -20,
                20
            )
        ).mean().item()

        if not np.isfinite(model_risk):

            return Evaluation(
                heuristic=0.0,
                feasible=False
            )

        displacement_numpy = (
            displacement
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        cumulative_numpy = (
            cumulative_displacement
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        # ====================================================
        # STORE TRANSITION
        # ====================================================

        self.transitions[prefix] = Transition(
            displacement=displacement_numpy,
            model_risk=float(model_risk),
            feasible=True
        )

        self.metrics[prefix] = {

            "prefix":
                list(prefix),

            "endpoint":
                endpoint,

            "incremental_displacement":
                displacement_numpy.tolist(),

            "cumulative_displacement":
                cumulative_numpy.tolist(),

            "incremental_motion_norm":
                float(
                    np.linalg.norm(
                        displacement_numpy
                    )
                ),

            "cumulative_motion_norm":
                float(
                    np.linalg.norm(
                        cumulative_numpy
                    )
                ),

            "model_risk":
                float(model_risk),

            "selected_points":
                int(mask.sum().item())
        }

        # The actual POMDP cost is evaluated separately.
        # Here Evaluation only communicates feasibility.

        return Evaluation(
            heuristic=0.0,
            risk=float(model_risk),
            feasible=True,
            reached_goal=False
        )

    # ========================================================
    # TRANSITION MODEL INTERFACE
    # ========================================================

    def __call__(self, prefix):

        prefix = tuple(prefix)

        if not prefix:

            raise ValueError(
                "Empty action prefix"
            )

        if prefix in self.transitions:

            return self.transitions[prefix]

        evaluation = self.evaluator(prefix)

        self.inference_calls += 1

        if not evaluation.feasible:

            transition = self.invalid_transition()

            self.transitions[prefix] = transition

            return transition

        return self.transitions[prefix]


# ============================================================
# ACTION PROPOSAL
# ============================================================

def make_action_proposal(
    allowed_actions=None
):
    """
    Restrict candidate actions when required by
    the current manipulation stage.
    """

    allowed = (
        None
        if allowed_actions is None
        else set(allowed_actions)
    )

    def proposal(prefix):

        actions = propose_actions(prefix)

        if allowed is None:

            return actions

        return tuple(
            action
            for action in actions
            if action in allowed
        )

    return proposal


# ============================================================
# GPU SYNCHRONIZATION
# ============================================================

def synchronize_model(model):

    parameter = next(
        model.parameters(),
        None
    )

    if (
        parameter is not None
        and parameter.is_cuda
    ):

        torch.cuda.synchronize(
            parameter.device
        )


# ============================================================
# POINTWORLD POMDP PLANNING
# ============================================================

def run_pointworld_pomdp(
    model,
    build_batch,
    point_mask,
    belief,
    goal,
    currently_visible=True,
    horizon=2,
    observation_samples=3,
    missing_probability=0.3,
    process_std=0.005,
    observation_std=0.005,
    risk_weight=0.01,
    uncertainty_weight=0.1,
    max_blind_uncertainty=0.030,
    max_evaluations=64,
    allowed_actions=None,
    observation_model=None,
    seed=42
):
    """
    Search over candidate robot actions and possible
    future object observations.

    Parameters
    ----------
    belief:
        Persistent particle belief in world coordinates.

    goal:
        Desired object-base position in world coordinates.

    currently_visible:
        Whether the current object measurement is valid.

    build_batch:
        Callable returning a PointWorld-ready batch and
        endpoint for an action prefix.

    Returns
    -------
    action:
        Selected first robot action.

    predicted_motion:
        PointWorld displacement for the first action.

    metrics:
        JSON-compatible planning diagnostics.
    """

    if belief is None:

        raise ValueError(
            "POMDP planning requires a persistent belief"
        )

    goal = np.asarray(
        goal,
        dtype=np.float64
    ).reshape(3)

    if not np.isfinite(goal).all():

        raise ValueError(
            "Invalid POMDP goal"
        )

    adapter = PointWorldTransitionAdapter(
        model=model,
        build_batch=build_batch,
        point_mask=point_mask
    )

    config = POMDPConfig(
        horizon=horizon,
        observation_samples=observation_samples,
        max_evaluations=max_evaluations,
        discount=0.95,
        process_std=process_std,
        observation_std=observation_std,
        missing_probability=missing_probability,
        action_cost=0.001,
        uncertainty_weight=uncertainty_weight,
        model_risk_weight=risk_weight,
        max_blind_uncertainty=max_blind_uncertainty,
        seed=seed
    )

    planner = ScenarioPOMDP(
        transition_model=adapter,
        propose_actions=make_action_proposal(
            allowed_actions
        ),
        config=config,
        observation_model=observation_model
    )

    # ========================================================
    # EXECUTE BELIEF-TREE SEARCH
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

    print("\nPOMDP PLANNING RESULTS")

    print("-" * 60)

    print(
        "Status:",
        result.status
    )

    print(
        "Selected action:",
        result.first_action
    )

    print(
        "Transition evaluations:",
        result.evaluations
    )

    print(
        "PointWorld inference calls:",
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
        "Expected cost:",
        result.expected_cost
    )

    print(
        f"Planning latency: {latency:.3f}s"
    )

    # ========================================================
    # NO FEASIBLE ACTION
    # ========================================================

    if result.first_action is None:

        return (
            "hold",
            np.zeros(
                3,
                dtype=np.float32
            ),
            {}
        )

    # ========================================================
    # FIRST ACTION TRANSITION
    # ========================================================

    action = result.first_action

    first_prefix = (action,)

    transition = adapter.transitions.get(
        first_prefix
    )

    if (
        transition is None
        or not transition.feasible
    ):

        return (
            "hold",
            np.zeros(
                3,
                dtype=np.float32
            ),
            {}
        )

    predicted_motion = (
        transition.displacement
        .astype(np.float32)
        .copy()
    )

    # ========================================================
    # OBSERVATION-CONTINGENT POLICY
    # ========================================================

    selected_node = result.tree.actions[
        action
    ]

    observation_policy = []

    print("\nFUTURE OBSERVATION POLICY")

    for branch in selected_node.branches:

        node = branch["node"]

        observation = branch["observation"]

        branch_metrics = {

            "visible":
                bool(
                    branch["visible"]
                ),

            "probability":
                float(
                    branch["probability"]
                ),

            "observation":
                observation.tolist()
                if observation is not None
                else None,

            "posterior_mean":
                node.belief.mean.tolist(),

            "posterior_uncertainty":
                float(
                    node.belief.uncertainty
                ),

            "next_action":
                node.best_action,

            "expected_cost":
                float(node.value)
        }

        observation_policy.append(
            branch_metrics
        )

        print("-" * 40)

        print(
            "Observation:",
            "VISIBLE"
            if branch_metrics["visible"]
            else "MISSING"
        )

        print(
            "Probability:",
            round(
                branch_metrics["probability"],
                3
            )
        )

        print(
            "Posterior uncertainty (mm):",
            round(
                branch_metrics[
                    "posterior_uncertainty"
                ] * 1000,
                3
            )
        )

        print(
            "Next action:",
            branch_metrics["next_action"]
        )

    # ========================================================
    # FINAL PLANNING DIAGNOSTICS
    # ========================================================

    first_action_metrics = adapter.metrics.get(
        first_prefix,
        {}
    )

    metrics = {

        "planner":
            "scenario_pomdp",

        "status":
            result.status,

        "selected_action":
            action,

        "expected_cost":
            float(
                result.expected_cost
            ),

        "transition_evaluations":
            int(
                result.evaluations
            ),

        "pointworld_inference_calls":
            int(
                adapter.inference_calls
            ),

        "belief_nodes":
            int(
                result.belief_nodes
            ),

        "observation_branches":
            int(
                result.observation_branches
            ),

        "planning_latency":
            float(latency),

        "horizon":
            horizon,

        "observation_samples":
            observation_samples,

        "missing_probability":
            missing_probability,

        "currently_visible":
            bool(currently_visible),

        "root_action_values": {
            key: float(value)
            for key, value
            in result.root_action_values.items()
        },

        "observation_policy":
            observation_policy,

        "first_action_transition":
            first_action_metrics,

        "belief_uncertainty":
            float(belief.uncertainty),

        "model_risk":
            float(transition.model_risk),

        "predicted_motion":
            predicted_motion.tolist()
    }

    return (
        action,
        predicted_motion,
        metrics
    )
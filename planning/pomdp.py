"""Bounded scenario-based POMDP belief-tree search."""

import copy
import numpy as np

from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple


# ============================================================
# POMDP CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class POMDPConfig:

    horizon: int = 2

    observation_samples: int = 3

    max_evaluations: int = 64

    discount: float = 0.95

    process_std: float = 0.005

    observation_std: float = 0.005

    missing_probability: float = 0.3

    action_cost: float = 0.001

    uncertainty_weight: float = 0.1

    model_risk_weight: float = 0.01

    max_blind_uncertainty: float = 0.030

    seed: int = 42

    def __post_init__(self):

        if self.horizon < 1:
            raise ValueError("Invalid horizon")

        if self.observation_samples < 1:
            raise ValueError("Invalid observation samples")

        if self.max_evaluations < 1:
            raise ValueError("Invalid evaluation budget")

        if not 0 < self.discount <= 1:
            raise ValueError("Invalid discount")

        if not 0 <= self.missing_probability <= 1:
            raise ValueError("Invalid missing probability")

        if self.observation_std <= 0:
            raise ValueError("Invalid observation std")

        if self.process_std < 0:
            raise ValueError("Invalid process std")

        if self.max_blind_uncertainty <= 0:
            raise ValueError("Invalid uncertainty threshold")

        for value in (
            self.action_cost,
            self.uncertainty_weight,
            self.model_risk_weight
        ):

            if not np.isfinite(value) or value < 0:
                raise ValueError("Invalid cost weight")


# ============================================================
# WORLD MODEL TRANSITION
# ============================================================

@dataclass
class Transition:

    displacement: np.ndarray

    model_risk: float = 0.0

    feasible: bool = True


# ============================================================
# OBSERVATION BRANCH
# ============================================================

@dataclass
class ObservationBranch:

    observation: Optional[np.ndarray]

    probability: float

    belief: object

    visible: bool


# ============================================================
# BELIEF TREE
# ============================================================

@dataclass
class BeliefNode:

    belief: object

    depth: int

    prefix: Tuple[str, ...]

    visible: bool

    value: float = float("inf")

    best_action: Optional[str] = None

    actions: dict = field(default_factory=dict)


@dataclass
class ActionNode:

    action: str

    value: float

    branches: list = field(default_factory=list)


@dataclass
class POMDPResult:

    first_action: Optional[str]

    expected_cost: float

    evaluations: int

    belief_nodes: int

    observation_branches: int

    root_action_values: dict

    status: str

    tree: Optional[BeliefNode] = None


# ============================================================
# POMDP PLANNER
# ============================================================

class ScenarioPOMDP:

    def __init__(
        self,
        transition_model: Callable,
        propose_actions: Callable,
        config: POMDPConfig = POMDPConfig(),
        observation_model: Optional[Callable] = None
    ):

        self.transition_model = transition_model

        self.propose_actions = propose_actions

        self.config = config

        self.observation_model = observation_model

        self.rng = np.random.default_rng(
            config.seed
        )

        self.transition_cache = {}

        self.evaluations = 0

        self.belief_nodes = 0

        self.observation_branches = 0

        self.budget_exhausted = False

        self.goal = None

    # ========================================================
    # TRANSITION MODEL
    # ========================================================

    def get_transition(self, prefix):

        prefix = tuple(prefix)

        if prefix in self.transition_cache:

            return self.transition_cache[prefix]

        if (
            self.evaluations
            >= self.config.max_evaluations
        ):

            self.budget_exhausted = True

            return None

        transition = self.transition_model(prefix)

        self.evaluations += 1

        if transition is None:

            transition = Transition(
                displacement=np.zeros(3),
                feasible=False
            )

        displacement = np.asarray(
            transition.displacement,
            dtype=np.float64
        ).reshape(3)

        valid = (
            transition.feasible
            and np.isfinite(displacement).all()
            and np.isfinite(transition.model_risk)
            and transition.model_risk >= 0
        )

        transition = Transition(
            displacement=displacement,
            model_risk=float(
                transition.model_risk
            ),
            feasible=bool(valid)
        )

        self.transition_cache[prefix] = (
            transition
        )

        return transition

    # ========================================================
    # BELIEF PREDICTION
    # ========================================================

    def predict_belief(
        self,
        belief,
        transition
    ):

        predicted = copy.deepcopy(
            belief
        )

        # PointWorld provides the nominal transition.
        # Process noise represents unresolved dynamics.

        predicted.predict(
            displacement=transition.displacement,
            process_std=self.config.process_std
        )

        return predicted

    # ========================================================
    # PROBABILISTIC OBSERVATION MODEL
    # ========================================================

    def get_missing_probability(
        self,
        belief,
        action,
        prefix,
        currently_visible
    ):

        if self.observation_model is None:

            probability = (
                self.config.missing_probability
            )

        else:

            probability = self.observation_model(
                belief,
                action,
                prefix,
                currently_visible
            )

        probability = float(probability)

        if (
            not np.isfinite(probability)
            or not 0 <= probability <= 1
        ):

            raise ValueError(
                "Invalid observation probability"
            )

        return probability

    # ========================================================
    # GENERATE FUTURE OBSERVATIONS
    # ========================================================

    def generate_observation_branches(
        self,
        predicted_belief,
        action,
        prefix,
        currently_visible
    ):

        branches = []

        p_missing = self.get_missing_probability(
            predicted_belief,
            action,
            prefix,
            currently_visible
        )

        p_visible = 1.0 - p_missing

        # ----------------------------------------------------
        # Branch 1: object measurement remains unavailable.
        # ----------------------------------------------------

        if p_missing > 0:

            missing_belief = copy.deepcopy(
                predicted_belief
            )

            branches.append(
                ObservationBranch(
                    observation=None,
                    probability=p_missing,
                    belief=missing_belief,
                    visible=False
                )
            )

        # ----------------------------------------------------
        # Branch 2+: possible noisy object measurements.
        # ----------------------------------------------------

        if p_visible > 0:

            particles = predicted_belief.particles

            weights = predicted_belief.weights

            count = self.config.observation_samples

            indices = self.rng.choice(
                len(particles),
                size=count,
                replace=True,
                p=weights
            )

            branch_probability = (
                p_visible / count
            )

            for index in indices:

                hypothetical_state = (
                    particles[index]
                )

                observation = (
                    hypothetical_state
                    + self.rng.normal(
                        loc=0.0,
                        scale=self.config.observation_std,
                        size=3
                    )
                )

                posterior = copy.deepcopy(
                    predicted_belief
                )

                posterior.update(
                    observation=observation,
                    observation_std=(
                        self.config.observation_std
                    )
                )

                branches.append(
                    ObservationBranch(
                        observation=observation,
                        probability=branch_probability,
                        belief=posterior,
                        visible=True
                    )
                )

        self.observation_branches += len(
            branches
        )

        return branches

    # ========================================================
    # EXPECTED TERMINAL COST
    # ========================================================

    def terminal_cost(self, belief):

        goal_distance = (
            belief.expected_goal_distance(
                self.goal
            )
        )

        uncertainty_cost = (
            self.config.uncertainty_weight
            * belief.uncertainty
        )

        return float(
            goal_distance
            + uncertainty_cost
        )

    # ========================================================
    # ACTION COST
    # ========================================================

    def immediate_cost(
        self,
        predicted_belief,
        transition
    ):

        distance = (
            predicted_belief.expected_goal_distance(
                self.goal
            )
        )

        uncertainty = (
            self.config.uncertainty_weight
            * predicted_belief.uncertainty
        )

        model_risk = (
            self.config.model_risk_weight
            * transition.model_risk
        )

        return float(
            self.config.action_cost
            + distance
            + uncertainty
            + model_risk
        )

    # ========================================================
    # ACTION FEASIBILITY
    # ========================================================

    def available_actions(self, node):

        actions = tuple(
            self.propose_actions(node.prefix)
        )

        # Preserve normal action availability
        # when object measurements are present.

        if node.visible:

            return actions

        # During missing observations, enforce
        # conservative motion constraints.

        if (
            node.belief.uncertainty
            > self.config.max_blind_uncertainty
        ):

            return (
                ("hold",)
                if "hold" in actions
                else ()
            )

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
    # RECURSIVE BELIEF-TREE SEARCH
    # ========================================================

    def search_node(self, node):

        self.belief_nodes += 1

        if node.depth >= self.config.horizon:

            node.value = self.terminal_cost(
                node.belief
            )

            return node.value

        actions = self.available_actions(
            node
        )

        for action in actions:

            prefix = node.prefix + (action,)

            transition = self.get_transition(
                prefix
            )

            if transition is None:

                break

            if not transition.feasible:

                continue

            predicted_belief = (
                self.predict_belief(
                    node.belief,
                    transition
                )
            )

            immediate = self.immediate_cost(
                predicted_belief,
                transition
            )

            branches = (
                self.generate_observation_branches(
                    predicted_belief=predicted_belief,
                    action=action,
                    prefix=prefix,
                    currently_visible=node.visible
                )
            )

            expected_future_cost = 0.0

            children = []

            for branch in branches:

                child = BeliefNode(
                    belief=branch.belief,
                    depth=node.depth + 1,
                    prefix=prefix,
                    visible=branch.visible
                )

                future_cost = self.search_node(
                    child
                )

                expected_future_cost += (
                    branch.probability
                    * future_cost
                )

                children.append({
                    "probability": branch.probability,
                    "visible": branch.visible,
                    "observation": (
                        branch.observation
                    ),
                    "node": child
                })

            action_value = (
                immediate
                + self.config.discount
                * expected_future_cost
            )

            if not np.isfinite(action_value):

                continue

            node.actions[action] = ActionNode(
                action=action,
                value=float(action_value),
                branches=children
            )

            if action_value < node.value:

                node.value = float(
                    action_value
                )

                node.best_action = action

        # No feasible continuation or budget exhausted.
        # Return a heuristic leaf estimate.

        if node.best_action is None:

            node.value = self.terminal_cost(
                node.belief
            )

        return node.value

    # ========================================================
    # ROOT PLANNING
    # ========================================================

    def plan(
        self,
        belief,
        goal,
        currently_visible=True
    ):

        self.transition_cache.clear()

        self.evaluations = 0

        self.belief_nodes = 0

        self.observation_branches = 0

        self.budget_exhausted = False

        self.rng = np.random.default_rng(
            self.config.seed
        )

        self.goal = np.asarray(
            goal,
            dtype=np.float64
        ).reshape(3)

        if not np.isfinite(self.goal).all():

            raise ValueError("Invalid goal")

        # Search must never modify the actual
        # persistent particle belief.

        root = BeliefNode(
            belief=copy.deepcopy(belief),
            depth=0,
            prefix=(),
            visible=bool(
                currently_visible
            )
        )

        self.search_node(root)

        root_action_values = {

            action: action_node.value

            for action, action_node
            in root.actions.items()
        }

        if self.budget_exhausted:

            status = "budget"

        elif root.best_action is None:

            status = "no_feasible_plan"

        else:

            status = "horizon"

        return POMDPResult(
            first_action=root.best_action,
            expected_cost=root.value,
            evaluations=self.evaluations,
            belief_nodes=self.belief_nodes,
            observation_branches=(
                self.observation_branches
            ),
            root_action_values=root_action_values,
            status=status,
            tree=root
        )
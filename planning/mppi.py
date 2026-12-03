"""Discrete MPPI-inspired trajectory optimization for PointWorld."""

import numpy as np

from dataclasses import dataclass
from itertools import product

from planning.search import (
    Candidate,
    SearchResult
)


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class MPPIConfig:

    horizon: int = 2

    num_samples: int = 64

    iterations: int = 3

    temperature: float = 0.05

    momentum: float = 0.9

    exploration: float = 0.1

    max_evaluations: int = 64

    risk_weight: float = 0.0

    seed: int = 42

    def __post_init__(self):

        for name in (
            "horizon",
            "num_samples",
            "iterations",
            "max_evaluations"
        ):

            if getattr(self, name) < 1:
                raise ValueError(
                    f"Invalid {name}"
                )

        if (
            not np.isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError(
                "Invalid temperature"
            )

        if not 0 <= self.momentum < 1:
            raise ValueError(
                "Invalid momentum"
            )

        if not 0 < self.exploration <= 1:
            raise ValueError(
                "Invalid exploration"
            )

        if (
            not np.isfinite(self.risk_weight)
            or self.risk_weight < 0
        ):
            raise ValueError(
                "Invalid risk weight"
            )


# ============================================================
# DISCRETE MPPI SEARCH
# ============================================================

def mppi_search(
    propose_actions,
    evaluate,
    config=MPPIConfig()
):

    rng = np.random.default_rng(
        config.seed
    )

    actions = tuple(
        propose_actions(())
    )

    num_actions = len(actions)

    if num_actions == 0:

        return SearchResult(
            best=None,
            evaluations=0,
            status="no_feasible_plan"
        )

    action_to_index = {
        action: index
        for index, action in enumerate(actions)
    }

    # ========================================================
    # INITIAL ACTION DISTRIBUTION
    # ========================================================

    probabilities = np.full(
        (
            config.horizon,
            num_actions
        ),
        1.0 / num_actions,
        dtype=np.float64
    )

    cache = {}

    evaluations = 0

    best = None

    budget_exhausted = False

    # ========================================================
    # ITERATIVE TRAJECTORY OPTIMIZATION
    # ========================================================

    for iteration in range(
        config.iterations
    ):

        trajectories = []

        # Sample complete action sequences.

        for _ in range(config.num_samples):

            sequence = tuple(

                actions[
                    rng.choice(
                        num_actions,
                        p=probabilities[t]
                    )
                ]

                for t in range(config.horizon)
            )

            trajectories.append(sequence)

        # Retain the best previous trajectory.

        if best is not None:

            trajectories.append(
                best.actions
            )

        # Ensure basic directional exploration
        # during the first iteration.

        if iteration == 0:

            directional = [

                (action,) * config.horizon

                for action in actions
            ]

            trajectories = (
                directional + trajectories
            )

        candidates = []

        # ====================================================
        # POINTWORLD TRAJECTORY EVALUATION
        # ====================================================

        for sequence in trajectories:

            if sequence not in cache:

                if (
                    evaluations
                    >= config.max_evaluations
                ):

                    budget_exhausted = True
                    continue

                evaluation = evaluate(
                    sequence
                )

                evaluations += 1

                terms = (
                    evaluation.heuristic,
                    evaluation.path_cost,
                    evaluation.risk
                )

                if (
                    not evaluation.feasible
                    or any(
                        not np.isfinite(v)
                        or v < 0
                        for v in terms
                    )
                ):

                    cache[sequence] = None

                else:

                    score = (

                        evaluation.heuristic

                        + evaluation.path_cost

                        + config.risk_weight
                        * evaluation.risk
                    )

                    cache[sequence] = (

                        Candidate(
                            actions=sequence,
                            evaluation=evaluation,
                            score=float(score)
                        )

                        if np.isfinite(score)

                        else None
                    )

            candidate = cache[sequence]

            if candidate is None:

                continue

            candidates.append(
                candidate
            )

            if (
                best is None
                or candidate.score < best.score
            ):

                best = candidate

        if not candidates:

            continue

        # ====================================================
        # PATH-INTEGRAL-INSPIRED WEIGHTING
        # ====================================================

        costs = np.asarray(

            [
                candidate.score
                for candidate in candidates
            ],

            dtype=np.float64
        )

        # Subtract minimum cost for numerical stability.

        shifted_costs = (
            costs - costs.min()
        )

        weights = np.exp(

            -shifted_costs

            / config.temperature
        )

        weights /= weights.sum()

        # ====================================================
        # UPDATE ACTION DISTRIBUTIONS
        # ====================================================

        updated = np.zeros_like(
            probabilities
        )

        for candidate, weight in zip(
            candidates,
            weights
        ):

            for t, action in enumerate(
                candidate.actions
            ):

                index = action_to_index[
                    action
                ]

                updated[t, index] += weight

        # Exponential moving average.

        probabilities = (

            config.momentum
            * probabilities

            + (
                1.0 - config.momentum
            ) * updated
        )

        # Maintain exploration probability.

        probabilities = (

            (
                1.0 - config.exploration
            ) * probabilities

            + config.exploration
            / num_actions
        )

        probabilities /= probabilities.sum(
            axis=1,
            keepdims=True
        )

        print(
            f"MPPI iteration "
            f"{iteration + 1}/"
            f"{config.iterations}"
        )

        print(
            "Unique evaluations:",
            evaluations
        )

        print(
            "Best cost:",
            best.score
            if best is not None
            else None
        )

    # ========================================================
    # FINAL OPTIMIZED TRAJECTORY
    # ========================================================

    nominal_sequence = tuple(

        actions[
            int(
                np.argmax(
                    probabilities[t]
                )
            )
        ]

        for t in range(
            config.horizon
        )
    )

    # Evaluate the optimized sequence if it has not
    # already been evaluated.

    if (
        nominal_sequence not in cache

        and evaluations
        < config.max_evaluations
    ):

        evaluation = evaluate(
            nominal_sequence
        )

        evaluations += 1

        terms = (
            evaluation.heuristic,
            evaluation.path_cost,
            evaluation.risk
        )

        if (
            evaluation.feasible
            and all(
                np.isfinite(v)
                and v >= 0
                for v in terms
            )
        ):

            score = (

                evaluation.heuristic

                + evaluation.path_cost

                + config.risk_weight
                * evaluation.risk
            )

            if np.isfinite(score):

                cache[nominal_sequence] = Candidate(
                    actions=nominal_sequence,
                    evaluation=evaluation,
                    score=float(score)
                )

    nominal_candidate = cache.get(
        nominal_sequence
    )

    if nominal_candidate is not None:

        if (
            best is None

            or nominal_candidate.score
            < best.score
        ):

            best = nominal_candidate

    # ========================================================
    # RETURN SEARCH RESULT
    # ========================================================

    if best is None:

        status = "no_feasible_plan"

    elif budget_exhausted:

        status = "budget"

    else:

        status = "horizon"

    return SearchResult(
        best=best,
        evaluations=evaluations,
        status=status
    )
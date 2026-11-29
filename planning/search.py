"""Bounded heuristic beam search over action prefixes (no robot execution)."""

from dataclasses import dataclass
from math import isfinite
from typing import Any, Callable, Iterable, Optional, Tuple


@dataclass(frozen=True)
class Evaluation:
    """Costs describe the entire prefix, not just its last transition.

    heuristic is estimated remaining cost; risk is a caller-defined nonnegative
    penalty, not necessarily a probability. Infeasible prefixes are discarded.
    """

    heuristic: float
    path_cost: float = 0.0
    risk: float = 0.0
    feasible: bool = True
    reached_goal: bool = False


@dataclass(frozen=True)
class SearchConfig:
    horizon: int = 3
    beam_width: int = 8
    max_evaluations: int = 128
    heuristic_weight: float = 1.0
    risk_weight: float = 0.0

    def __post_init__(self):
        for name in ("horizon", "beam_width", "max_evaluations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("heuristic_weight", "risk_weight"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class Candidate:
    actions: Tuple[Any, ...]
    evaluation: Evaluation
    score: float


@dataclass(frozen=True)
class SearchResult:
    best: Optional[Candidate]
    evaluations: int
    status: str

    @property
    def first_action(self):
        return None if self.best is None else self.best.actions[0]


def beam_search(
    propose_actions: Callable[[Tuple[Any, ...]], Iterable[Any]],
    evaluate: Callable[[Tuple[Any, ...]], Evaluation],
    config: SearchConfig = SearchConfig(),
) -> SearchResult:
    """Search action prefixes with score = g + weight*h + risk_weight*risk.

    evaluate must predict each complete prefix from the same current observation.
    propose_actions should return a finite, deterministic iterable of feasible
    controls. Replan after executing only the first action. This is approximate
    search: neither completeness nor optimality is guaranteed. Exceptions from
    callbacks propagate; invalid numerical predictions are rejected.

    Horizon results come from the deepest populated layer. On budget exhaustion,
    use the best candidate in the partially evaluated layer, or the preceding
    layer if none survived. Proposal order therefore matters under tight budgets.
    """
    beam = [()]
    fallback = None
    count = 0
    for _ in range(config.horizon):
        candidates = []
        exhausted = False
        for prefix in beam:
            for action in propose_actions(prefix):
                if count >= config.max_evaluations:
                    exhausted = True
                    break
                actions = prefix + (action,)
                value = evaluate(actions)
                count += 1
                terms = (value.path_cost, value.heuristic, value.risk)
                if not value.feasible or any(not isfinite(v) or v < 0 for v in terms):
                    continue
                score = (value.path_cost + config.heuristic_weight * value.heuristic
                         + config.risk_weight * value.risk)
                if isfinite(score):
                    candidates.append(Candidate(actions, value, score))
            if exhausted:
                break
        candidates.sort(key=lambda c: c.score)  # Stable tie-breaking by proposal order.
        goals = [c for c in candidates if c.evaluation.reached_goal]
        if goals:
            return SearchResult(goals[0], count, "goal")
        if exhausted:
            return SearchResult(candidates[0] if candidates else fallback, count, "budget")
        if not candidates:
            # Do not return a previously expandable prefix once every continuation
            # is known to fail. Let the caller choose its recovery behavior.
            return SearchResult(None, count, "no_feasible_plan")
        fallback = candidates[0]
        beam = [c.actions for c in candidates[:config.beam_width]]
    return SearchResult(fallback, count, "horizon")

"""CPU-only tests for discrete MPPI-inspired planning."""

import unittest
import numpy as np

from planning.mppi import MPPIConfig, mppi_search
from planning.search import Evaluation


MOTIONS = {
    "forward": np.array([0.020, 0.0, 0.0]),
    "backward": np.array([-0.020, 0.0, 0.0]),
    "left": np.array([0.0, 0.020, 0.0]),
    "right": np.array([0.0, -0.020, 0.0]),
    "hold": np.zeros(3)
}


def propose_actions(prefix):
    return tuple(MOTIONS.keys())


def evaluate(prefix):

    position = np.zeros(3)

    goal = np.array([0.080, 0.0, 0.0])

    for action in prefix:
        position += MOTIONS[action]

    return Evaluation(
        heuristic=float(
            np.linalg.norm(position - goal)
        ),
        path_cost=0.001 * len(prefix),
        risk=0.0,
        feasible=True
    )


class TestMPPI(unittest.TestCase):

    def test_goal_directed_search(self):

        result = mppi_search(
            propose_actions,
            evaluate
        )

        self.assertIsNotNone(result.best)

        self.assertEqual(
            result.first_action,
            "forward"
        )

        self.assertEqual(
            result.best.actions,
            ("forward", "forward")
        )

    def test_evaluation_budget(self):

        result = mppi_search(
            propose_actions,
            evaluate,
            MPPIConfig(
                horizon=3,
                max_evaluations=10
            )
        )

        self.assertLessEqual(
            result.evaluations,
            10
        )

    def test_transition_cache(self):

        calls = []

        def tracked_evaluate(prefix):

            calls.append(prefix)

            return evaluate(prefix)

        result = mppi_search(
            propose_actions,
            tracked_evaluate
        )

        self.assertEqual(
            len(calls),
            len(set(calls))
        )

        self.assertEqual(
            len(calls),
            result.evaluations
        )

    def test_infeasible_trajectories(self):

        def restricted_evaluate(prefix):

            if "forward" in prefix:

                return Evaluation(
                    heuristic=0.0,
                    feasible=False
                )

            return evaluate(prefix)

        result = mppi_search(
            propose_actions,
            restricted_evaluate
        )

        self.assertIsNotNone(result.best)

        self.assertNotIn(
            "forward",
            result.best.actions
        )

    def test_no_feasible_plan(self):

        def invalid_evaluate(prefix):

            return Evaluation(
                heuristic=0.0,
                feasible=False
            )

        result = mppi_search(
            propose_actions,
            invalid_evaluate
        )

        self.assertIsNone(result.best)

        self.assertEqual(
            result.status,
            "no_feasible_plan"
        )

    def test_reproducibility(self):

        config = MPPIConfig(seed=42)

        first = mppi_search(
            propose_actions,
            evaluate,
            config
        )

        second = mppi_search(
            propose_actions,
            evaluate,
            config
        )

        self.assertEqual(
            first.best.actions,
            second.best.actions
        )

        self.assertEqual(
            first.best.score,
            second.best.score
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)